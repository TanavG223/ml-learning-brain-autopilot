"""FHWA TGSIM -> common trajectory Parquet.

Input : datasets/tgsim/<set>/trajectories/part_*.csv  (data/download/tgsim.py)
Output: datasets/processed/trajectories/tgsim/<set>.parquet

Mapping
  foggy_bottom type codes: 0 person->pedestrian, 1 bicycle->cyclist,
      2 scooter->cyclist (micromobility; no scooter class in the schema),
      3 car->vehicle, 4 AV->vehicle (is_focal=True), 5 motorcycle, 6 bus, 7 truck.
      Size is 0 for persons/bikes/scooters -> nominal size, dims_imputed=True.
      vx/vy = speed_kf_x/speed_kf_y (Kalman filtered).
  i395 type codes: 1 car->vehicle, 2 truck, 3 bus, 4 AV->vehicle (is_focal).
  i90_94_* / i294_*: small-vehicle->vehicle, large-vehicle->truck;
      av=yes / acc=yes -> is_focal=True (automation engaged test vehicles).
      Only a scalar along-road speed is given, so vx/vy come from central
      differences of the (already Kalman-filtered) positions.
  heading = atan2(vy, vx) when moving (>1 m/s vehicles, >0.3 m/s VRUs), else
      carried from the nearest moving sample.

Frames: positions are metres in each site's reference-image frame. Image
frames are x-right / y-down (mirrored), so y and vy are negated to get a
right-handed y-up frame. Handedness is verified on Foggy Bottom against the
real DC street grid (22nd St east of 23rd, I St north of H; printed on every
run); the highway sets share the same reference-image convention. Note the
highway data dictionaries' "leftmost/rightmost lane" wording is relative to
the reference image, not to the driver. Each (run, 20 s window) becomes a
scenario "tgsim_<set>_r<run>_<window>". Tracks are split at gaps > 1 s.

    uv run --project data python -I data/convert/tgsim.py [--sets foggy_bottom,...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from kinematics import heading_from_velocity, segment_tracks, velocity  # noqa: E402
from schema import NOMINAL_DIMS, to_table  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "datasets" / "tgsim"
DST = REPO / "datasets" / "processed" / "trajectories" / "tgsim"
SETS = ["foggy_bottom", "i395", "i90_94_moving", "i90_94_stationary", "i294_l1", "i294_l2"]

FB_TYPES = {0: "pedestrian", 1: "cyclist", 2: "cyclist", 3: "vehicle", 4: "vehicle",
            5: "motorcycle", 6: "bus", 7: "truck"}
I395_TYPES = {1: "vehicle", 2: "truck", 3: "bus", 4: "vehicle"}
STR_TYPES = {"small-vehicle": "vehicle", "large-vehicle": "truck"}


def load(con, name: str) -> pd.DataFrame:
    parts = sorted((SRC / name / "trajectories").glob("part_*.csv"))
    if not parts:
        return pd.DataFrame()
    files = "[" + ",".join(f"'{p}'" for p in parts) + "]"
    df = con.execute(f"SELECT DISTINCT * FROM read_csv({files}, header=true, all_varchar=true)").df()
    return df


def num(s):
    return pd.to_numeric(s, errors="coerce")


def check_foggy_bottom_handedness(df) -> float:
    """Signed area of (23rd&I, 22nd&I, 23rd&H) intersection centroids.
    Real world (east, north): (0,1), (1,1), (0,0) -> negative (clockwise)."""
    c = df[df["lane"].isin([1, 2, 3])].groupby("lane")[["x", "y"]].mean()
    if len(c) < 3:
        return float("nan")
    p1, p2, p3 = c.loc[1].to_numpy(), c.loc[2].to_numpy(), c.loc[3].to_numpy()
    a, b = p2 - p1, p3 - p1
    return float(a[0] * b[1] - a[1] * b[0])


def convert(con, name: str, window_s: float) -> tuple[int, int]:
    raw = load(con, name)
    if raw.empty:
        print(f"{name}: no data, skipped", flush=True)
        return 0, 0
    df = pd.DataFrame({
        "id": num(raw["id"]).astype("int64"),
        "t": num(raw["time"]),
        "x": num(raw["xloc_kf"]),
        "y": -num(raw["yloc_kf"]),  # image y-down -> y-up
        "lane": num(raw["lane_kf"]),
        "length": num(raw["length_smoothed"]),
        "width": num(raw["width_smoothed"]),
        "run": num(raw["run_index"]).astype("int64") if "run_index" in raw else 0,
    })
    tm = raw["type_most_common"].str.strip().str.lower()
    if name == "foggy_bottom":
        code = num(tm).astype("Int64")
        df["agent_type"] = code.map(FB_TYPES).fillna("unknown")
        df["focal"] = (code == 4).fillna(False).to_numpy()
        df["vx"], df["vy"] = num(raw["speed_kf_x"]), -num(raw["speed_kf_y"])
    elif name == "i395":
        code = num(tm).astype("Int64")
        df["agent_type"] = code.map(I395_TYPES).fillna("unknown")
        df["focal"] = (code == 4).fillna(False).to_numpy()
    else:
        df["agent_type"] = tm.map(STR_TYPES).fillna("unknown")
        flag = raw["av"] if "av" in raw else raw.get("acc", pd.Series("no", index=raw.index))
        df["focal"] = flag.str.strip().str.lower().eq("yes").to_numpy()
    df = df.dropna(subset=["t", "x", "y"]).sort_values(["run", "id", "t"], kind="stable")
    df = df.drop_duplicates(["run", "id", "t"]).reset_index(drop=True)

    if name == "foggy_bottom":
        area = check_foggy_bottom_handedness(df)
        print(f"{name}: handedness check signed area = {area:.1f} "
              f"({'OK right-handed' if area < 0 else 'MIRRORED?'})", flush=True)

    key = (df["run"].to_numpy() * 10_000_000 + df["id"].to_numpy())
    t = df["t"].to_numpy()
    starts = segment_tracks(key, t, 1.0)
    seg = np.cumsum(starts) - 1
    if "vx" not in df:
        vx, vy = velocity(t, df["x"].to_numpy(), df["y"].to_numpy(), starts, smooth_win=1)
        df["vx"], df["vy"] = vx, vy
    vru = df["agent_type"].isin(["pedestrian", "cyclist"]).to_numpy()
    heading = heading_from_velocity(df["vx"].to_numpy(), df["vy"].to_numpy(), starts,
                                    np.where(vru, 0.3, 1.0))
    first = pd.Series(seg).groupby(key).transform("min").to_numpy()
    track_id = (df["run"].astype(str) + "_" + df["id"].astype(str) + "_"
                + pd.Series(seg - first).astype(str)).to_numpy()

    nominal = np.array([NOMINAL_DIMS[a] for a in df["agent_type"]], dtype=np.float32).reshape(-1, 2)
    length, width = df["length"].to_numpy(np.float32), df["width"].to_numpy(np.float32)
    imputed = ~(length > 0) | ~(width > 0)
    length = np.where(imputed, nominal[:, 0], length)
    width = np.where(imputed, nominal[:, 1], width)

    t0 = df.groupby("run")["t"].transform("min").to_numpy()
    widx = np.floor(np.round((t - t0) / window_s, 6)).astype(np.int64)
    run = df["run"].to_numpy()
    out = pd.DataFrame({
        "scenario_id": [f"tgsim_{name}_r{r}_{w:05d}" for r, w in zip(run, widx)],
        "track_id": track_id,
        "agent_type": df["agent_type"].to_numpy(),
        "timestamp_s": np.round(t - (t0 + widx * window_s), 3),
        "x_m": df["x"].to_numpy(), "y_m": df["y"].to_numpy(),
        "heading_rad": heading,
        "vx_mps": df["vx"].to_numpy(), "vy_mps": df["vy"].to_numpy(),
        "length_m": length.astype(np.float32), "width_m": width.astype(np.float32),
        "source": "tgsim", "location": name, "split": "all",
        "dims_imputed": imputed, "is_ego": False, "is_focal": df["focal"].to_numpy(bool),
    })
    out = out.sort_values(["scenario_id", "track_id", "timestamp_s"], kind="stable")
    DST.mkdir(parents=True, exist_ok=True)
    dest = DST / f"{name}.parquet"
    tmp = dest.with_suffix(".tmp")
    pq.write_table(to_table(out), tmp, compression="zstd", row_group_size=500_000)
    tmp.replace(dest)
    n_sc = out["scenario_id"].nunique()
    print(f"{name}: {len(out)} rows, {n_sc} scenarios, types "
          f"{out.agent_type.value_counts().to_dict()} -> {dest}", flush=True)
    return len(out), n_sc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--window-s", type=float, default=20.0)
    a = ap.parse_args()
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    rows = sc = 0
    for name in a.sets.split(","):
        r, s = convert(con, name, a.window_s)
        rows += r
        sc += s
    print(f"TGSIM done: {rows} rows, {sc} scenarios", flush=True)


if __name__ == "__main__":
    main()
