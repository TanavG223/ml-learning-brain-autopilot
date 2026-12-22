"""NGSIM (data.transportation.gov 8ect-6jqj) -> common trajectory Parquet.

Steps
  1. CSV parts -> datasets/ngsim/ngsim_raw.parquet (all 25 original columns,
     exact duplicate rows of the Socrata export removed).
  2. Per site (us-101, i-80, lankershim, peachtree):
       - positions from Global_X/Global_Y (state-plane feet) -> metres, shifted
         by a per-site origin (datasets/processed/ngsim_origins.json), so
         intersections/turns on the arterials keep true geometry;
       - one vehicle_id can be reused across recording periods, so tracks are
         split wherever a vehicle's timeline has a gap > 1 s
         (track_id = "<vehicle_id>_<segment>");
       - velocity = central difference of position, then a 0.5 s centred
         moving average (raw NGSIM positions are noisy); heading = atan2(vy, vx)
         when speed > 1 m/s, otherwise carried from the nearest moving sample
         (NaN for vehicles that never move);
       - v_Class 1/2/3 -> motorcycle/vehicle/truck; length/width ft -> m;
       - the continuous recording is cut into fixed windows (default 20 s);
         each window is one scenario "ngsim_<site>_<window index>".
  Output: datasets/processed/trajectories/ngsim/<site>.parquet

Peachtree is NOT converted by default: in the public table its two recording
periods (12:45-13:00 and 16:00-16:15) share Global_Time (= constant +
Frame_ID*100), Frame_ID and reused Vehicle_IDs, so the periods are overlaid
(56k (vehicle_id, time) keys carry two different positions). Track identity
survives as (Vehicle_ID, Total_Frames) but ~46% of tracks cannot be assigned
to a period (Preceding/Following links only connect ~54% into two
components). `--sites peachtree` converts it anyway, with periods overlaid.

Run (isolated interpreter; inputs are untrusted downloads):
    uv run --project data python -I data/convert/ngsim.py [--window-s 20]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from kinematics import heading_from_velocity, segment_tracks, velocity  # noqa: E402
from schema import to_table  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "datasets" / "ngsim"
DST = REPO / "datasets" / "processed" / "trajectories" / "ngsim"
ORIGINS = REPO / "datasets" / "processed" / "ngsim_origins.json"
FT = 0.3048

# Commonly used CRS for the Global_X/Y columns (per NGSIM docs; treat as assumed).
SITE_CRS = {
    "us-101": "EPSG:2229 (NAD83 / California zone 5, US ft) - assumed",
    "lankershim": "EPSG:2229 (NAD83 / California zone 5, US ft) - assumed",
    "i-80": "EPSG:2227 (NAD83 / California zone 3, US ft) - assumed",
    "peachtree": "EPSG:2240 (NAD83 / Georgia West, US ft) - assumed",
}
CLASS_MAP = {1: "motorcycle", 2: "vehicle", 3: "truck"}

CSV_TYPES = {
    "vehicle_id": "BIGINT", "frame_id": "BIGINT", "total_frames": "BIGINT", "global_time": "BIGINT",
    "local_x": "DOUBLE", "local_y": "DOUBLE", "global_x": "DOUBLE", "global_y": "DOUBLE",
    "v_length": "DOUBLE", "v_width": "DOUBLE", "v_class": "INTEGER", "v_vel": "DOUBLE",
    "v_acc": "DOUBLE", "lane_id": "INTEGER", "o_zone": "VARCHAR", "d_zone": "VARCHAR",
    "int_id": "VARCHAR", "section_id": "VARCHAR", "direction": "VARCHAR", "movement": "VARCHAR",
    "preceding": "BIGINT", "following": "BIGINT", "space_headway": "DOUBLE",
    "time_headway": "DOUBLE", "location": "VARCHAR",
}


def build_raw(con) -> Path:
    raw = SRC / "ngsim_raw.parquet"
    if raw.exists():
        return raw
    parts = sorted((SRC / "trajectories").glob("part_*.csv"))
    if not parts:
        sys.exit("no NGSIM CSV parts found; run data/download/ngsim.py first")
    files = "[" + ",".join(f"'{p}'" for p in parts) + "]"
    types = "{" + ",".join(f"'{k}':'{v}'" for k, v in CSV_TYPES.items()) + "}"
    tmp = raw.with_suffix(".tmp.parquet")
    con.execute(f"""
        COPY (
          SELECT DISTINCT * FROM read_csv({files}, header=true, columns={types})
          ORDER BY location, vehicle_id, global_time
        ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)
    """)
    tmp.replace(raw)
    n = con.execute(f"SELECT count(*) FROM '{raw}'").fetchone()[0]
    print(f"raw parquet: {n} rows (after exact-duplicate removal) -> {raw}", flush=True)
    return raw


def convert_site(con, raw: Path, site: str, window_s: float, origins: dict) -> tuple[int, int]:
    df = con.execute(f"""
        SELECT vehicle_id, global_time, global_x, global_y, v_length, v_width, v_class
        FROM '{raw}' WHERE location = '{site}'
        QUALIFY row_number() OVER (PARTITION BY vehicle_id, global_time ORDER BY frame_id) = 1
        ORDER BY vehicle_id, global_time
    """).df()
    if df.empty:
        return 0, 0
    x = df["global_x"].to_numpy() * FT
    y = df["global_y"].to_numpy() * FT
    ox, oy = float(np.floor(x.min() / 100) * 100), float(np.floor(y.min() / 100) * 100)
    origins[site] = {"origin_x_m": ox, "origin_y_m": oy, "crs": SITE_CRS.get(site, "unknown"),
                     "note": "x_m = Global_X*0.3048 - origin_x_m; y_m = Global_Y*0.3048 - origin_y_m"}
    x -= ox
    y -= oy
    t_ms = df["global_time"].to_numpy()
    vid = df["vehicle_id"].to_numpy()
    t = t_ms / 1000.0
    starts = segment_tracks(vid, t, 1.0)
    seg = np.cumsum(starts) - 1
    # readable per-vehicle segment index
    first_seg_of_vid = pd.Series(seg).groupby(vid).transform("min").to_numpy()
    track_id = pd.Series(vid).astype(str) + "_" + pd.Series(seg - first_seg_of_vid).astype(str)
    vx, vy = velocity(t, x, y, starts, smooth_win=5)
    heading = heading_from_velocity(vx, vy, starts, 1.0)

    t0 = t_ms.min()
    win_ms = int(window_s * 1000)
    widx = (t_ms - t0) // win_ms
    win_start = t0 + widx * win_ms

    out = pd.DataFrame({
        "scenario_id": [f"ngsim_{site}_{w:05d}" for w in widx],
        "track_id": track_id.to_numpy(),
        "agent_type": pd.Series(df["v_class"]).map(CLASS_MAP).fillna("unknown").to_numpy(),
        "timestamp_s": (t_ms - win_start) / 1000.0,
        "x_m": x, "y_m": y, "heading_rad": heading, "vx_mps": vx, "vy_mps": vy,
        "length_m": (df["v_length"].to_numpy() * FT).astype(np.float32),
        "width_m": (df["v_width"].to_numpy() * FT).astype(np.float32),
        "source": "ngsim", "location": site, "split": "all",
        "dims_imputed": False, "is_ego": False, "is_focal": False,
    })
    out = out.sort_values(["scenario_id", "track_id", "timestamp_s"], kind="stable")
    DST.mkdir(parents=True, exist_ok=True)
    dest = DST / f"{site}.parquet"
    tmp = dest.with_suffix(".tmp")
    pq.write_table(to_table(out), tmp, compression="zstd", row_group_size=500_000)
    tmp.replace(dest)
    n_sc = out["scenario_id"].nunique()
    print(f"{site}: {len(out)} rows, {n_sc} scenarios, {seg.max() + 1} tracks -> {dest}", flush=True)
    return len(out), n_sc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-s", type=float, default=20.0)
    ap.add_argument("--sites", default="us-101,i-80,lankershim")
    a = ap.parse_args()
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    raw = build_raw(con)
    origins = json.loads(ORIGINS.read_text()) if ORIGINS.exists() else {}
    tot_rows = tot_sc = 0
    for site in a.sites.split(","):
        if site == "peachtree":
            print("WARNING: peachtree periods are overlaid in the source table (see docstring)", flush=True)
        r, s = convert_site(con, raw, site, a.window_s, origins)
        tot_rows += r
        tot_sc += s
    ORIGINS.parent.mkdir(parents=True, exist_ok=True)
    ORIGINS.write_text(json.dumps(origins, indent=2))
    print(f"NGSIM done: {tot_rows} rows, {tot_sc} scenarios (window {a.window_s}s)", flush=True)


if __name__ == "__main__":
    main()
