"""Argoverse 2 Motion Forecasting -> common trajectory Parquet.

Reads datasets/av2/motion-forecasting/<split>/<id>/scenario_<id>.parquet and
writes datasets/processed/trajectories/av2_<split>/part-XXXXX.parquet
(~1000 scenarios per file). Resumable: existing parts are skipped (parts are
built from a fixed, sorted scenario list, so delete a split's directory if
more scenarios were downloaded after it was converted).

Run with python -I (isolated) since inputs are untrusted downloads:
    uv run --project data python -I data/convert/av2.py --split val
    uv run --project data python -I data/convert/av2.py --split train   # documented, slower

AV2 object_type -> agent_type:
    vehicle->vehicle, bus->bus, pedestrian->pedestrian, cyclist->cyclist,
    motorcyclist->motorcycle, static/background/construction/riderless_bicycle/unknown->unknown
AV2 provides no object sizes: length/width are per-type nominal values (dims_imputed=True).
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from schema import NOMINAL_DIMS, SCHEMA, to_table  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "datasets" / "av2" / "motion-forecasting"
DST = REPO / "datasets" / "processed" / "trajectories"

TYPE_MAP = {
    "vehicle": "vehicle", "bus": "bus", "pedestrian": "pedestrian", "cyclist": "cyclist",
    "motorcyclist": "motorcycle", "static": "unknown", "background": "unknown",
    "construction": "unknown", "riderless_bicycle": "unknown", "unknown": "unknown",
}
COLS = ["track_id", "object_type", "timestep", "position_x", "position_y", "heading",
        "velocity_x", "velocity_y", "scenario_id", "focal_track_id", "city"]


def convert_one(path: Path, split: str) -> pd.DataFrame | None:
    try:
        df = pq.read_table(path, columns=COLS).to_pandas()
    except Exception as e:  # noqa: BLE001 - a corrupt/partial file shouldn't kill the batch
        print(f"skip unreadable {path}: {e}", file=sys.stderr)
        return None
    agent = df["object_type"].map(TYPE_MAP).fillna("unknown")
    dims = np.array([NOMINAL_DIMS[a] for a in agent], dtype=np.float32).reshape(-1, 2)
    out = pd.DataFrame({
        "scenario_id": "av2_" + df["scenario_id"],
        "track_id": df["track_id"].astype(str),
        "agent_type": agent,
        "timestamp_s": df["timestep"].astype(np.float64) * 0.1,
        "x_m": df["position_x"], "y_m": df["position_y"],
        "heading_rad": df["heading"],
        "vx_mps": df["velocity_x"], "vy_mps": df["velocity_y"],
        "length_m": dims[:, 0], "width_m": dims[:, 1],
        "source": "av2",
        "location": df["city"],
        "split": split,
        "dims_imputed": True,
        "is_ego": df["track_id"] == "AV",
        "is_focal": df["track_id"] == df["focal_track_id"],
    })
    out.loc[out["is_ego"], "agent_type"] = "vehicle"
    return out


def convert_batch(args) -> tuple[str, int, int]:
    paths, split, dest = args
    frames = [f for p in paths if (f := convert_one(Path(p), split)) is not None]
    if not frames:
        return dest, 0, 0
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["scenario_id", "track_id", "timestamp_s"], kind="stable")
    tmp = Path(dest + ".tmp")
    pq.write_table(to_table(df), tmp, compression="zstd", row_group_size=250_000)
    tmp.replace(dest)
    return dest, len(frames), len(df)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--per-file", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    root = SRC / a.split
    # Only scenarios whose download finished (no .part leftovers).
    paths = sorted(str(p) for p in root.glob("*/scenario_*.parquet"))
    print(f"{len(paths)} {a.split} scenarios found", flush=True)
    out_dir = DST / f"av2_{a.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(0, len(paths), a.per_file):
        dest = out_dir / f"part-{i // a.per_file:05d}.parquet"
        if dest.exists():
            continue
        jobs.append((paths[i:i + a.per_file], a.split, str(dest)))
    print(f"{len(jobs)} parts to write -> {out_dir}", flush=True)
    n_sc = n_rows = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for dest, sc, rows in ex.map(convert_batch, jobs):
            n_sc += sc
            n_rows += rows
            print(f"  {Path(dest).name}: {sc} scenarios, {rows} rows", flush=True)
    print(f"done: +{n_sc} scenarios, +{n_rows} rows (schema: {len(SCHEMA)} cols)", flush=True)


if __name__ == "__main__":
    main()
