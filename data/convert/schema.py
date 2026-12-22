"""Common trajectory schema shared by every converter.

One row = one agent at one timestamp. Coordinates are metric, in a planar
frame that is consistent *within a scenario* (AV2: the city map frame;
NGSIM: state-plane coordinates shifted by a per-site origin, see
datasets/processed/ngsim_origins.json).

Required columns (in this order):
    scenario_id   string   globally unique ("av2_<uuid>", "ngsim_<site>_<n>")
    track_id      string   unique within the scenario
    agent_type    string   vehicle|pedestrian|cyclist|motorcycle|bus|truck|unknown
    timestamp_s   float64  seconds since the scenario start
    x_m, y_m      float64  position (m)
    heading_rad   float64  yaw, radians, CCW from +x; NaN if unknown
    vx_mps,vy_mps float64  velocity (m/s) in the same frame
    length_m      float32  agent length (m)
    width_m       float32  agent width (m)
    source        string   "av2" | "ngsim" | ...

Extra columns (after the required ones):
    location      string   city (AV2) or site (NGSIM: us-101, i-80, lankershim, peachtree)
    split         string   dataset split (AV2 train/val/test; NGSIM "all")
    dims_imputed  bool     True when length/width are per-type nominal values
                           (AV2 does not publish object sizes)
    is_ego        bool     True for the recording vehicle (AV2 track "AV")
    is_focal      bool     True for the AV2 focal (scored) agent
"""

from __future__ import annotations

import pyarrow as pa

AGENT_TYPES = ("vehicle", "pedestrian", "cyclist", "motorcycle", "bus", "truck", "unknown")

SCHEMA = pa.schema([
    ("scenario_id", pa.string()),
    ("track_id", pa.string()),
    ("agent_type", pa.string()),
    ("timestamp_s", pa.float64()),
    ("x_m", pa.float64()),
    ("y_m", pa.float64()),
    ("heading_rad", pa.float64()),
    ("vx_mps", pa.float64()),
    ("vy_mps", pa.float64()),
    ("length_m", pa.float32()),
    ("width_m", pa.float32()),
    ("source", pa.string()),
    ("location", pa.string()),
    ("split", pa.string()),
    ("dims_imputed", pa.bool_()),
    ("is_ego", pa.bool_()),
    ("is_focal", pa.bool_()),
])

# Nominal sizes used when a dataset publishes no dimensions (length, width in m).
NOMINAL_DIMS = {
    "vehicle": (4.6, 1.9),
    "pedestrian": (0.6, 0.6),
    "cyclist": (1.8, 0.7),
    "motorcycle": (2.2, 0.9),
    "bus": (12.0, 2.6),
    "truck": (10.0, 2.6),
    "unknown": (1.0, 1.0),
}


def to_table(df) -> pa.Table:
    """pandas DataFrame -> Arrow table with exactly SCHEMA (validates agent_type)."""
    bad = set(df["agent_type"].unique()) - set(AGENT_TYPES)
    if bad:
        raise ValueError(f"unknown agent_type values: {bad}")
    return pa.Table.from_pandas(df[[f.name for f in SCHEMA]], schema=SCHEMA, preserve_index=False)
