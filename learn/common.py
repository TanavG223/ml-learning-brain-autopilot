"""Shared constants for the learned predictor (numpy only: imported at inference time)."""
from __future__ import annotations

import zlib

HIST = 21  # 2.0 s of history at 10 Hz, oldest first, last = now
FUT = 25  # 5.0 s of future at 0.2 s steps
FUT_STRIDE = 2  # future points every 2 frames of 10 Hz data
MODES = 6
K_NB = 4  # neighbours per target
NB_RADIUS = 50.0  # metres
DT_HIST = 0.1
DT_FUT = 0.2

# model type classes
T_VEHICLE, T_LARGE, T_CYCLIST, T_PED, T_MOTO = range(5)
N_TYPES = 5
TYPE_NAMES = ["vehicle", "large", "cyclist", "pedestrian", "motorcycle"]

# dataset agent_type -> class (None = not a road user, skipped)
DATA_TYPE = {
    "vehicle": T_VEHICLE,
    "truck": T_LARGE,
    "bus": T_LARGE,
    "cyclist": T_CYCLIST,
    "pedestrian": T_PED,
    "motorcycle": T_MOTO,
}
# simulator kinds -> class
SIM_KIND = {"car": T_VEHICLE, "truck": T_LARGE, "bus": T_LARGE, "bike": T_CYCLIST, "ped": T_PED,
            "motorcycle": T_MOTO}


def split_of(scenario_id: str) -> str:
    """Deterministic scenario-level split: 85% train, 5% val (early stopping), 10% test."""
    b = zlib.crc32(scenario_id.encode()) % 100
    return "train" if b < 85 else ("val" if b < 90 else "test")
