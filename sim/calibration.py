"""Sample simulated-driver parameters from learn/calibration.json (numpy only, no data needed).

    from sim.calibration import Calibration
    cal = Calibration.load()                       # None if the json is missing
    rng = np.random.default_rng(0)
    p = cal.sample_idm(rng, "freeway")            # {'v0': .., 'T': .., 's0': .., 'amax': .., 'bcomf': ..}
    walk = cal.sample("pedestrian_speed", rng)    # desired walking speed, m/s
    bike = cal.sample("cyclist_speed", rng)
    gap = cal.sample("lane_change_front_gap_m", rng)
"""
from __future__ import annotations

import json
import os

import numpy as np

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "learn", "calibration.json")
# calibration.json parameter name -> sim.agents.Vehicle attribute
SIM_NAMES = {"v0_mps": "v0", "T_s": "T", "s0_m": "s0", "a_mps2": "amax", "b_mps2": "bcomf"}


def sample_quantiles(dist: dict, rng: np.random.Generator, size=None):
    """Inverse-CDF sample from a {quantiles: {level: value}} entry (linear between levels, clamped to the
    outermost levels)."""
    q = sorted((float(k), float(v)) for k, v in dist["quantiles"].items())
    lv = np.array([a for a, _ in q])
    val = np.array([b for _, b in q])
    u = rng.uniform(lv[0], lv[-1], size)
    return np.interp(u, lv, val)


class Calibration:
    def __init__(self, data: dict):
        self.data = data

    @classmethod
    def load(cls, path: str = _PATH) -> "Calibration | None":
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return cls(json.load(f))

    def idm_fit(self, facility: str) -> dict:
        fac = self.data["idm"][facility]
        return fac[fac.get("recommended", "gap_replay_fit")]

    def sample_idm(self, rng: np.random.Generator, facility: str = "freeway", jitter: float = 0.05) -> dict:
        """One driver: a joint row of the recommended fit (keeps parameter correlations), +-jitter, clipped to
        the fit bounds. Returns sim attribute names (v0, T, s0, amax, bcomf)."""
        fit = self.idm_fit(facility)
        rows = fit["joint_samples"]["rows"]
        order = fit["joint_samples"]["order"]
        row = np.array(rows[rng.integers(len(rows))], float)
        row *= 1.0 + rng.uniform(-jitter, jitter, len(row))
        out = {}
        for name, val in zip(order, row):
            lo, hi = fit["params"][name]["bounds"]
            out[SIM_NAMES[name]] = float(np.clip(val, lo, hi))
        return out

    def sample(self, what: str, rng: np.random.Generator, size=None):
        d = self.data
        table = {
            "pedestrian_speed": lambda: d["pedestrian_speed"]["av2_urban"]["per_agent_median_moving_speed_mps"],
            "cyclist_speed": lambda: d["cyclist_speed"]["av2_urban"]["per_agent_median_moving_speed_mps"],
            "freeway_time_gap_s": lambda: d["time_headway"]["freeway"]["steady_following"][
                "time_gap_s (bumper to bumper / follower speed)"],
            "arterial_time_gap_s": lambda: d["time_headway"]["arterial"]["steady_following"][
                "time_gap_s (bumper to bumper / follower speed)"],
            "lane_change_front_gap_m": lambda: d["lane_change_gaps_freeway"]["mainline"]["front_gap_m"],
            "lane_change_rear_gap_m": lambda: d["lane_change_gaps_freeway"]["mainline"]["rear_gap_m"],
            "lane_change_front_gap_s": lambda: d["lane_change_gaps_freeway"]["mainline"]["front_gap_s"],
            "lane_change_rear_gap_s": lambda: d["lane_change_gaps_freeway"]["mainline"]["rear_gap_s"],
        }
        return sample_quantiles(table[what](), rng, size)
