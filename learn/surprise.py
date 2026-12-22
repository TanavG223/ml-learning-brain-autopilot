"""Learned "surprise" model: which road users is the brain's own prediction about to get wrong?

Self-supervised from the simulator, with no hand labels and no access to any script:

  * at time t the brain predicts every agent's position 2 s ahead (its ordinary, risk-free hypotheses);
  * at t + 2 s it sees where the agent actually is;
  * if *none* of its hypotheses came within a few metres, the agent "surprised" it: label 1, else 0.

The input is only what the cameras showed up to time t (kind, speed, acceleration history, lane offset /
drift, the online behaviour statistics, where it is relative to us). A small MLP learns
P(surprise | observations), and the planner turns that into extra caution through the same channels the
behaviour model already uses (wider margins, wander / brake-check hypotheses, longer headway, overtake).

Inference is numpy only (runs on the device); training (`python -m learn.train_surprise`) is numpy too.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

KINDS = ("car", "truck", "bus", "moto", "bike", "ped", "child")
HORIZON_K = 9  # TIMES[9] = 2.0 s
MISS_M = {"ped": 1.2, "child": 1.2, "bike": 1.6}  # others: 2.5 m
CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "surprise.npz"
FEATS = [*(f"kind_{k}" for k in KINDS), "kind_other", "lane_mis", "v", "a", "a_min", "a_max", "abs_d",
         "abs_d_dot", "d_dot_max", "weave", "hard_brakes", "excursions", "lurches", "speed_dev", "yaw_rate",
         "against_lane", "hist_len", "lon", "lat", "dist", "closing", "speed_cv", "blinker", "blink_for", "unsignalled"]


def miss_threshold(kind: str) -> float:
    return MISS_M.get(kind, 2.5)


def features(tr, o, ego) -> np.ndarray:
    """Observation-only feature vector for one tracked agent (tr = agent_model.Track, o = perceived proxy)."""
    f = np.zeros(len(FEATS), np.float32)
    kind = getattr(o, "kind", "ped") or "ped"
    if kind in KINDS:
        f[KINDS.index(kind)] = 1.0
    else:
        f[len(KINDS)] = 1.0
    i = len(KINDS) + 1
    # NB: nothing here tells a scripted test agent from ordinary traffic — only how it moves
    f[i] = min(tr.lane_mis, 1.6)
    hist = list(tr.hist)
    v = float(getattr(o, "v", 0.0))
    acc = []
    for (t0, v0, *_), (t1, v1, *_) in zip(hist, hist[1:]):
        if t1 - t0 > 1e-3:
            acc.append((v1 - v0) / (t1 - t0))
    acc = acc[-15:]
    dds = [h[3] for h in hist[-15:]]
    d, dd = (hist[-1][2], hist[-1][3]) if hist else (0.0, 0.0)  # lane-relative, same for every agent
    vx, vy = getattr(o, "vx", None), getattr(o, "vy", None)
    if vx is None:
        vx, vy = v * math.cos(o.h), v * math.sin(o.h)
    # turn rate and speed variability from the observed track (identical for every agent type)
    yaw = 0.0
    if len(hist) >= 2 and hist[-1][0] - hist[-2][0] > 1e-3:
        dh = (hist[-1][4] - hist[-2][4] + math.pi) % (2 * math.pi) - math.pi
        yaw = abs(dh) / (hist[-1][0] - hist[-2][0]) if v > 0.5 else 0.0
    vs = [h[1] for h in hist[-30:]]
    speed_cv = float(np.std(vs) / max(np.mean(vs), 1.0)) if len(vs) > 2 else 0.0
    ch, sh = math.cos(ego.h), math.sin(ego.h)
    dx, dy = o.x - ego.x, o.y - ego.y
    lon, lat = dx * ch + dy * sh, -dx * sh + dy * ch
    dist = math.hypot(dx, dy)
    # closing speed (positive = getting closer)
    rvx, rvy = vx - ego.v * ch, vy - ego.v * sh
    closing = -(dx * rvx + dy * rvy) / max(dist, 1.0)
    vals = [
        min(v, 40.0) / 10.0,
        float(np.clip(acc[-1] if acc else 0.0, -10, 10)) / 3.0,
        float(np.clip(min(acc) if acc else 0.0, -10, 10)) / 3.0,
        float(np.clip(max(acc) if acc else 0.0, -10, 10)) / 3.0,
        min(abs(d), 3.0),
        min(abs(dd), 3.0),
        min(max((abs(x) for x in dds), default=0.0), 3.0),
        min(tr.weave, 3.0),
        min(tr.hard_brakes, 3.0),
        min(tr.excursions, 3.0),
        min(tr.lurches, 3.0),
        min(tr.speed_dev, 2.0),
        min(yaw, 2.0),
        1.0 if tr.against else 0.0,
        min(len(hist), 30) / 30.0,
        float(np.clip(lon, -80, 80)) / 40.0,
        float(np.clip(lat, -40, 40)) / 10.0,
        min(dist, 80.0) / 40.0,
        float(np.clip(closing, -30, 30)) / 10.0,
        min(speed_cv, 2.0),
        1.0 if getattr(o, "blinker", None) else 0.0,
        min(tr.blink_for, 10.0) / 10.0,
        min(tr.unsignalled, 3.0),
    ]
    f[i + 1:i + 1 + len(vals)] = vals
    return f


class SurpriseModel:
    """2-layer MLP, numpy inference. P(the brain's 2 s prediction of this agent will miss)."""

    def __init__(self, params: dict | None = None):
        self.p = params

    @classmethod
    def load(cls, path: Path = CKPT):
        if os.environ.get("FSD_LEARNED_RISK", "1") == "0" or not Path(path).exists():
            return cls(None)
        z = np.load(path)
        return cls({k: z[k] for k in z.files})

    @property
    def ok(self) -> bool:
        return self.p is not None

    def prob(self, X: np.ndarray) -> np.ndarray:
        p = self.p
        h = np.maximum(0.0, ((X - p["mu"]) / p["sd"]) @ p["W1"] + p["b1"])
        h = np.maximum(0.0, h @ p["W2"] + p["b2"])
        z = h @ p["W3"] + p["b3"]
        return 1.0 / (1.0 + np.exp(-np.clip(z[:, 0], -30.0, 30.0)))

    def calibrated(self, p: float, kind_idx: int) -> float:
        """0 for ordinary agents; rises from the top-5 % to the top-0.5 % of predicted surprise for its kind."""
        lo, hi = float(self.p["q_lo"][kind_idx]), float(self.p["q_hi"][kind_idx])
        return min(1.0, max(0.0, (p - lo) / max(hi - lo, 1e-3)))

    def base_rate(self, kind_idx: int) -> float:
        """Typical surprise probability for an ordinary agent of this kind (from training data)."""
        return float(self.p["base"][kind_idx])
