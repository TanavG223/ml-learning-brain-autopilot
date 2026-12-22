"""Weather: road grip, visibility and camera degradation — ground truth for the sim only.

The ego brain never reads this module. It has to *infer* conditions the way a real car does: from
what its cameras see (wet sheen, spray, snow, haze → planner/conditions.py gets a noisy, lagged
camera classification) and from how the car actually responds when it brakes or accelerates
(wheel-slip / IMU). Everything here is physics or optics that the world applies to everyone.

Conditions vary in space (fog banks, puddles, black-ice patches) and, in "changing" mode, in time
(rain starts, fog rolls in), so a drive is never one fixed setting.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

G = 9.81

# mu: tyre-road friction coefficient (dry asphalt ≈ 1.0). vis: meteorological visibility (m).
# rain/fog/snow: 0..1 intensity (rendering, camera noise, spray). Values from road-safety literature
# ranges: wet asphalt 0.5–0.8, standing water / hydroplaning 0.1–0.4, packed snow 0.2–0.4, ice 0.05–0.15;
# fog: visibility < 1000 m (fog), < 200 m (thick), < 50 m (dense).
PRESETS: dict[str, dict] = {
    "clear":      dict(mu=1.00, vis=3000.0, rain=0.0, fog=0.0, snow=0.0),
    "rain":       dict(mu=0.72, vis=700.0, rain=0.5, fog=0.10, snow=0.0),
    "heavy_rain": dict(mu=0.55, vis=220.0, rain=1.0, fog=0.25, snow=0.0),
    "fog":        dict(mu=0.88, vis=120.0, rain=0.0, fog=0.70, snow=0.0),
    "dense_fog":  dict(mu=0.85, vis=50.0, rain=0.0, fog=1.00, snow=0.0),
    "snow":       dict(mu=0.35, vis=260.0, rain=0.0, fog=0.30, snow=1.0),
    "storm":      dict(mu=0.50, vis=120.0, rain=1.0, fog=0.45, snow=0.0),
}
KINDS = tuple(PRESETS) + ("changing",)
LABEL = {"clear": "Clear", "rain": "Rain", "heavy_rain": "Heavy rain", "fog": "Fog", "dense_fog": "Dense fog",
         "snow": "Snow", "storm": "Storm", "changing": "Changing"}


@dataclass
class Patch:
    x: float
    y: float
    r: float
    kind: str        # "fogbank" | "puddle" | "ice"
    k: float         # multiplier on vis (fogbank) or mu (puddle / ice)

    def to_json(self):
        return {"x": round(self.x, 1), "y": round(self.y, 1), "r": round(self.r, 1), "kind": self.kind}


@dataclass
class Weather:
    name: str = "clear"
    seed: int = 0
    bbox: tuple = (0.0, 0.0, 500.0, 500.0)
    cur: dict = field(default_factory=lambda: dict(PRESETS["clear"]))
    patches: list = field(default_factory=list)
    _from: dict | None = None
    _to: dict | None = None
    _blend_t0: float = 0.0
    _next_change: float = 0.0
    phase: str = "clear"

    def __post_init__(self):
        self.rng = random.Random(self.seed * 7717 + 13)
        if self.name not in KINDS:
            self.name = "clear"
        start = self.name if self.name != "changing" else self.rng.choice(["clear", "rain", "fog"])
        self.phase = start
        self.cur = dict(PRESETS[start])
        self._next_change = self.rng.uniform(40.0, 90.0)
        self._make_patches()

    # ------------------------------------------------------------------ setup
    def _make_patches(self):
        x0, y0, x1, y1 = self.bbox
        area = max((x1 - x0) * (y1 - y0), 1.0)
        rng = self.rng
        self.patches = []
        c = self.cur
        n_fog = int(area / 60000.0 * (1 + 4 * c["fog"])) if c["fog"] > 0.05 or c["rain"] > 0.6 else 0
        for _ in range(n_fog):
            self.patches.append(Patch(rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(30, 90), "fogbank",
                                      rng.uniform(0.3, 0.6)))
        if c["rain"] > 0.3:
            for _ in range(int(area / 12000.0 * c["rain"])):
                self.patches.append(Patch(rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(3, 9), "puddle",
                                          rng.uniform(0.35, 0.6)))  # standing water: hydroplaning risk
        if c["snow"] > 0.5:
            for _ in range(int(area / 15000.0)):
                self.patches.append(Patch(rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(4, 14), "ice",
                                          rng.uniform(0.3, 0.5)))  # black ice: mu ≈ 0.1–0.18
        # spatial lookup grid (patches are few, but this runs per vehicle per tick)
        self._grid: dict[tuple, list] = {}
        for p in self.patches:
            for gx in range(int((p.x - p.r) // 50), int((p.x + p.r) // 50) + 1):
                for gy in range(int((p.y - p.r) // 50), int((p.y + p.r) // 50) + 1):
                    self._grid.setdefault((gx, gy), []).append(p)

    # ------------------------------------------------------------------ time
    def step(self, t: float):
        if self.name != "changing":
            return
        if self._to is None and t >= self._next_change:
            nxt = self.rng.choice([k for k in PRESETS if k != self.phase])
            self._from, self._to, self._blend_t0 = dict(self.cur), dict(PRESETS[nxt]), t
            self.phase = nxt
        if self._to is not None:
            a = min(1.0, (t - self._blend_t0) / 25.0)  # conditions shift over ~25 s
            self.cur = {k: self._from[k] + (self._to[k] - self._from[k]) * a for k in self._to}
            if a >= 1.0:
                self._from = self._to = None
                self._next_change = t + self.rng.uniform(60.0, 150.0)
                self._make_patches()

    # ------------------------------------------------------------------ queries
    def _patches_at(self, x, y):
        return self._grid.get((int(x // 50), int(y // 50)), ())

    def mu_at(self, x: float, y: float) -> float:
        mu = self.cur["mu"]
        for p in self._patches_at(x, y):
            if p.kind in ("puddle", "ice") and (x - p.x) ** 2 + (y - p.y) ** 2 < p.r * p.r:
                mu = min(mu, self.cur["mu"] * p.k)
        return mu

    def vis_at(self, x: float, y: float) -> float:
        v = self.cur["vis"]
        for p in self._patches_at(x, y):
            if p.kind == "fogbank" and (x - p.x) ** 2 + (y - p.y) ** 2 < p.r * p.r:
                v = min(v, max(self.cur["vis"] * p.k, 25.0))
        return v

    @property
    def active(self) -> bool:
        c = self.cur
        return c["mu"] < 0.99 or c["vis"] < 2000 or c["rain"] > 0 or c["fog"] > 0 or c["snow"] > 0

    def to_json(self):
        c = self.cur
        return {"name": self.name, "phase": self.phase, "label": LABEL.get(self.phase, self.phase),
                "mu": round(c["mu"], 2), "vis": round(c["vis"]), "rain": round(c["rain"], 2),
                "fog": round(c["fog"], 2), "snow": round(c["snow"], 2),
                "patches": [p.to_json() for p in self.patches[:200]]}


def map_bbox(roadmap) -> tuple:
    xs, ys = [], []
    for ln in roadmap.lanes.values():
        p = ln.poly.pts
        xs += [float(p[:, 0].min()), float(p[:, 0].max())]
        ys += [float(p[:, 1].min()), float(p[:, 1].max())]
    if not xs:
        return (0.0, 0.0, 500.0, 500.0)
    return (min(xs), min(ys), max(xs), max(ys))


def grip_limits(mu: float):
    """(max braking decel, max drive accel) the tyres can transmit, m/s². ABS keeps ~0.9 of peak."""
    return 0.92 * mu * G, max(0.45 * mu * G, 0.8)


def badness(cur: dict) -> float:
    """How bad the conditions are for driving, 0 = fine (slippery road and poor visibility both count)."""
    return (1.0 - cur["mu"]) + max(0.0, (300.0 - cur["vis"]) / 300.0) * 0.7


def human_adapt(rng: random.Random | None, cur: dict, oblivious: bool | None = None):
    """How an NPC driver adapts to conditions: (speed factor, headway factor). Most slow down and leave
    more room; some don't (the ones who crash in the rain). `oblivious`: this driver is one of those
    (a fixed trait); None = draw it from rng."""
    bad = badness(cur)
    if bad < 0.05:
        return 1.0, 1.0
    if oblivious is None:
        oblivious = rng.random() < 0.18
    if oblivious:  # drives as if it were dry
        return 1.0 - 0.05 * bad, 1.0
    return max(0.45, 1.0 - 0.45 * bad), 1.0 + 0.9 * bad


def lateral_limit(mu: float) -> float:
    return 0.85 * mu * G


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


__all__ = ["PRESETS", "KINDS", "LABEL", "Weather", "map_bbox", "grip_limits", "human_adapt", "badness", "lateral_limit",
           "clamp", "G"]

_ = math  # (kept for callers that import math helpers from here)
