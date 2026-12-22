"""What the parts of the planner share: driving modes, an option (a lane and what limits us in it) and a candidate path."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brain.tracks import Actor, Ped

DEBUG_SCORES: list | None = None  # set to [] to collect score parts
_LOOK_TAU = np.array([0.5, 1.0, 1.5, 2.0, 2.5])  # s of road ahead the follow rule looks along for a bend
MPH = 0.44704
# How the driver wants it to feel. What a mode changes is pace and eagerness: how briskly it pulls away and
# corners, how close it follows, how readily it changes lanes for a faster one (`lc_bias`, `pace`, `settle`,
# `press0`) and how far over the limit it goes with a clear road (`over`: at most this share of the limit,
# and never more than this many m/s; it fades to nothing on a slippery road or in poor sight, see _over).
# No mode touches what keeps us and others safe: predictions, collision checks, red lights, giving way,
# people near the road, stopping within what we can see.
PROFILES = {
    "chill": dict(accels=[1.0, 0.5, 0.2, 0.0, -0.6, -1.2, -2.0, -3.0, -4.5, -6.0, -8.0], lat=1.8, T=2.0,
                  lc_T=4.5, comfort=2.0, amax=1.0, over=(0.0, 0.0), lc_bias=-1.0, pace=0.13, settle=12.0, press0=0.0),
    "normal": dict(accels=[1.5, 0.8, 0.3, 0.0, -0.8, -1.6, -2.5, -3.5, -5.0, -6.5, -8.0], lat=2.3, T=1.6,
                   lc_T=3.5, comfort=2.8, amax=1.5, over=(0.05, 3 * MPH), lc_bias=-0.5, pace=0.15, settle=8.0,
                   press0=0.0),
    "hurry": dict(accels=[2.2, 1.5, 0.8, 0.3, 0.0, -0.8, -1.6, -2.5, -3.5, -5.0, -6.5, -8.0], lat=2.7,
                  T=1.3, lc_T=3.1, comfort=3.2, amax=2.2, over=(0.10, 6 * MPH), lc_bias=-0.25, pace=0.21, settle=6.5,
                  press0=0.15),
    "madmax": dict(accels=[2.8, 2.0, 1.2, 0.5, 0.0, -0.8, -1.6, -2.5, -3.5, -5.0, -6.5, -8.0], lat=3.0,
                   T=1.1, lc_T=2.8, comfort=3.5, amax=2.8, over=(0.15, 10 * MPH), lc_bias=0.0, pace=0.28, settle=5.0,
                   press0=0.3),
}
PROFILES["assertive"] = PROFILES["hurry"]  # (its old name)
OVER_TOP = 10 * MPH   # never further over than this, whatever the mode and the speed slider add up to
EASE_BEND = 1.4       # m/s²: how we lose the speed that is too much for a bend we are already in
LC_ACCELS = (0.8, 0.0, -1.0, -2.5)


@dataclass
class Option:
    lat: str  # keep | left | right
    lane: object
    s0: float
    route: list
    px: np.ndarray
    py: np.ndarray
    ph: np.ndarray
    ps: np.ndarray
    plim: np.ndarray
    kap: np.ndarray
    d_of_t: np.ndarray
    stop_s: float | None = None
    stop_why: str = ""
    sig_cap: object = None  # speed along ps that leaves both ways out if the light ahead turns yellow
    stop_obj: object = None
    lead_gap: float | None = None
    lead_v: float = 0.0
    lead_obj: object = None
    route_cost: float = 0.0
    vcap: np.ndarray | None = None  # curve speed cap along ps (with braking preview)
    vcurve: np.ndarray | None = None  # ...the bends alone (vcap may also hold what people beside the road ask)
    lat_spec: tuple | None = None  # (d0, t0, T): lane-change offset d0 at clock t0, duration T
    lead_a: float = 0.0  # leader's current acceleration (only braking is extrapolated)
    ped_cap: np.ndarray | None = None  # speed along ps from which we can still stop for someone who steps out
    go: tuple | None = None  # (distance, time) of pulling away now along this path (lazy)

    def lead_disp(self, t):
        """How far the leader travels in time t if it keeps braking at its current rate (to a stop)."""
        v, a = self.lead_v, min(self.lead_a, 0.0)
        if a > -0.3:
            return v * t
        ts = v / -a
        tt = np.minimum(t, ts)
        return v * tt + 0.5 * a * tt * tt

    def lead_v_at(self, t):
        a = min(self.lead_a, 0.0)
        return max(self.lead_v + (a if a <= -0.3 else 0.0) * t, 0.0)


@dataclass
class Cand:
    name: str
    opt: Option
    kind: str  # const | follow
    a_target: float
    s: np.ndarray = None
    v: np.ndarray = None
    a: np.ndarray = None
    x: np.ndarray = None
    y: np.ndarray = None
    h: np.ndarray = None
    ok: bool = True
    why: str = ""
    score: float | None = None
    focus: list = field(default_factory=list)
    target0: float = 0.0  # un-jerk-limited accel the candidate asks for at k=0 (launch/hold intent)
    nudge: float | None = None  # in-lane evasive offset target (m, +right)


def fmt_kind(o):
    if isinstance(o, Ped):
        return "pedestrian"
    if isinstance(o, Actor):
        base = {"ped": "pedestrian", "child": "child", "bike": "cyclist", "debris": "debris"}.get(o.kind, o.kind)
        return ("wrong-way " + base) if "wrongway" in o.flags else base
    return {"car": "car", "truck": "truck", "bus": "bus", "bike": "cyclist"}.get(getattr(o, "kind", ""), "vehicle")


def sample_path(lanes, lane, s, route, length, step=1.0):
    xs, ys, hs, ss, lims, bounds = [], [], [], [], [], []
    acc = 0.0
    ri = 0
    cur = lane
    pos = s
    bounds.append((cur.id, 0.0))
    while acc < length:
        seg = min(cur.length - pos, length - acc)
        if seg > 1e-3:
            n = max(1, int(seg / step))
            loc = pos + np.linspace(0.0, seg, n + 1)[:-1]
            x, y, h = cur.poly.at(loc)
            xs.append(x)
            ys.append(y)
            hs.append(h)
            ss.append(acc + (loc - pos))
            lims.append(np.full(len(loc), cur.speed_limit))
            acc += seg
        if acc >= length:
            break
        nxt = route[ri] if ri < len(route) else None
        ri += 1
        if nxt is None:
            break
        cur = lanes[nxt]
        pos = 0.0
        bounds.append((cur.id, acc))
    if not xs:
        x, y, h = lane.poly.at(s)
        return (np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(h), np.zeros(1),
                np.full(1, lane.speed_limit), bounds, False)
    complete = acc >= length - 1e-6
    return (np.concatenate(xs), np.concatenate(ys), np.unwrap(np.concatenate(hs)), np.concatenate(ss),
            np.concatenate(lims), bounds, complete)
