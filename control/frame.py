"""Builds the driving brain's inputs from a real car: the map message and one sensor frame per planning tick, in the
same format the simulator sends (brain/driver.py). No simulator code is used."""
from __future__ import annotations

import hashlib
import math

import numpy as np

from perception.mapmatch import wrap

NEVER = -1.0
LANE_W = 3.6

# everything about our own car the brain expects in a frame and that does not change on a ride-along
_EGO = dict(
    id=0, kind="car", lc_d0=0.0, lc_t=0.0, lc_T=0.0, lc_dir=None, d_bias=0.0, lc_yaw=0.0, T=1.4, amax=1.6, bcomf=2.2, s0=2.5,
    politeness=0.3, runner="", cutin=False, target_exit=None, brake_until=NEVER, stall_until=NEVER, crashed_at=NEVER,
    next_lc_check=0.0, is_ego=True, dead=False, last_lane_id="", scripted=False, signal_habit=1.0, blinker_stuck=None,
    pending_lc=None, turn_sig_for="", yield_for=-1, yield_until=NEVER, yield_cool=NEVER, held_id=-1, backed=0.0,
    squeeze_t=NEVER, sig_for=-1, sig_until=NEVER, blink_on=None, blink_t=-1e9, lc_last=-1e9, lc_last_dir=None,
    hard_brake_t=-1e9, react=0.0, seen_lead=None, wx_fv=1.0, wx_fT=1.0, wx_bad=0.0, flags=[])


def ego_state(lane_id, s, d, x, y, h, v, a, limit, length=4.7, width=1.9, d_dot=0.0, route=(), stopped_since=NEVER, blinker=None):
    return dict(_EGO, lane=lane_id, s=s, d=d, x=x, y=y, h=h, v=v, a=a, a_cmd=a, d_dot=d_dot, v0=limit, length=length, width=width,
                route=list(route), stopped_since=stopped_since, stop_lane="", stop_t=NEVER, blinker=blinker, flags=[])


def _row(o, vx, vy):
    nan = float("nan")
    return [o["x"], o["y"], o["h"], o["v"], o["length"], o["width"], vx, vy, nan, nan, 0.0]


def frame(t, ego, others=(), cues=None):
    """`others`: observed vehicles (observed_vehicle)."""
    vx, vy = ego["v"] * math.cos(ego["h"]), ego["v"] * math.sin(ego["h"])
    objs = [{"c": "ego", "key": 0, "a": _row(ego, vx, vy), "seen": True}, *others]
    return {"t": t, "ego": ego, "objects": objs, "lamps": {}, "ego_abs": False, "slip": None,
            "cues": cues or {"class": "dry", "vis": 3000.0, "noise": 0.0}}


def observed_vehicle(key, matcher, x, y, vx, vy, h_road, a=0.0, prev_lane=None, still_since=NEVER, length=4.6, width=1.85):
    """A tracked vehicle as a row of a sensor frame, or None when it is in no lane we know. `h_road`: the way the road
    points there (a slow car's own velocity does not say where it is heading)."""
    v = math.hypot(vx, vy)
    h = math.atan2(vy, vx) if v > 3.0 else h_road
    if abs(wrap(h - h_road)) > 0.35:
        h = h_road
    fwd = vx * math.cos(h) + vy * math.sin(h)
    m = matcher.vehicle(x, y, h, prev_lane)
    if m is None or fwd < -1.0:
        return None
    ln, s, d, hl = m
    v = max(fwd, 0.0)
    if v < 0.4:
        v = vx = vy = 0.0
    o = {"id": key, "kind": "car", "length": length, "width": width, "x": x, "y": y, "h": h, "v": v, "a": a,
         "d_dot": -v * math.sin(wrap(h - hl)), "s": s, "d": d, "blinker": None, "crashed_at": NEVER, "stopped_since": still_since,
         "stop_lane": "", "stop_t": NEVER, "lane": ln.id, "flags": ["brake"] if a < -1.0 else []}
    return {"c": "veh", "key": key, "o": o, "a": _row(o, vx, vy), "seen": True}


def corridor(path, limit, name="drive", width=LANE_W, side_lanes=2, ahead=600.0, behind=150.0):
    """A map made of nothing but the road the drive went along: the lane we were in, and lanes beside it so that cars
    there have somewhere to be. It is not known whether *we* may use those, so they are not joined to ours: the planner
    is asked how it would drive this lane, not which lane it would choose."""
    p = np.asarray(path, float)
    t0, t1 = _unit(p[0] - p[min(5, len(p) - 1)]), _unit(p[-1] - p[-min(6, len(p))])
    p = np.concatenate([p[0] + t0 * np.arange(behind, 0, -5.0)[:, None], p, p[-1] + t1 * np.arange(5.0, ahead, 5.0)[:, None]])
    g = np.gradient(p, axis=0)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    n = np.stack([-g[:, 1], g[:, 0]], 1)  # to the left
    lanes = []
    for k in range(-side_lanes, side_lanes + 1):
        q = p + n * (k * width)
        lanes.append({"id": f"lane{k:+d}" if k else "own", "pts": q.tolist(), "width": width, "kind": "drive", "road": name,
                      "speed_limit": limit, "successors": [], "predecessors": [], "left": None, "right": None, "freeway": True,
                      "lc_ok_until": -1.0, "zk": None})
    lo, hi = p.min(0) - 50, p.max(0) + 50
    tag = hashlib.sha1(p.tobytes() + repr((limit, width, side_lanes)).encode()).hexdigest()[:16]  # (the brain keeps maps by it)
    return {"name": name, "cache_tag": f"{name}:{tag}", "bounds": [*lo.tolist(), *hi.tolist()], "lanes": lanes, "crosswalks": [], "destinations": []}


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)
