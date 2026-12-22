"""The simulator's end of the wire to the driving brain. Plain data only, both ways:

* `hello(world)`        once per drive: the map data a car's map provider would ship (lanes, connections,
                        widths, limits, junction / signal-group membership, crosswalks, destinations).
* `sense(world, ids)`   every planning tick, *inside* World.perceived_view(ids): what the car's own sensors
                        report — its own state (localisation, speed, IMU), the road users its cameras are
                        tracking (as observed: pose, speed, size, lamps; never plans or scripts), the
                        signal heads the front camera has in view and what they show, road-surface cues,
                        ABS and wheel-slip readings.
* `act(world, out)`     the brain's answer: throttle / brake, lane-change requests, in-lane offset, turn
                        signal and the lanes it means to take at the next forks — applied to the car.

Nothing in here imports the brain, and the brain cannot import this (tests/test_separation.py).
"""
from __future__ import annotations

import math
from dataclasses import fields

import numpy as np

from .agents import Actor, Ped, Vehicle

VEH_KEYS = ("id", "kind", "length", "width", "x", "y", "h", "v", "a", "d_dot", "s", "d", "blinker", "crashed_at",
            "stopped_since", "stop_lane", "stop_t")
PED_KEYS = ("id", "length", "width", "z", "x", "y", "v", "h", "vx", "vy", "crashed_at", "crosswalk", "waiting")
ACT_KEYS = ("id", "kind", "length", "width", "x", "y", "h", "v", "a", "vx", "vy", "yaw_rate", "crashed_at",
            "lvl", "zc", "lvl_xy", "s", "d")
EGO_SKIP = {"lane", "flags", "route"}
EGO_FIELDS = tuple(f.name for f in fields(Vehicle) if f.name not in EGO_SKIP)
LANE_KEYS = ("width", "kind", "road", "speed_limit", "successors", "predecessors", "left", "right", "signal",
             "phase", "movement", "node", "control", "pri", "lc_ok_until", "aux", "exit_name", "is_bike",
             "freeway", "level", "lvl_s0", "lvl_s1")
LAMP_W, LAMP_PX = 0.30, 5.0  # the front camera's lamp-reading reach (sim.observe)


def map_data(world) -> dict:
    """The map as plain data (built once per map object)."""
    m = world.map
    got = getattr(m, "_bus_data", None)
    if got is not None:
        return got
    lanes = []
    for ln in m.lanes.values():
        rec = {"id": ln.id, "pts": ln.poly.pts.tolist()}
        for k in LANE_KEYS:
            v = getattr(ln, k)
            rec[k] = list(v) if isinstance(v, list) else v
        rec["zk"] = None if ln.zk is None else np.asarray(ln.zk, float).tolist()
        lanes.append(rec)
    data = {
        "name": m.name, "cache_tag": getattr(m, "cache_tag", None), "bounds": list(m.bounds),
        "lanes": lanes,
        "crosswalks": [{"id": c.id, "node": c.node, "signal": c.signal, "walk_group": c.walk_group,
                        "a": list(c.a), "b": list(c.b), "poly": [list(p) for p in c.poly], "marked": c.marked}
                       for c in m.crosswalks],
        "destinations": [{"id": d.id, "name": d.name, "lane": d.lane, "s": d.s, "x": d.x, "y": d.y}
                         for d in m.destinations],
    }
    m._bus_data = data
    return data


def hello(world) -> dict:
    return {"map": map_data(world), "multilevel": bool(world._multilevel), "elevated": bool(world.elevated)}


def _ego_state(world) -> dict:
    ego = world.ego
    d = {k: getattr(ego, k) for k in EGO_FIELDS}
    d["lane"] = ego.lane.id
    d["flags"] = sorted(ego.flags)
    d["route"] = list(ego.route)
    if d.get("pending_lc") is not None:
        d["pending_lc"] = list(d["pending_lc"])
    if d.get("seen_lead") is not None:
        d["seen_lead"] = list(d["seen_lead"])
    return d


def _signal_heads(world):
    """(ids, start x, start y, start heading) of every signalised turn path on the map (cached)."""
    m = world.map
    got = getattr(m, "_bus_heads", None)
    if got is None:
        conns = [ln for ln in m.lanes.values() if ln.signal is not None]
        if conns:
            P = np.array([[float(v) for v in c.poly.at(0.0)] for c in conns])
        else:
            P = np.zeros((0, 3))
        got = m._bus_heads = (conns, P)
    return got


def _front_cam(world):
    from .sensors import default_rig
    c = default_rig()[0]
    return c.x, c.y, math.radians(c.yaw_deg), math.radians(c.hfov_deg) / 2, c.rad_per_px


_FRONT = None


def lamps_in_view(world) -> dict:
    """{turn path id: (colour, distance)} for every signal head the front camera has in view, within
    the distance a lit lamp can be read at all (the weather may shorten that: the brain judges)."""
    global _FRONT
    if _FRONT is None:
        _FRONT = _front_cam(world)
    mx, my, yaw, half, rpp = _FRONT
    ego = world.ego
    conns, P = _signal_heads(world)
    if not conns:
        return {}
    ce, se = math.cos(ego.h), math.sin(ego.h)
    cx, cy = ego.x + mx * ce - my * se, ego.y + mx * se + my * ce
    rng = LAMP_W / (LAMP_PX * rpp)
    near = np.nonzero((P[:, 0] - cx) ** 2 + (P[:, 1] - cy) ** 2 <= (rng + 1.0) ** 2)[0]
    out = {}
    for i in near:
        conn = conns[int(i)]
        sx, sy, sh = float(P[i, 0]), float(P[i, 1]), float(P[i, 2])
        dx, dy = sx - cx, sy - cy
        dist = math.hypot(dx, dy)
        if dist > rng:
            continue
        on_it = ego.lane is conn or getattr(ego.lane, "signal", None) == conn.signal
        if not on_it and math.cos(sh - ego.h) < 0.5:
            continue
        if not on_it and dist > 6.0:
            bearing = (math.atan2(dy, dx) - (ego.h + yaw) + math.pi) % (2 * math.pi) - math.pi
            if abs(bearing) > half:
                continue
        if on_it and ego.lane is not conn:
            continue
        out[conn.id] = (world.lamp(conn), dist)
    return out


def sense(world, ids) -> dict:
    """One sensor frame. Call inside world.perceived_view(ids) (the cameras' view of the others)."""
    ego = world.ego
    vis = None
    if ids is not None:
        vis = getattr(ids, "visible", None)
        if vis is None:
            vis = ids
    keys = {}
    for k, v in world.vehicles.items():
        keys[id(v)] = k
    for k, v in world.peds.items():
        keys[id(v)] = k
    for k, v in world.actors.items():
        keys[id(v)] = k
    objs = []
    for i, o in enumerate(world.objs):
        row = [float(world.A_x[i]), float(world.A_y[i]), float(world.A_h[i]), float(world.A_v[i]),
               float(world.A_l[i]), float(world.A_w[i]), float(world.A_vx[i]), float(world.A_vy[i]),
               float(world.A_lv[i]), float(world.A_z[i]), 1.0 if world.A_ped[i] else 0.0]
        if o is ego:
            objs.append({"c": "ego", "key": keys[id(o)], "a": row, "seen": True})
            continue
        if isinstance(o, Vehicle):
            d = {k: getattr(o, k) for k in VEH_KEYS}
            d["lane"] = o.lane.id
            c = "veh"
        elif isinstance(o, Ped):
            d = {k: getattr(o, k) for k in PED_KEYS}
            c = "ped"
        else:
            d = {k: getattr(o, k) for k in ACT_KEYS}
            if d["lvl_xy"] is not None:
                d["lvl_xy"] = list(d["lvl_xy"])
            c = "act"
        d["flags"] = sorted(o.flags)
        objs.append({"c": c, "key": keys[id(o)], "o": d, "a": row,
                     "seen": vis is None or o.id in vis})
    return {
        "t": world.t,
        "ego": _ego_state(world),
        "objects": objs,
        "lamps": lamps_in_view(world),
        "cues": getattr(world, "cues", None),
        "ego_abs": bool(getattr(world, "ego_abs", False)),
        "slip": world.slip_measurement(),
    }


def act(world, out: dict):
    """Apply the brain's answer to the car (and show what it marked as erratic)."""
    ego = world.ego
    lanes = world.map.lanes
    for name, args in out.get("commands", ()):
        if name == "start_lane_change":
            ego.start_lane_change(args[0], lanes, args[1])
        elif name == "abort_lane_change":
            ego.abort_lane_change(lanes, args[0])
        elif name == "retime_lane_change":
            ego.lc_d0, ego.lc_t, ego.lc_T = args
    ctl = out.get("control")
    if ctl:
        ego.a_cmd = ctl["a_cmd"]
        ego.d_bias = ctl["d_bias"]
        ego.blinker = ctl["blinker"]
        ego.route = list(ctl["route"])
        if ctl.get("hazards"):
            ego.flags.add("hazard")
        else:
            ego.flags.discard("hazard")
    for c, key in out.get("erratic", ()):
        src = world.vehicles if c == "veh" else world.peds if c == "ped" else world.actors
        o = src.get(key)
        if o is not None:
            o.flags.add("erratic")
    for kind, text in out.get("events", ()):
        world.event(kind, text)
