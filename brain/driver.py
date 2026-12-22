"""The driving brain as one box with a plug: `Brain(hello)` once when the drive starts, then
`brain.tick(msg)` every planning tick. Both take plain data and give plain data back — the same messages
whether the box runs in this process or as its own program (brain/service.py, JSON over a pipe).

In:  hello = {"map": map data, "multilevel": bool, "elevated": bool}
     msg   = {"frame": sensor frame (sim/bus.py: sense), "dest": destination id or None,
              "profile": str, "speed_offset": float, "manual_throttle": float or None,
              "lc_request": [dir, until] (only when the driver just asked for a lane change)}
Out: {"plan": what it is thinking (for the screen / the law monitor), "commands": lane-change
      requests in order, "control": {a_cmd, d_bias, blinker, route}, "events": [(kind, text)],
      "erratic": [(class, key)] of road users it flagged, "lc_request": the request it still holds,
      "cond": its weather / grip belief summary,
      "fallback": only while there is no plan to follow: why (safety/checks.py MinimalRisk is driving)}
"""
from __future__ import annotations

import os
import sys
import traceback

from safety import checks

from .hdmap import HDMap
from .world import WorldModel

_MAPS: dict = {}  # map cache tag / name -> HDMap (a battery runs hundreds of drives on one map)


def _hdmap(data: dict) -> HDMap:
    key = (data.get("cache_tag") or data["name"], len(data["lanes"]))
    m = _MAPS.get(key)
    if m is None:
        if len(_MAPS) > 4:
            _MAPS.clear()
        m = _MAPS[key] = HDMap(data)
    return m


class Brain:
    def __init__(self, hello: dict):
        if "map" not in hello:  # (a separate process gets the map as a file)
            import json
            with open(hello["map_file"]) as fh:
                hello = dict(hello, map=json.load(fh))
        from nav.router import Route
        from planner import knobs
        from planner.ego import EgoPlanner
        knobs.load()  # what it has learned from its own mistakes so far
        self._Route = Route
        self.map = _hdmap(hello["map"])
        self.world = WorldModel(self.map, hello.get("multilevel", False), hello.get("elevated", False))
        self.planner = EgoPlanner(self.world)
        self._routes: dict = {}
        self.fallback, self._last_control = checks.MinimalRisk(), None
        self._strict = os.environ.get("FSD_STRICT") == "1"  # (tests: an error of ours must be seen, not driven through)
        try:  # data-trained motion predictor (optional)
            from learn.predictor import HistoryBuffer, LearnedPredictor
            on = os.environ.get("FSD_LEARNED_PREDICTOR", "1") != "0"  # (off: eval/ablation.py)
            self.world.learned = LearnedPredictor.load() if on else None
            self.world.hist = HistoryBuffer() if self.world.learned is not None else None
        except Exception:
            self.world.learned, self.world.hist = None, None

    def route_for(self, dest):
        """Our own route on our own map to where the driver wants to go ({id, name, lane, s, x, y})."""
        if dest is None:
            return None
        key = (dest["id"], dest["lane"], dest["s"])
        r = self._routes.get(key)
        if r is None:
            from .hdmap import Destination
            d = Destination(dest["id"], dest["name"], dest["lane"], dest["s"], dest.get("x", 0.0), dest.get("y", 0.0))
            r = self._routes[key] = self._Route(self.map, d)
        return r

    def close(self):
        pass

    def tick(self, msg: dict) -> dict:
        """One planning tick. If there is no usable plan — an error, an answer no car can follow, pictures that
        stopped moving on — the car still gets an answer: the minimal-risk stop of safety/checks.py."""
        frame, out = msg["frame"], None
        fault = self.fallback.frame_fault(frame["t"])
        try:
            out = self._think(msg)
            fault = fault or checks.plan_fault(out)
        except Exception as e:
            if self._strict:
                raise
            if self.fallback.since is None:
                traceback.print_exc(file=sys.stderr)
            fault = fault or f"{type(e).__name__} in the planner"
        t, v = frame["t"], frame["ego"]["v"]
        was = self.fallback.since is not None
        if not self.fallback.active(t, v, fault):
            self._last_control = out["control"]
            return out
        why = f"No safe plan ({self.fallback.reason}) — stopping in our lane, hazard lights on"
        last = self._last_control or {"d_bias": 0.0, "route": list(frame["ego"].get("route", ()))}
        return {
            "plan": {"path": [], "candidates": [], "reason": why, "predictions": [], "focus": [],
                     "emergency": True, "chosen": "Minimal-risk stop", "min_ttc": None, "lead": None,
                     "lead_gap": None, "watch": []},
            "commands": [],
            "control": {"a_cmd": self.fallback.accel(v, checks.seen_ahead(frame)),
                        "d_bias": last["d_bias"], "blinker": None, "hazards": True, "route": list(last["route"])},
            "events": [] if was else [("warn", why)],
            "erratic": [],
            "lc_request": None,
            "cond": (out or {}).get("cond"),
            "fallback": self.fallback.reason,
        }

    def _think(self, msg: dict) -> dict:
        w = self.world
        ego = w.update(msg["frame"])
        if msg.get("lc_request") is not None:
            d, until = msg["lc_request"]
            self.planner.lc_request = (d, until)
        self._push_history()
        plan = self.planner.plan(self.route_for(msg.get("dest")), msg.get("profile", "normal"),
                                 msg.get("speed_offset", 0.0), msg.get("manual_throttle"))
        erratic = []
        for r, o in zip(msg["frame"]["objects"], w.objs):
            if r["c"] != "ego" and o._seen and "erratic" in o.flags:
                erratic.append((r["c"], r["key"]))
        return {
            "plan": plan,
            "commands": list(ego.commands),
            "control": {"a_cmd": ego.a_cmd, "d_bias": ego.d_bias, "blinker": ego.blinker, "route": list(ego.route)},
            "events": list(w.events),
            "erratic": erratic,
            "lc_request": list(self.planner.lc_request) if self.planner.lc_request else None,
            "cond": self.planner.cond.summary(),
        }

    def _push_history(self):
        """Track history for the learned predictor: a point only on frames an agent is actually seen."""
        w = self.world
        hist = w.hist
        if hist is None:
            return
        ego = w.ego
        objs = [o for o in w.objs if o is ego or o._seen]
        hist.push(w.t, [o.id for o in objs], [(o.x, o.y) for o in objs])
        hist.forget([o.id for o in w.objs])
