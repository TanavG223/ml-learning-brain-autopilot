"""The camera path: four pictures -> detector -> tracker -> the same sensor message the driving brain always gets.

    p = PixelPerception(hello)                 # hello: the map message the brain gets, plus "signal_heads"
    frame = p.step(base, images, t_taken)      # base: the car's own sensors (its pose, speed, IMU); see sim/bus.py

`base` is a sensor frame with nobody in it. The pictures are the only thing here that says anything about other road
users or what the traffic lights show. Pictures are older than the moment they are used (exposure, transfer,
inference): `t_taken` says when they were taken, and everything found in them is carried forward to `base["t"]`.
"""
from __future__ import annotations

import math
import time
from collections import deque

from brain.hdmap import HDMap

from .detector import Detector
from .mapmatch import Matcher, wrap
from .tracker import COAST, Tracker
from .views import build

KEY0 = 1_000_000  # our own numbers for what we track: they mean nothing outside this box
HOLD = 1.3        # s a lamp's colour is held when it is briefly hidden or between two flashes
OBS_RADIUS = 160.0
_MAPS = {}


class PixelPerception:
    def __init__(self, hello, car="generic_sedan", detector=None):
        data = hello["map"]
        key = (data.get("cache_tag") or data["name"], len(data["lanes"]))
        if key not in _MAPS:
            if len(_MAPS) > 4:
                _MAPS.clear()
            m = HDMap(data)
            _MAPS[key] = (m, Matcher(m))
        self.map, self.mm = _MAPS[key]
        self.multilevel, self.elevated = bool(hello.get("multilevel")), bool(hello.get("elevated"))
        self.heads = hello.get("signal_heads") or []
        self.views = build(car)
        self.det = detector or Detector(self.views)
        self.trk = Tracker(self.mm)
        self.lamps = {}      # head index -> [colour, last seen, votes]
        self.poses = deque(maxlen=40)
        self.ms = {}
        self.dets = []
        self.lane = None

    # ------------------------------------------------------------------ one planning tick
    def step(self, base, images=None, t_taken=None):
        """`images` None: no new pictures this time (all cameras late or gone): carry on what is known."""
        e, t = base["ego"], base["t"]
        self.poses.append((t, (e["x"], e["y"], e["h"], e["v"], e["length"], e["width"])))
        if images:
            t_taken = t if t_taken is None else t_taken
            pose = min(self.poses, key=lambda q: abs(q[0] - t_taken))[1]
            t0 = time.perf_counter()
            self.dets = self.det.run(images)
            t1 = time.perf_counter()
            self.trk.update(self.dets, pose, t_taken)
            self._read_lamps(self.dets, pose, t_taken)
            t2 = time.perf_counter()
            self.ms = {"detect": (t1 - t0) * 1000, "track": (t2 - t1) * 1000}
            self.lane = self.det.lane
        return self._frame(base)

    # ------------------------------------------------------------------ traffic lights
    def _read_lamps(self, dets, ego, t):
        sig = [d for d in dets if d["cls"].startswith("sig")]
        want = []
        for i, hd in enumerate(self.heads):
            rx, ry = hd["x"] - ego[0], hd["y"] - ego[1]
            D = math.hypot(rx, ry)
            if D > 125.0 or D < 3.0 or math.cos(hd["h"] - math.atan2(ry, rx)) < 0.3 or math.cos(hd["h"] - ego[2]) < 0.3:
                continue
            want.append((i, D, wrap(math.atan2(ry, rx) - ego[2]), hd["z"]))
        pairs = []
        for i, D, b, z in want:
            for j, d in enumerate(sig):
                if not d["view"].startswith("front"):
                    continue
                e = d["range"] / D
                if not 0.6 < e < 1.6:
                    continue
                side = abs(wrap(math.atan2(d["y"], d["x"]) - b)) * D
                if side < 1.1 + 0.004 * D and abs(d["z"] - z) < 1.6 + 0.02 * D:
                    pairs.append((side + 2.0 * abs(math.log(e)), i, j))
        pairs.sort()
        ui, uj = set(), {}
        for _, i, j in pairs:
            v = sig[j]["view"]
            if (i, v) in ui or j in uj:
                continue
            ui.add((i, v))
            uj[j] = i
        votes = {}
        for j, i in uj.items():
            c = sig[j]["cls"][4:]
            votes.setdefault(i, {}).setdefault(c, 0.0)
            votes[i][c] += sig[j]["score"]
        for i, vs in votes.items():
            c = max(vs, key=vs.get)
            st = self.lamps.get(i)
            if st is None:
                self.lamps[i] = [c, t, 0, None]
            elif st[0] == c:
                st[1], st[2], st[3] = t, 0, None
            else:  # one picture is not enough to change a colour we were reading steadily
                if st[3] == c or t - st[1] > 0.45:
                    self.lamps[i] = [c, t, 0, None]
                else:
                    st[1], st[3] = t, c

    def _lamp_message(self, e, t):
        out = {}
        lanes = self.map.lanes
        own = lanes.get(e["lane"])
        for i, st in self.lamps.items():
            if t - st[1] > HOLD:
                continue
            for cid in self.heads[i]["conns"]:
                c = lanes[cid]
                x, y, h = (float(q) for q in c.poly.at(0.0))
                if own is not None and own.signal is not None and own.signal == c.signal and own.id != cid:
                    continue
                if math.cos(h - e["h"]) < 0.5 and own is not c:
                    continue
                out[cid] = (st[0], math.hypot(x - e["x"], y - e["y"]))
        return out

    # ------------------------------------------------------------------ the message
    def _frame(self, base):
        e, t = base["ego"], base["t"]
        ego = (e["x"], e["y"], e["h"], e["v"], e["length"], e["width"])
        z0 = 0.0
        if self.elevated or self.multilevel:
            z0 = self.map.lanes[e["lane"]].z_at(e["s"])
        objs = [r for r in base["objects"] if r["c"] == "ego"]
        for k in self.trk.reported(ego):
            r = self._entry(k, t, z0)
            if r is not None and (r["o"]["x"] - ego[0]) ** 2 + (r["o"]["y"] - ego[1]) ** 2 < OBS_RADIUS ** 2:
                objs.append(r)
        return dict(base, objects=objs, lamps=self._lamp_message(e, t))

    def _entry(self, k, t, z0):
        dt = min(max(t - k.t, 0.0), COAST + 0.3)
        lead = max(t - self.trk.t, 0.0)          # the filter already carried it to its own time
        x, y = float(k.x[0] + k.x[2] * lead), float(k.x[1] + k.x[3] * lead)
        vx, vy = float(k.x[2]), float(k.x[3])
        cls, key = k.cls, KEY0 + k.id
        z = None if not self.elevated else z0
        seen = bool(k.seen)
        if cls in ("vehicle", "cyclist"):
            h = k.h
            v = max(vx * math.cos(h) + vy * math.sin(h), 0.0)
            if v < 0.45 or (v < 0.9 and k.hits > 8 and k.brake > 0.5):
                v = vx = vy = 0.0
            brake = k.brake > 0.5
            a = min(k.a, -1.6) if brake else max(k.a, -0.9)
            a = 0.0 if v == 0.0 else a
            kind = ("truck" if k.l > 7.2 else "car") if cls == "vehicle" else ("moto" if v > 8.5 else "bike")
            l, w = min(max(k.l, 1.6), 20.0), min(max(k.w, 0.6), 2.7)
            m = self.mm.vehicle(x, y, h, k.lane if k.lane in self.map.lanes else None, z)
            if m is not None:
                ln, s, d, hl = m
                k.lane = ln.id
                self._standing(k, ln, s, l, v, t)
                o = {"id": key, "kind": kind, "length": l, "width": w, "x": x, "y": y, "h": h, "v": v, "a": a,
                     "d_dot": -v * math.sin(wrap(h - hl)), "s": s, "d": d, "blinker": k.blink, "crashed_at": -1.0,
                     "stopped_since": k.still, "stop_lane": k.stop_lane, "stop_t": k.stop_t, "lane": ln.id,
                     "flags": ["brake"] if brake else []}
                lv = ln.level if ln.level is not None and ln.lvl_s0 <= s <= ln.lvl_s1 else None
                return self._row("veh", key, o, h, v, l, w, vx, vy, lv, z, 0.0, seen)
            k.lane = None
            fl = ["wrongway"] if v > 1.0 and self.mm.against(x, y, h) else []
            return self._row("act", key, self._act(key, kind, l, w, x, y, h, v, a, vx, vy, fl), h, v, l, w, vx, vy, None, z, 0.0, seen)
        v = math.hypot(vx, vy)
        if v < 0.35:
            v = vx = vy = 0.0
        if cls == "person":
            on, wait = self.mm.person(x, y, v)
            o = {"id": key, "length": 0.45, "width": 0.6, "z": z0, "x": x, "y": y, "v": v, "h": k.h, "vx": vx, "vy": vy,
                 "crashed_at": -1.0, "crosswalk": on, "waiting": wait, "flags": []}
            return self._row("ped", key, o, k.h, v, 0.45, 0.6, vx, vy, None, z, 1.0, seen)
        l, w = min(max(k.l, 0.4), 3.0), min(max(k.w, 0.4), 2.5)
        return self._row("act", key, self._act(key, "debris", l, w, x, y, k.h, v, 0.0, vx, vy, []), k.h, v, l, w, vx, vy, None, z,
                         0.0, seen)

    @staticmethod
    def _act(key, kind, l, w, x, y, h, v, a, vx, vy, flags):
        return {"id": key, "kind": kind, "length": l, "width": w, "x": x, "y": y, "h": h, "v": v, "a": a, "vx": vx, "vy": vy,
                "yaw_rate": 0.0, "crashed_at": -1.0, "lvl": None, "zc": None, "lvl_xy": None, "s": 0.0, "d": 0.0, "flags": flags}

    @staticmethod
    def _row(c, key, o, h, v, l, w, vx, vy, lv, z, ped, seen):
        nan = float("nan")
        return {"c": c, "key": key, "o": o, "seen": seen,
                "a": [o["x"], o["y"], h, v, l, w, vx, vy, nan if lv is None else float(lv), nan if z is None else z, ped]}

    @staticmethod
    def _standing(k, ln, s, l, v, t):
        """Since when it has been standing, and at which stop line: only from having watched it."""
        if k.stop_lane and k.stop_lane != ln.id:
            k.stop_lane = ""
        if v < 0.1:
            if k.still < 0:
                k.still = t
            if k.stop_lane != ln.id and ln.length - s - l / 2 < 4.5:
                k.stop_lane, k.stop_t = ln.id, t
        else:
            k.still = -1.0
