"""What a real camera stack does to a clean list of objects: late, jittery, sometimes blind, sometimes seeing things.

Works on sensor messages (plain data in, plain data out; the format is sim/bus.py's `sense`), so it can sit behind
any source: perfect knowledge, the geometric camera model, or a recorded drive. Every number is a knob:

    latency_ms      (lo, hi)  how old the picture is when the brain gets it; drawn anew for every message
    range_sd        distance error as a share of the distance (cameras judge distance poorly)
    bearing_sd      sideways error, rad
    speed_sd        (m/s, share of speed);   heading_sd rad;   size_sd share
    miss            chance per message of not seeing something close, in good light
    miss_far        extra chance at `far` metres, growing with distance squared
    miss_run        how many messages a miss tends to last (real misses come in runs)
    false_per_s     things reported that are not there; each lives `false_life` s
    lamp_miss, lamp_wrong   per message: a signal not read / read as another colour
    rain, fog, night   0..1: how bad it is (None = taken from the message's own road-surface and visibility cues)
    compensate      carry everything forward by the known age of the picture (what any real tracker does)
"""
from __future__ import annotations

import copy
import math
import random
from collections import deque
from dataclasses import asdict, dataclass

KEY0 = 2_000_000
PEOPLE = ("ped",)


@dataclass
class Degrade:
    latency_ms: tuple = (80.0, 120.0)
    range_sd: float = 0.02
    bearing_sd: float = 0.004
    speed_sd: tuple = (0.3, 0.04)
    heading_sd: float = 0.03
    size_sd: float = 0.05
    miss: float = 0.02
    miss_far: float = 0.25
    far: float = 100.0
    miss_run: float = 3.0
    false_per_s: float = 0.05
    false_life: tuple = (0.1, 0.4)
    lamp_miss: float = 0.05
    lamp_wrong: float = 0.002
    rain: float | None = None
    fog: float | None = None
    night: float = 0.0
    coast_s: float = 0.6
    compensate: bool = True

    PRESETS = ("off", "good", "typical", "bad")

    @classmethod
    def preset(cls, name):
        return {"good": cls(range_sd=0.01, bearing_sd=0.002, miss=0.005, miss_far=0.1, false_per_s=0.01, latency_ms=(60, 80)),
                "typical": cls(),
                "bad": cls(range_sd=0.05, bearing_sd=0.008, speed_sd=(0.7, 0.08), miss=0.08, miss_far=0.5, miss_run=5,
                           false_per_s=0.3, lamp_miss=0.15, lamp_wrong=0.01, latency_ms=(100, 160))}[name]

    def to_json(self):
        return asdict(self)


class Degrader:
    """`frame = d(frame)` once per planning tick. `matcher` (perception.mapmatch.Matcher) puts moved vehicles back
    onto lanes; without one they keep the lane they had."""

    def __init__(self, cfg=None, seed=0, matcher=None):
        self.c = cfg or Degrade()
        self.rng = random.Random(seed * 7907 + 5)
        self.mm = matcher
        self.q = deque()
        self.bias, self.blind, self.last = {}, {}, {}
        self.ghosts = []
        self.n = 0
        self.t = None
        self.stats = {"messages": 0, "missed": 0, "seen": 0, "ghosts": 0, "latency_ms": 0.0}

    # ------------------------------------------------------------------ conditions
    def _air(self, f):
        cue = f.get("cues") or {}
        vis = max(float(cue.get("vis") or 3000.0), 20.0)
        wet = {"wet": 0.6, "snow": 0.8, "damp": 0.2}.get(cue.get("class"), 0.0)
        rain = self.c.rain if self.c.rain is not None else wet
        fog = self.c.fog if self.c.fog is not None else min(1.0, max(0.0, 1.0 - math.log(vis / 40.0) / math.log(1000 / 40.0)))
        return rain, fog, self.c.night

    # ------------------------------------------------------------------ one message
    def __call__(self, f):
        t = f["t"]
        self.q.append({"t": t, "objects": f["objects"], "lamps": f["lamps"], "cues": f.get("cues"),
                       "ego": (f["ego"]["x"], f["ego"]["y"], f["ego"]["h"])})
        lat = self.rng.uniform(*self.c.latency_ms) / 1000.0
        while len(self.q) > 1 and self.q[1]["t"] <= t - lat + 0.026:  # (newest picture that is old enough by now)
            self.q.popleft()
        old = self.q[0]
        age = max(t - old["t"], 0.0)
        # what the message clock cannot resolve (it ticks every 0.1 s) is applied as motion
        rest = lat - age if len(self.q) > 1 or age > 0 else 0.0
        rain, fog, night = self._air(old)
        dt = 0.1 if self.t is None else max(t - self.t, 0.0)
        self.t = t
        out = [r for r in f["objects"] if r["c"] == "ego"]
        ex, ey, eh = old["ego"]
        here = set()
        for r in old["objects"]:
            if r["c"] == "ego":
                continue
            key = (r["c"], r["key"])
            here.add(key)
            x, y = r["a"][0], r["a"][1]
            D = max(math.hypot(x - ex, y - ey), 1.0)
            if r["seen"] and not self._missed(key, r, D, rain, fog, night):
                m = self._measure(key, r, D, ex, ey, rain, fog, night, -rest)
                self.last[key] = (t, m)
                self.stats["seen"] += 1
                carry = age + rest if self.c.compensate else 0.0
            else:
                got = self.last.get(key)
                if got is None or t - got[0] > self.c.coast_s:
                    self.stats["missed"] += r["seen"]
                    continue  # not (or no longer) known to the tracker
                m = dict(got[1], seen=False)
                carry = t - got[0] + (age + rest if self.c.compensate else 0.0)
            out.append(self._carry(m, carry))
        for d in (self.bias, self.blind, self.last):
            for k in [k for k in d if k not in here]:
                del d[k]
        out += self._ghosts(f, t, dt, rain, fog, night)
        self.stats["messages"] += 1
        self.stats["latency_ms"] += lat * 1000
        return dict(f, objects=out, lamps=self._lamps(old["lamps"], rain, fog))

    def _missed(self, key, r, D, rain, fog, night):
        c = self.c
        small = r["c"] == "ped" or r["o"].get("kind") in ("ped", "child", "bike", "debris")
        p = c.miss + c.miss_far * min((D / c.far) ** 2, 4.0) * (2.0 if small else 1.0)
        p *= 1.0 + 1.5 * rain + 2.5 * fog + (2.5 if small else 1.0) * night
        p = min(p, 0.95)
        n = self.blind.get(key, 0)
        # a miss, once begun, lasts miss_run messages on average, while the long-run share stays p
        stop = 1.0 / max(c.miss_run, 1.0)
        start = min(stop * p / max(1.0 - p, 0.05), 1.0)
        hidden = self.rng.random() > stop if n else self.rng.random() < start
        self.blind[key] = 1 if hidden else 0
        return hidden

    def _measure(self, key, r, D, ex, ey, rain, fog, night, shift):
        """The object as measured: errors that drift slowly (a real tracker's bias), not white noise."""
        c, g = self.c, self.rng.gauss
        b = self.bias.get(key)
        b = [g(0, 1) for _ in range(6)] if b is None else [0.85 * q + 0.527 * g(0, 1) for q in b]
        self.bias[key] = b
        k = 1.0 + rain + 2.0 * fog + night
        o, a = dict(r["o"]), list(r["a"])
        az = math.atan2(a[1] - ey, a[0] - ex)
        er, et = b[0] * c.range_sd * D * k, b[1] * c.bearing_sd * D * k
        vx, vy = a[6], a[7]
        a[0] += er * math.cos(az) - et * math.sin(az) + vx * shift
        a[1] += er * math.sin(az) + et * math.cos(az) + vy * shift
        dh = b[2] * c.heading_sd * k
        a[2] += dh
        v = a[3]
        if v > 0.3:
            v2 = max(v + b[3] * (c.speed_sd[0] + c.speed_sd[1] * v) * k, 0.0)
            f = v2 / v
            cs, sn = math.cos(dh), math.sin(dh)
            a[3], a[6], a[7] = v2, (vx * cs - vy * sn) * f, (vx * sn + vy * cs) * f
        a[4] *= max(1.0 + b[4] * c.size_sd, 0.5)
        a[5] *= max(1.0 + b[5] * c.size_sd, 0.5)
        for q, i in (("x", 0), ("y", 1), ("h", 2), ("v", 3), ("length", 4), ("width", 5), ("vx", 6), ("vy", 7)):
            if q in o:
                o[q] = a[i]
        return {"c": r["c"], "key": r["key"], "o": o, "a": a, "seen": True}

    def _carry(self, r, dt):
        o, a = dict(r["o"]), list(r["a"])
        if dt:
            a[0] += a[6] * dt
            a[1] += a[7] * dt
        o["x"], o["y"] = a[0], a[1]
        if r["c"] == "veh" and self.mm is not None:
            z = a[9] if a[9] == a[9] else None
            m = self.mm.vehicle(a[0], a[1], a[2], o["lane"], z, slack=1.6, turn=1.4)
            if m is not None:
                ln, s, d, hl = m
                if ln.id != o["lane"]:
                    o["stop_lane"] = ""
                o["lane"], o["s"], o["d"] = ln.id, s, d
                o["d_dot"] = -a[3] * math.sin((a[2] - hl + math.pi) % (2 * math.pi) - math.pi)
                lv = ln.level if ln.level is not None and ln.lvl_s0 <= s <= ln.lvl_s1 else None
                a[8] = float("nan") if lv is None else float(lv)
        return dict(r, o=o, a=a)

    # ------------------------------------------------------------------ things that are not there
    def _ghosts(self, f, t, dt, rain, fog, night):
        e = f["ego"]
        if self.rng.random() < self.c.false_per_s * (1 + 2 * rain + fog + night) * dt:
            r, b = self.rng.uniform(6.0, 60.0), self.rng.uniform(-1.0, 1.0)
            x, y = e["x"] + r * math.cos(e["h"] + b), e["y"] + r * math.sin(e["h"] + b)
            self.n += 1
            self.stats["ghosts"] += 1
            self.ghosts.append((t + self.rng.uniform(*self.c.false_life), self.n, x, y, self.rng.choice(("person", "object"))))
        self.ghosts = [g for g in self.ghosts if g[0] > t]
        nan = float("nan")
        out = []
        for _, n, x, y, kind in self.ghosts:
            x, y = x + self.rng.gauss(0, 0.15), y + self.rng.gauss(0, 0.15)
            key = KEY0 + n
            if kind == "person":
                o = {"id": key, "length": 0.45, "width": 0.6, "z": 0.0, "x": x, "y": y, "v": 0.0, "h": 0.0, "vx": 0.0, "vy": 0.0,
                     "crashed_at": -1.0, "crosswalk": None, "waiting": "", "flags": []}
                out.append({"c": "ped", "key": key, "o": o, "a": [x, y, 0.0, 0.0, 0.45, 0.6, 0.0, 0.0, nan, nan, 1.0], "seen": True})
            else:
                o = {"id": key, "kind": "debris", "length": 0.9, "width": 0.8, "x": x, "y": y, "h": 0.0, "v": 0.0, "a": 0.0,
                     "vx": 0.0, "vy": 0.0, "yaw_rate": 0.0, "crashed_at": -1.0, "lvl": None, "zc": None, "lvl_xy": None,
                     "s": 0.0, "d": 0.0, "flags": []}
                out.append({"c": "act", "key": key, "o": o, "a": [x, y, 0.0, 0.0, 0.9, 0.8, 0.0, 0.0, nan, nan, 0.0], "seen": True})
        return out

    def _lamps(self, lamps, rain, fog):
        out = {}
        for k, v in lamps.items():
            if self.rng.random() < self.c.lamp_miss * (1 + rain + 2 * fog):
                continue
            if self.rng.random() < self.c.lamp_wrong:
                v = (self.rng.choice([q for q in ("R", "Y", "G") if q != v[0]]), v[1])
            out[k] = v
        return out


def fresh(frame):
    """A deep copy, for callers that keep messages."""
    return copy.deepcopy(frame)
