"""The simulated world: traffic (IDM/MOBIL), cyclists, pedestrians, signals, stress events, collisions."""
from __future__ import annotations

import math
from contextlib import contextmanager
import random

import numpy as np

from .agents import DIMS, Actor, Ped, Vehicle
from .geometry import obb_overlap
from .maps.city import build_city
from .maps.highway import build_highway
from .maps.metro import build_metro
from .roadmap import RoadMap
from .weather import G, Weather, badness, grip_limits, human_adapt, lateral_limit, map_bbox

DT = 0.05

STRESS = {
    "city": {
        "off": dict(cars=45, bikes=6, peds=30, jaywalk=0.0, late=0.0, reckless=0.0, runner_late=0.0,
                    runner_reckless=0.0, cutin=0.0, hardbrake=None, stall=None),
        "normal": dict(cars=70, bikes=14, peds=70, jaywalk=0.08, late=0.10, reckless=0.0, runner_late=0.03,
                       runner_reckless=0.0, cutin=0.10, hardbrake=25.0, stall=90.0),
        "extreme": dict(cars=100, bikes=28, peds=140, jaywalk=0.20, late=0.20, reckless=0.03, runner_late=0.06,
                        runner_reckless=0.01, cutin=0.25, hardbrake=10.0, stall=45.0),
    },
    "highway": {
        "off": dict(cars=60, bikes=0, peds=0, cutin=0.0, hardbrake=None, stall=None,
                    runner_late=0.0, runner_reckless=0.0),
        "normal": dict(cars=110, bikes=0, peds=0, cutin=0.12, hardbrake=30.0, stall=120.0,
                       runner_late=0.0, runner_reckless=0.0),
        "extreme": dict(cars=160, bikes=0, peds=0, cutin=0.30, hardbrake=12.0, stall=50.0,
                        runner_late=0.0, runner_reckless=0.0),
    },
}
# metro = city grid + highway: city mix of VRUs plus highway volumes
STRESS["metro"] = {
    lvl: {**STRESS["city"][lvl], "cars": STRESS["city"][lvl]["cars"] + STRESS["highway"][lvl]["cars"] // 2,
          "cutin": max(STRESS["city"][lvl]["cutin"], STRESS["highway"][lvl]["cutin"])}
    for lvl in ("off", "normal", "extreme")
}

# "rush_hour": real-life busy, not a torture test. Drivers use car-following parameters measured from
# real traffic (NGSIM / learn/calibration.json); on big real-city maps traffic lives in a bubble around
# the ego at rush-hour densities (veh/km/lane), so the whole map doesn't have to be simulated
STRESS["city"]["rush_hour"] = {**STRESS["city"]["extreme"], "cars": 240, "bikes": 18, "peds": 150, "jaywalk": 0.12,
                               "late": 0.2, "reckless": 0.02, "runner_late": 0.05, "runner_reckless": 0.01,
                               "cutin": 0.3, "hardbrake": 14.0, "stall": 70.0, "calibrated": True,
                               "bubble": {"r_min": 175.0, "r_max": 360.0, "r_drop": 520.0,
                                          "fw": 30.0, "art": 18.0, "res": 5.0, "ped_r": 280.0}}
# the same real city at its worst: heavier rush hour, many more bad drivers (red-light runners, cut-ins,
# brake-checkers, stalls), reckless pedestrians
STRESS["city"]["rush_hour_hard"] = {**STRESS["city"]["rush_hour"], "cars": 300, "peds": 200, "bikes": 25,
                                    "jaywalk": 0.35, "late": 0.4, "reckless": 0.08, "runner_late": 0.15,
                                    "runner_reckless": 0.05, "cutin": 0.55, "hardbrake": 6.0, "stall": 30.0,
                                    "bubble": {**STRESS["city"]["rush_hour"]["bubble"], "fw": 40.0, "art": 24.0,
                                               "res": 7.0}}
STRESS["highway"]["rush_hour"] = {**STRESS["highway"]["extreme"], "cars": 300, "cutin": 0.3, "hardbrake": 18.0,
                                  "stall": 90.0, "calibrated": True}
STRESS["metro"]["rush_hour"] = {**STRESS["city"]["rush_hour"], "cars": 300, "bubble": None}

for _m in STRESS:  # scripted scenarios run on an empty map
    STRESS[_m]["scenario"] = {**STRESS[_m]["off"], "cars": 0, "bikes": 0, "peds": 0}


def is_hw(lane) -> bool:
    """Highway-type lane (mainline, ramps, metro connectors; interstates and their ramps on real maps)."""
    return lane.freeway or lane.id.startswith(("hw", "ramp", "conn_"))


def turn_path(lane) -> bool:
    """A path through a junction (car turn paths and the bike-lane ones beside them)."""
    return lane.kind == "connector" or lane.node is not None




class _Track:
    """What the ego's cameras have made of one road user so far: when and where it was last seen, how
    it was moving, and (vehicles) since when it has been seen standing / at which stop line."""
    __slots__ = ("t", "x", "y", "h", "v", "vx", "vy", "a", "lane", "s", "d", "d_dot", "still", "stop_lane",
                 "stop_t", "flags", "blinker", "crashed")


def idm_accel(v, v0, gap, dv, amax, bcomf, s0, T):
    free = 1.0 - (v / max(v0, 0.1)) ** 4
    if gap is None:
        return amax * free
    sstar = s0 + max(0.0, v * T + v * dv / (2.0 * math.sqrt(amax * bcomf)))
    return amax * (free - (sstar / max(gap, 0.1)) ** 2)


def _dheading(ph):
    """Heading change from point to point along a path (unwrapped only where it passes through ±π — the
    same numbers as np.diff(np.unwrap(ph)), without paying for the unwrap on every path)."""
    dh = np.diff(ph)
    if len(dh) and float(np.abs(dh).max()) > math.pi:
        dh = np.diff(np.unwrap(ph))
    return dh


def path_curvature(ph, ps):
    dh = _dheading(ph)
    ds = np.maximum(np.diff(ps), 0.5)
    k = np.abs(dh / ds)
    return np.append(k, k[-1] if len(k) else 0.0)


class Peeked(RuntimeError):
    """The brain asked the simulation for something its cameras cannot tell it."""


class _Sealed(dict):
    """What `map.signals` is while the brain is planning: any question to a controller is a bug."""

    def _no(self, *a, **k):
        raise Peeked("the brain may only know a traffic light through sim.observe.observed_signal")

    __getitem__ = get = __iter__ = __len__ = __contains__ = items = values = keys = _no


_SEALED = _Sealed()


class World:
    _sealed = None  # the real signal plans, kept out of reach while the brain is planning

    def __init__(self, map_name: str = "city", stress: str = "normal", seed: int | None = None,
                 weather: str = "clear"):
        if seed is None:
            seed = random.randrange(1_000_000)
        self.seed = seed
        self.rng = random.Random(seed)
        self.map_name = map_name
        self.stress = stress
        builders = {"city": build_city, "highway": build_highway, "metro": build_metro}
        self.replay = None  # sim.real_traffic.RealTraffic on "real:" maps (recorded NGSIM traffic)
        real = map_name.startswith("real:")
        if map_name.startswith("osm:"):  # real-world OSM location, e.g. "osm:chicago_loop"
            from .maps.osm import load_osm
            self.map: RoadMap = load_osm(map_name[4:], seed=seed)
        elif real:  # real road + real recorded traffic, e.g. "real:us101"
            from .real_traffic import build_real
            self.map = build_real(map_name[5:], seed=seed)
        else:
            self.map: RoadMap = builders[map_name](seed=seed)
        if real:
            stress = "scenario"  # every other car comes from the recording
        self.cfg = STRESS["city" if map_name.startswith("osm:") else ("highway" if real else map_name)][stress]
        env = self.map.render.get("env") if map_name.startswith("osm:") else None
        if env:  # a generated place: a country town's rush hour is not a big city's
            kt, kp = env.get("traffic", 1.0), env.get("people", 1.0)
            c = self.cfg = dict(self.cfg)
            c.update(cars=max(int(c["cars"] * kt), 12) if c["cars"] else 0, bikes=int(c["bikes"] * kp), peds=int(c["peds"] * kp))
            if c.get("bubble"):
                c["bubble"] = {**c["bubble"], **{k: c["bubble"][k] * kt for k in ("fw", "art", "res")}}
        self._calib = None
        if self.cfg.get("calibrated"):
            try:
                from .calibration import Calibration
                self._calib = Calibration.load()
                self._calib_rng = np.random.default_rng(seed + 17)
            except Exception:
                self._calib = None
        self._bubble = self.cfg.get("bubble")
        if self._bubble is None and "bubble" not in self.cfg and self.cfg.get("cars", 0) > 0:
            km = sum(ln.length for ln in self.map.lanes.values() if ln.kind == "drive" and not ln.is_bike) / 1000.0
            if km > 150.0:
                # a map far too big to fill (a real city): this level's traffic lives in a bubble round the
                # ego too, at densities in proportion to the level's car count (rush hour = 240)
                f = self.cfg["cars"] / 240.0
                self._bubble = {"r_min": 175.0, "r_max": 360.0, "r_drop": 520.0,
                                "fw": 30.0 * f, "art": 18.0 * f, "res": 5.0 * f, "ped_r": 280.0}
        self._multilevel = any(ln.level not in (0,) for ln in self.map.lanes.values())
        self.elevated = any(ln.zk is not None for ln in self.map.lanes.values())  # bridges drawn in 3D
        self.t = 0.0
        self.tick = 0
        self.vehicles: dict[int, Vehicle] = {}
        self.peds: dict[int, Ped] = {}
        self.actors: dict[int, Actor] = {}  # scenario-scripted free-path agents
        self._merge_order: dict[tuple, tuple] = {}  # (id, id) of two merging vehicles -> (who goes first, last seen)
        self._merge_close_c: dict[tuple, float] = {}  # (lane, lane) -> how far before the join they close up
        self._actor_view: dict[int, dict] = {}  # scripted driver -> {vehicle ahead in its path: seen since}
        self._actor_vfree: dict[int, float] = {}  # ... and the speed it was doing before it stopped for it
        self.scenario_hook = None  # callable(world) run each tick before NPC logic
        self._next_id = 1
        self.events: list[dict] = []
        self.npc_collisions = 0
        self.npc_collision_log: list[dict] = []  # who hit whom, where (for the watcher)
        self.ego_collisions: list[dict] = []
        self._occ: dict[str, list] = {}
        self._hw_seg_cache: dict[str, tuple] = {}
        self._next_hardbrake = self._schedule(self.cfg.get("hardbrake"))
        self._next_stall = self._schedule(self.cfg.get("stall"))
        self._colliding_pairs: set = set()
        self._peds_on_cw: dict = {}
        self._twin_cache: dict = {}
        self._back_asks: dict = {}  # vehicle id -> (who asked it to back up, when)  # turn path -> the turn paths running side by side with it (_twin_turns)
        self.gridlock: list[dict] = []  # deadlocked queues found by _check_gridlock (for the watcher)
        self.gridlock_count = 0
        self._gridlocked: dict[int, float] = {}
        self._free_wait: dict[int, float] = {}  # s each standing vehicle has stood with no signal against it
        self._free_wait_t = 0.0
        self.stuck_now = 0
        # weather is ground truth for physics / optics only (the ego brain must infer it)
        self.weather = Weather(weather or "clear", seed, map_bbox(self.map))
        self._wx_rng = random.Random(seed * 31 + 7)  # separate stream: clear runs stay bit-identical
        self._wx_was = False  # weather was active a moment ago (drivers still have to come back from it)
        self._obs_noise: dict[int, list] = {}
        self._trk: dict[int, _Track] = {}  # the ego's tracks of other road users (see perceived_view)
        self._sib_cache: dict[str, tuple] = {}
        self._succ_cache: dict[str, object] = {}
        # crosswalks: only the few with someone on them are ever tested (a real city has thousands)
        self._cw_by_id = {c.id: c for c in self.map.crosswalks}
        self._cw_geo: dict = {}
        self._cw_lane = {}
        self.ego = self._spawn_ego()
        if self._bubble:
            self._bubble_init()
        self._populate()
        if real:
            from .real_traffic import RealTraffic
            RealTraffic(self, map_name[5:], random.Random(seed * 7 + 3))
        self._rebuild_arrays()

    # ------------------------------------------------------------------ setup
    def _schedule(self, every):
        if not every:
            return float("inf")
        return self.t + self.rng.uniform(0.5, 1.5) * every

    def _id(self):
        i = self._next_id
        self._next_id += 1
        return i

    def event(self, kind, text):
        self.events.append({"t": round(self.t, 2), "kind": kind, "text": text})

    def _spawn_ego(self) -> Vehicle:
        lanes = self.map.lanes
        if getattr(self.map, "ego_spawn_lanes", None):  # maps that name their own ego starts (OSM)
            lane = lanes[self.rng.choice(self.map.ego_spawn_lanes)]
            s = lane.length * 0.3
            v = 0.0
        elif self.map_name in ("city", "metro"):
            def interior_lane(lid):
                try:
                    a, b = lid.split(":")[0].split(">")
                    return all(1 <= int(v) <= 4 for v in a[1:].split("_") + b[1:].split("_"))
                except ValueError:
                    return False
            cands = [ln for ln in lanes.values() if ln.kind == "drive" and ln.id.endswith(":1")
                     and interior_lane(ln.id)]
            lane = self.rng.choice(sorted(cands, key=lambda l: l.id))
            s = lane.length * 0.3
            v = 0.0
        else:
            lane = lanes["hw:0:1"]
            s = 60.0
            v = 25.0
        L, W = DIMS["car"]
        ego = Vehicle(0, "car", lane, s, v, length=4.7, width=1.9, is_ego=True)
        ego.v0 = lane.speed_limit
        ego.update_pose()
        self.vehicles[0] = ego
        return ego

    def _make_vehicle(self, lane, s, v, kind=None) -> Vehicle:
        rng = self.rng
        if kind is None:
            if lane.is_bike:
                kind = "bike"
            else:
                r = rng.random()
                kind = "truck" if r < 0.08 else ("bus" if (r < 0.12 and not is_hw(lane)) else "car")
                if kind != "car" and not self._long_way_on(*DIMS[kind], lane):
                    kind = "car"  # no bus / truck starts out in a lane it could only leave over a kerb
        L, W = DIMS[kind]
        veh = Vehicle(self._id(), kind, lane, s, v, length=L, width=W)
        if kind == "bike":
            veh.v0 = rng.uniform(4.0, 6.5)
            veh.amax, veh.bcomf, veh.s0, veh.T = 1.0, 2.0, 1.5, 1.0
            if not lane.is_bike:  # sharing a traffic lane: keep to its right edge, like a real cyclist
                veh.d_bias = veh.d = max(0.0, lane.width / 2 - 0.6)
        else:
            hi = 1.12 if is_hw(lane) else 1.08
            veh.v0 = lane.speed_limit * rng.uniform(0.9, hi) if lane.kind != "ramp" else 29.0 * rng.uniform(0.9, 1.05)
            if kind in ("truck", "bus"):
                veh.v0 *= 0.92
                veh.amax, veh.bcomf = 0.9, 1.8
            else:
                veh.amax = rng.uniform(1.2, 2.0)
                veh.bcomf = rng.uniform(1.8, 2.6)
            veh.T = rng.uniform(1.1, 1.7)
            if self._calib is not None and kind == "car":
                # a real driver's car-following style (one joint sample of an NGSIM fit)
                fac = "freeway" if (is_hw(lane) or lane.speed_limit >= 49 * 0.44704) else "arterial"
                p = self._calib.sample_idm(self._calib_rng, fac)
                veh.T = min(max(p["T"], 0.7), 2.2)
                veh.s0 = min(max(p["s0"], 1.5), 5.0)
                veh.amax = min(max(p["amax"], 0.8), 2.5)
                veh.bcomf = min(max(p["bcomf"], 1.2), 3.5)
            if getattr(self, "weather", None) is not None and self.weather.active:
                self._weather_habits(veh)
            if rng.random() < self.cfg.get("cutin", 0.0) and kind == "car":
                veh.cutin = True
                veh.T = 0.8
            # signalling habits vary: most drivers signal, some often don't, a few never do; now
            # and then someone drives around with a forgotten blinker on
            r = rng.random()
            veh.signal_habit = 0.95 if r < 0.75 else (0.5 if r < 0.95 else 0.0)
            if veh.cutin:
                veh.signal_habit = min(veh.signal_habit, 0.3)
            if rng.random() < 0.02:
                veh.blinker_stuck = veh.blinker = rng.choice(("left", "right"))
                veh.politeness = 0.0
            # how often this driver takes a fresh look at the vehicle ahead (0.5–1.4 s, a fixed trait;
            # never longer than most of the headway it keeps)
            veh.react = min(0.5 + 0.9 * self._trait(veh, 3), 0.8 * veh.T)
            r = rng.random()
            if r < self.cfg.get("runner_reckless", 0.0):
                veh.runner = "reckless"
            elif r < self.cfg.get("runner_reckless", 0.0) + self.cfg.get("runner_late", 0.0):
                veh.runner = "late"
            if lane.id.startswith(("hw:", "ramp_on")):
                if rng.random() < 0.35:
                    seg = self._lane_seg(lane)[0]
                    exits = [si for si in (3, 7, 11) if si > seg]
                    if exits:
                        veh.target_exit = rng.choice(exits)
        veh.update_pose()
        self.vehicles[veh.id] = veh
        return veh

    def _populate(self):
        m = self.map
        rng = self.rng
        drive = [ln for ln in m.lanes.values() if ln.kind in ("drive",) and not ln.is_bike]
        bikes = [ln for ln in m.lanes.values() if ln.is_bike and ln.kind == "bike" and ln.signal is None]
        self._rebuild_occ()
        if self._bubble:  # only around the ego (incl. close by), up to the local rush-hour density
            for _ in range(self.cfg["cars"] * 4):
                if self._count("veh") >= self._bubble_target:
                    break
                got = self._bubble_pick(0.0)
                if got is None:
                    continue
                ln, s = got
                if self._clear(ln.id, s, 12.0):
                    self._make_vehicle(ln, s, self._spawn_speed(ln, s, ln.speed_limit * rng.uniform(0.4, 0.85)))
                    self._rebuild_occ()
            for _ in range(self._bubble_bikes_target() * 4):
                if self._count("bike") >= self._bubble_bikes_target():
                    break
                if self._bubble_bike(25.0) is not None:
                    self._rebuild_occ()
            drive = []
            bikes = []
        for _ in range(self.cfg["cars"] * 3):
            if not drive or self._count("veh") >= self.cfg["cars"]:
                break
            ln = rng.choice(drive)
            s = rng.uniform(5, max(6, ln.length - 10))
            if not ln.successors and ln.length - s < 150.0:
                continue  # nobody starts life at the end of a lane that ends (an on-ramp's last metres)
            if self._clear(ln.id, s, 14.0):
                v = self._spawn_speed(ln, s, ln.speed_limit * rng.uniform(0.5, 0.9))
                self._make_vehicle(ln, s, v)
                self._rebuild_occ()
        for _ in range(self.cfg["bikes"] * 3):
            if self._count("bike") >= self.cfg["bikes"] or not bikes:
                break
            ln = rng.choice(bikes)
            s = rng.uniform(5, max(6, ln.length - 10))
            if self._clear(ln.id, s, 8.0):
                self._make_vehicle(ln, s, 4.5, "bike")
                self._rebuild_occ()
        for _ in range(self.cfg["peds"]):
            self._spawn_ped(initial=True)

    # ---------------------------------------------------------------- traffic bubble (big real maps)
    def _bubble_init(self):
        lanes = [ln for ln in self.map.lanes.values() if ln.kind == "drive" and not ln.is_bike and ln.length > 8.0]
        pts, own, ss = [], [], []
        for i, ln in enumerate(lanes):
            s = np.arange(4.0, ln.length - 4.0 + 1e-6, 10.0)
            if not len(s):
                s = np.array([ln.length / 2])
            x, y, _ = ln.poly.at(s)
            pts.append(np.stack([x, y], 1))
            own.append(np.full(len(s), i))
            ss.append(s)
        self._bl_lanes = lanes
        self._bl_P = np.concatenate(pts)
        self._bl_own = np.concatenate(own)
        self._bl_S = np.concatenate(ss)
        b = self._bubble
        dens = np.array([b["fw"] if ln.speed_limit >= 49 * 0.44704 or is_hw(ln) else
                         (b["art"] if ln.speed_limit >= 29 * 0.44704 or ln.left or ln.right else b["res"])
                         for ln in lanes])
        self._bl_dens = dens[self._bl_own] * 10.0 / 1000.0  # vehicles per 10 m sample
        # cyclists share the kerb lane of city streets (never freeways / ramps / fast arterials)
        okb = np.array([ln.right is None and not ln.freeway and not is_hw(ln) and ln.speed_limit <= 40 * 0.44704
                        for ln in lanes])
        self._bl_bike = okb[self._bl_own]
        self._bubble_target = 0
        self._bubble_update()

    def _bubble_update(self):
        b = self._bubble
        d2 = (self._bl_P[:, 0] - self.ego.x) ** 2 + (self._bl_P[:, 1] - self.ego.y) ** 2
        self._bl_d2 = d2
        self._bubble_target = int(min(self.cfg["cars"], float(self._bl_dens[d2 < b["r_max"] ** 2].sum())))

    def _spawn_speed(self, ln, s, v) -> float:
        """A speed for a vehicle appearing at s on lane ln that fits what is ahead of it: not faster than
        it could be going behind the vehicle in front, and able to stop comfortably for the end of a lane
        that ends, a red or yellow light, or a stop / yield line."""
        lead = self.lane_leader(ln.id, s, None, 80.0)
        if lead is not None:
            v = min(v, lead[1].v + 0.15 * max(0.0, lead[0] - s - 8.0))
        d_end = ln.length - s - 6.0
        lanes = self.map.lanes
        sc = [lanes[i] for i in ln.successors]
        if not sc or all((c.signal is not None and self.signal_color(c) in ("R", "Y"))
                         or (c.signal is None and c.control in ("stop", "yield")) for c in sc):
            v = min(v, math.sqrt(2.0 * 2.0 * max(d_end, 0.0)))
        return max(self._people_ahead_speed(ln, s, v), 0.0)

    SPAWN_BRAKE = 2.5  # m/s2: the most a vehicle already coming may have to brake for one that appears ahead of it

    def _room_behind(self, ln, s, v) -> bool:
        """...and a vehicle only appears where whoever is coming up behind it in that lane can fall in behind
        it braking gently: a car appeared at 13 m/s on a freeway lane 17 m in front of one doing 28 m/s
        (designed city, merge in the rain, 9305). Looks back along the lane and the lanes leading into it."""
        new_half = max(L for L, _ in DIMS.values()) / 2
        rows = [(s - so, o) for so, o in self._occ.get(ln.id, ()) if so < s]
        lanes = self.map.lanes
        for pid in ln.predecessors:
            pl = lanes[pid]
            rows += [(s + pl.length - so, o) for so, o in self._occ.get(pid, ()) if s + pl.length - so < 150.0]
        for d, o in rows:
            gap = d - o.length / 2 - new_half
            dv = max(o.v - v, 0.0)
            if gap < o.v * 1.0 + dv * dv / (2.0 * self.SPAWN_BRAKE) + 3.0:
                return False
        return True

    def _people_ahead_speed(self, ln, s, v) -> float:
        """...nor faster than it could stop, comfortably, for anyone on foot who is out in the road ahead
        of it: nobody appears at speed a few metres from a person who is already crossing."""
        if v <= 0.0 or not self.peds:
            return v
        ss = np.arange(0.0, v * v / 4.0 + 16.0, 2.0)
        xs, ys, _ = ln.poly.at(s + ss)  # (runs straight on past the end of the lane, over the crossing there)
        x0, y0, far2 = float(xs[0]), float(ys[0]), (float(ss[-1]) + 6.0) ** 2
        near2 = (ln.width / 2 + 3.5) ** 2  # in the lane, or two seconds' walk from it
        for p in self.peds.values():
            if (p.x - x0) ** 2 + (p.y - y0) ** 2 > far2:
                continue
            if p.crosswalk is None and "jaywalk" not in p.flags and "in_road" not in p.flags:
                continue  # on the pavement
            d2 = (xs - p.x) ** 2 + (ys - p.y) ** 2
            j = int(np.argmin(d2))
            if d2[j] < near2:
                v = min(v, math.sqrt(4.0 * max(float(ss[j]) - 8.0, 0.0)))
        return v

    def _spot_free(self, lane, s0, rv=11.0, rp=5.0):
        """Nothing (on any lane, or on foot) occupies the spot a new car would appear at. The room is
        measured for the longest vehicle that may appear (a bus) next to the one already there: 11 m
        between centres is room between two cars, not between two buses — a bus appeared on a main
        street with its body inside one turning into that lane (designed city, rush hour, 9102)."""
        x, y, _ = lane.poly.at(s0)
        x, y = float(x), float(y)
        new_half = max(L for L, _ in DIMS.values()) / 2
        for o in list(self.vehicles.values()) + list(self.actors.values()):
            r = max(rv, o.length / 2 + new_half + 2.5)
            if (o.x - x) ** 2 + (o.y - y) ** 2 < r * r:
                return False
        for p in self.peds.values():
            if (p.x - x) ** 2 + (p.y - y) ** 2 < rp * rp:
                return False
        return True

    def _bubble_pick(self, r_min):
        b = self._bubble
        d2 = self._bl_d2
        idx = np.nonzero((d2 >= r_min * r_min) & (d2 < b["r_max"] ** 2))[0]
        if not len(idx):
            return None
        w = self._bl_dens[idx]
        k = idx[int(np.searchsorted(np.cumsum(w), self.rng.random() * w.sum()))] if w.sum() > 0 else idx[0]
        k = min(k, len(self._bl_own) - 1)
        ln, s0 = self._bl_lanes[self._bl_own[k]], float(self._bl_S[k])
        if ln.length > 30.0:  # keep clear of the junction boxes at either end of the block
            s0 = min(max(s0, 9.0), ln.length - 14.0)
        if not ln.successors and ln.length - s0 < 150.0:
            return None  # not at the end of a lane that ends
        if not self._spot_free(ln, s0):
            return None
        return ln, s0

    def _bubble_bike(self, r_min):
        """A cyclist somewhere in the bubble's kerb lanes (city streets only)."""
        b = self._bubble
        d2 = self._bl_d2
        idx = np.nonzero(self._bl_bike & (d2 >= r_min * r_min) & (d2 < b["r_max"] ** 2))[0]
        if not len(idx):
            return None
        k = int(idx[self.rng.randrange(len(idx))])
        ln, s0 = self._bl_lanes[self._bl_own[k]], float(self._bl_S[k])
        if ln.length > 30.0:
            s0 = min(max(s0, 9.0), ln.length - 14.0)
        if not self._spot_free(ln, s0, rv=8.0) or not self._clear(ln.id, s0, 12.0):
            return None
        return self._make_vehicle(ln, s0, self.rng.uniform(3.5, 5.5), "bike")

    def _bubble_bikes_target(self):
        return max(3, int(self.cfg.get("bikes", 0)) // 3) if self.cfg.get("bikes", 0) else 0

    def _count(self, what):
        if what == "bike":
            return sum(1 for v in self.vehicles.values() if v.kind == "bike")
        return sum(1 for v in self.vehicles.values() if v.kind != "bike" and not v.is_ego)

    def _clear(self, lane_id, s, dist):
        for so, veh in self._occ.get(lane_id, ()):
            if abs(so - s) < dist:
                return False
        if self.ego.lane.id == lane_id and abs(self.ego.s - s) < dist + 20:
            return False
        return True

    STAGE_M = 115.0  # people join and leave the scene farther from the ego than any camera makes a person out

    def _spawn_ped(self, initial=False):
        m = self.map
        if not m.ped_nodes:
            return
        rng = self.rng
        if getattr(self, "_pn_n", -1) != len(m.ped_nodes):
            self._pn_keys = list(m.ped_nodes)
            self._pn_xy = np.array([m.ped_nodes[k] for k in self._pn_keys], float)
            self._pn_n = len(m.ped_nodes)
        d2 = (self._pn_xy[:, 0] - self.ego.x) ** 2 + (self._pn_xy[:, 1] - self.ego.y) ** 2
        ok = np.ones(len(d2), bool)
        if self._bubble:
            ok = d2 < self._bubble["ped_r"] ** 2
            n_near = int(ok.sum())
            # as many people as the area is walkable: downtown corners fill up, a residential block doesn't
            if not n_near or len(self.peds) >= 2 * n_near:
                return
        if not initial:
            # nobody appears out of thin air: whoever joins the scene does it out of sight and walks in
            # (the front camera resolves a person to about 92 m; the car moves on before anyone looks)
            ok = ok & (d2 > self.STAGE_M ** 2)
        idx = np.nonzero(ok)[0]
        if not len(idx):
            return
        for _ in range(10):
            node = self._pn_keys[int(idx[rng.randrange(len(idx))])]
            x, y = m.ped_nodes[node]
            # never materialise inside a vehicle (on real-map corners a bus can be swinging over the kerb)
            # — nor where one will be in a moment: the box covers the ground it rolls over in the next
            # half second (a bus at 10 m/s moves half a metre a tick, onto someone placed beside its nose)
            box = (x, y, 0.0, 1.6, 1.6)

            def swept(o):
                ahead = 0.5 * max(getattr(o, "v", 0.0), 0.0)
                return (o.x + 0.5 * ahead * math.cos(o.h), o.y + 0.5 * ahead * math.sin(o.h), o.h,
                        getattr(o, "length", 4.5) + ahead, getattr(o, "width", 1.8) + 0.4)
            if any((o.x - x) ** 2 + (o.y - y) ** 2 < 25.0 ** 2 and obb_overlap(box, swept(o))
                   for o in list(self.vehicles.values()) + list(self.actors.values())):
                continue
            break
        else:
            return
        p = Ped(self._id(), x, y, node, speed=rng.uniform(1.15, 1.6))
        p.z = m.ped_z.get(node, 0.0)
        p.late = rng.random() < self.cfg.get("late", 0.0)
        p.reckless = rng.random() < self.cfg.get("reckless", 0.0)
        p.jaywalk_p = self.cfg.get("jaywalk", 0.0) * (3.0 if p.reckless else 1.0)
        p.legs_left = rng.randint(3, 10)
        self.peds[p.id] = p

    # ---------------------------------------------------------------- helpers
    def _lane_seg(self, lane):
        c = self._hw_seg_cache.get(lane.id)
        if c is None:
            if lane.id.startswith("hw:"):
                _, si, k = lane.id.split(":")
                c = (int(si), int(k))
            elif lane.id.startswith("ramp_on_"):
                c = (int(lane.id.rsplit("_", 1)[1]) - 1, 3)
            elif lane.id.startswith("ramp_off_"):
                c = (int(lane.id.rsplit("_", 1)[1]) + 1, 3)
            else:
                c = (-1, -1)
            self._hw_seg_cache[lane.id] = c
        return c

    def _rebuild_occ(self):
        occ: dict[str, list] = {}
        for veh in self.vehicles.values():
            occ.setdefault(veh.lane.id, []).append((veh.s, veh))
        for lst in occ.values():
            lst.sort(key=lambda t: t[0])
        self._occ = occ

    def elev(self, o):
        """Grade level a body is firmly on (bridge / ground / tunnel), else None (unknown / changing)."""
        ln = getattr(o, "lane", None)
        if ln is None:
            return self._actor_deck(o)[0] if isinstance(o, Actor) else None
        if ln.level is None or not (ln.lvl_s0 <= o.s <= ln.lvl_s1):
            return None
        return ln.level

    def _actor_deck(self, o):
        """(grade level, deck height) under an off-lane actor. Read from the lane it is over and carried
        with it; read again only when it has moved on — and where the nearest lane then is on another
        level (it is passing under a bridge, or over a road), it stays on the level it came along."""
        c = o.lvl_xy
        if c is not None and (o.x - c[0]) ** 2 + (o.y - c[1]) ** 2 < 100.0:
            return o.lvl, o.zc
        near = getattr(self.map, "nearest_lane", None)
        ln, s = near(o.x, o.y, kinds=("drive", "connector")) if near is not None else (None, 0.0)
        if ln is None:
            lvl, z = (o.lvl, o.zc) if c is not None else (None, 0.0)
        else:
            z = ln.z_at(s) if ln.zk is not None else 0.0
            lvl = ln.level if ln.level is not None and ln.lvl_s0 <= s <= ln.lvl_s1 else None
            if c is not None and o.zc is not None and (abs(z - o.zc) > 3.0 or (
                    lvl is not None and o.lvl is not None and lvl != o.lvl)):
                lvl, z = o.lvl, o.zc
        o.lvl_xy, o.lvl, o.zc = (o.x, o.y), lvl, z
        return lvl, z

    def z_of(self, o) -> float:
        """Rendered height of a body (deck of the bridge / ramp it is on); 0 on the ground. Viz only."""
        ln = getattr(o, "lane", None)
        if ln is not None:
            return ln.z_at(o.s) if ln.zk is not None else 0.0
        pz = self.map.ped_z
        if hasattr(o, "node"):  # pedestrian: the walkway height they carry along their path
            if hasattr(o, "z"):
                return o.z
            if not pz:
                return 0.0
            ed = o.edge
            if ed:
                za, zb = pz.get(ed[0], 0.0), pz.get(ed[1], 0.0)
                if za == zb:
                    return za
                A, B = self.map.ped_nodes.get(ed[0]), self.map.ped_nodes.get(ed[1])
                if A is None or B is None:
                    return max(za, zb)
                L2 = (B[0] - A[0]) ** 2 + (B[1] - A[1]) ** 2 or 1e-9
                t = min(max(((o.x - A[0]) * (B[0] - A[0]) + (o.y - A[1]) * (B[1] - A[1])) / L2, 0.0), 1.0)
                return za + (zb - za) * t
            return pz.get(o.node, 0.0)
        return self._actor_deck(o)[1] or 0.0  # free-path actor: the deck it came along on

    def deck_z(self, o):
        """Height of the road / walkway a body is on (lane height profile, ped nodes, the deck an
        off-lane actor came along on); None if unknown."""
        if getattr(o, "lane", None) is not None or hasattr(o, "node"):
            return self.z_of(o)
        return self._actor_deck(o)[1] if isinstance(o, Actor) else None

    def levels_apart(self, a, b) -> bool:
        """On different levels of a grade separation (an overpass): they can't meet. Firm OSM levels, or
        (on maps with road heights) decks more than a car's height apart — short bridges are all ramp-end."""
        if not self._multilevel:
            return False
        la, lb = self.elev(a), self.elev(b)
        if la is not None and lb is not None and la != lb:
            return True
        if self.elevated:
            za, zb = self.deck_z(a), self.deck_z(b)
            return za is not None and zb is not None and abs(za - zb) > 3.5
        return False

    def _rebuild_arrays(self):
        objs = list(self.vehicles.values()) + list(self.peds.values()) + list(self.actors.values())
        n = len(objs)
        self.objs = objs
        if self._multilevel:
            self.A_lv = np.fromiter(((lv if (lv := self.elev(o)) is not None else np.nan) for o in objs), float, n)
        else:
            self.A_lv = np.full(n, np.nan)
        if self.elevated:
            self.A_z = np.fromiter(((z if (z := self.deck_z(o)) is not None else np.nan) for o in objs), float, n)
        else:
            self.A_z = np.full(n, np.nan)
        self.A_x = np.fromiter((o.x for o in objs), float, n)
        self.A_y = np.fromiter((o.y for o in objs), float, n)
        self.A_h = np.fromiter((o.h for o in objs), float, n)
        self.A_v = np.fromiter((o.v for o in objs), float, n)
        self.A_l = np.fromiter((o.length for o in objs), float, n)
        self.A_w = np.fromiter((o.width for o in objs), float, n)
        self.A_ped = np.fromiter((isinstance(o, Ped) or (isinstance(o, Actor) and o.kind in ("ped", "child"))
                                  for o in objs), bool, n)
        self.A_id = np.fromiter((o.id for o in objs), int, n)
        # velocity vectors (peds use their walking vector)
        vx = self.A_v * np.cos(self.A_h)
        vy = self.A_v * np.sin(self.A_h)
        for i, o in enumerate(objs):
            if isinstance(o, (Ped, Actor)):
                vx[i], vy[i] = o.vx, o.vy
        self.A_vx, self.A_vy = vx, vy

    # ------------------------------------------------------------ observation boundary
    OBS_RADIUS = 170.0

    def _turn_siblings(self, ln):
        """Turn paths a vehicle seen on `ln` could equally be on: all that leave the same approach
        lane(s) — the likeliest guess first (straight on, then by id; never where it is really going)."""
        c = self._sib_cache.get(ln.id)
        if c is None:
            lanes = self.map.lanes
            ids = {ln.id}
            for pid in ln.predecessors:
                for sid in lanes[pid].successors:
                    if turn_path(lanes[sid]):
                        ids.add(sid)
            c = tuple(sorted((lanes[i] for i in ids), key=lambda l: (l.movement != "straight", l.id)))
            self._sib_cache[ln.id] = c
        return c

    def _match_turn_path(self, x, y, h, ln):
        """The turn path a vehicle at this pose appears to be on: (lane, s, d, lane heading there). Paths
        that leave one approach lane start on top of each other; until they are far enough apart for a
        camera to tell (about half a metre / a few degrees) the answer is the likeliest path, not the
        one the driver has in mind."""
        res = []
        best = None
        for c in self._turn_siblings(ln):
            s_, d_ = c.poly.project(x, y)
            hl = float(c.poly.at(min(max(s_, 0.0), c.length))[2])
            cost = abs(d_) + 2.0 * abs((h - hl + math.pi) % (2 * math.pi) - math.pi)
            res.append((cost, c, s_, d_, hl))
            if best is None or cost < best:
                best = cost
        for cost, c, s_, d_, hl in res:
            if cost <= best + 0.5:
                return c, s_, d_, hl

    def _succ_guess(self, ln):
        """Where a vehicle that left our sight on `ln` most likely went on (a tracker's map prior)."""
        g = self._succ_cache.get(ln.id, 0)
        if g == 0:
            lanes = self.map.lanes
            sc = [lanes[i] for i in ln.successors]
            g = min(sc, key=lambda l: (l.movement not in (None, "straight"), l.id)) if sc else None
            self._succ_cache[ln.id] = g
        return g

    @staticmethod
    def _veh_proxy(veh):
        """An empty observation of a vehicle: what any camera can tell at a glance (which vehicle, what
        kind, how big), and neutral values for the behaviour-side fields. The driver's parameters (v0,
        T, amax, bcomf, s0, politeness, a_cmd, reaction time, weather habits) are not on it at all —
        reading one raises AttributeError."""
        o = object.__new__(Vehicle)
        o.id, o.kind, o.length, o.width = veh.id, veh.kind, veh.length, veh.width
        o.lc_d0 = o.lc_t = o.lc_T = o.d_bias = o.next_lc_check = o.signal_habit = o.lc_yaw = 0.0
        o.lc_dir = o.target_exit = o.blinker_stuck = o.pending_lc = o.lc_last_dir = None
        o.route = []
        o.runner = o.turn_sig_for = o.last_lane_id = ""
        o.cutin = o.is_ego = o.dead = o.scripted = False
        o.brake_until = o.stall_until = o.yield_until = o.yield_cool = -1.0
        o.yield_for = o.sig_for = -1
        o.sig_until = -1.0
        o.blink_on = None
        o.lc_last = o.hard_brake_t = o.blink_t = -1e9
        return o

    def _observe_vehicle(self, veh: Vehicle) -> Vehicle:
        """What a camera stack can know about another vehicle: pose, speed, size, its lamps (brake,
        indicator, hazard) and the lane it *appears* to be in (map-matched from where it is). Never its
        route, the turn it has in mind, its planned lane change, its driver's parameters or the sim's
        behaviour scripts (runner / cut-in / brake-check / stall). How long it has been standing comes
        from the track (see _track_vehicle), i.e. from what was watched, not from the sim's clock."""
        lanes = self.map.lanes
        ln = veh.lane
        o = self._veh_proxy(veh)
        o.x, o.y, o.h, o.v, o.a = veh.x, veh.y, veh.h, veh.v, veh.a
        if turn_path(ln):
            ln, s_, d_, hl = self._match_turn_path(veh.x, veh.y, veh.h, ln)
            o.d_dot = -veh.v * math.sin(veh.h - hl)
        elif veh.d == 0.0 and veh.lc_T <= 0.0 and veh.length <= 6.0 and veh.lc_yaw == 0.0:
            s_, d_, o.d_dot = veh.s, 0.0, 0.0  # on the centre line of its lane: nothing to match
        else:
            best = None
            for c in (ln, lanes[ln.left] if ln.left else None, lanes[ln.right] if ln.right else None):
                if c is None:
                    continue
                cs, cd = c.poly.project(veh.x, veh.y)
                if best is None or abs(cd) < abs(best[2]):
                    best = (c, cs, cd)
            ln, s_, d_ = best
            hl = float(ln.poly.at(min(max(s_, 0.0), ln.length))[2])
            # lateral velocity w.r.t. the matched lane (+right): how its body is seen to move sideways —
            # the way it points, and for a body that steers by its front axle (see Vehicle.side_speed) the
            # swing of its nose as well. A bike or the ego points the way it moves: nothing to add.
            o.d_dot = -veh.v * math.sin(veh.h - hl)
            if veh.length > 2.5 and not veh.is_ego and (veh.lc_yaw != 0.0 or veh.d_dot != 0.0):
                o.d_dot += veh.side_speed() - veh.v * math.sin(veh.lc_yaw)
        o.lane, o.s, o.d = ln, s_, d_
        o.blinker = veh.blinker  # the lamp is visible; the habit and the plan behind it are not
        o.crashed_at = veh.crashed_at
        fl = set()
        if veh.a < -1.0:
            fl.add("brake")  # brake lights
        if veh.crashed_at >= 0:
            fl.add("crashed")
        if veh.stall_until > self.t and veh.v < 0.5:
            fl.add("hazard")  # broken down: hazard lights on
        o.flags = fl
        o.stopped_since, o.stop_lane, o.stop_t = -1.0, "", -1.0
        return o

    def _track_vehicle(self, o, t):
        """Update the ego's track of a vehicle with this frame's observation `o`, and write onto `o`
        what only a track can tell: since when it has been seen standing, and at which stop line."""
        tr = self._trk.get(o.id)
        still = o.v < 0.1
        if tr is None:
            tr = self._trk[o.id] = _Track()
            tr.still, tr.stop_lane, tr.stop_t = -1.0, "", -1.0
        elif t - tr.t > 1.5 and not (still and tr.still >= 0 and abs(o.x - tr.x) + abs(o.y - tr.y) < 1.0):
            tr.still, tr.stop_lane, tr.stop_t = -1.0, "", -1.0  # lost and found again: a fresh track,
            # unless it is standing exactly where it stood (then it evidently never moved)
        ln = o.lane
        if tr.stop_lane and tr.stop_lane != ln.id:
            tr.stop_lane = ""
        if still:
            if tr.still < 0:
                tr.still = t
            if tr.stop_lane != ln.id and ln.length - o.s - o.length / 2 < 4.5:
                tr.stop_lane, tr.stop_t = ln.id, t  # seen standing at this lane's line from now
        else:
            tr.still = -1.0
        tr.t, tr.x, tr.y, tr.h, tr.v, tr.a = t, o.x, o.y, o.h, o.v, o.a
        tr.lane, tr.s, tr.d, tr.d_dot = ln, o.s, o.d, o.d_dot
        tr.flags, tr.blinker, tr.crashed = o.flags, o.blinker, o.crashed_at
        o.stopped_since, o.stop_lane, o.stop_t = tr.still, tr.stop_lane, tr.stop_t

    def _coast_vehicle(self, veh, tr, t):
        """A vehicle the cameras have lost for a moment (behind a truck, in a blind zone): where the
        tracker puts it — last seen position carried on along its lane at the last seen speed."""
        o = self._veh_proxy(veh)
        ln, s = tr.lane, tr.s + tr.v * (t - tr.t)
        for _ in range(3):
            if s <= ln.length:
                break
            nx = self._succ_guess(ln)
            if nx is None:
                break
            s -= ln.length
            ln = nx
        sc = min(max(s, 0.0), ln.length)
        x, y, h = ln.poly.at(sc)
        x, y, h = float(x), float(y), float(h)
        if s > sc:
            x += (s - sc) * math.cos(h)
            y += (s - sc) * math.sin(h)
        d = tr.d
        if d != 0.0:
            x += d * math.sin(h)
            y -= d * math.cos(h)
        o.x, o.y, o.h, o.v, o.a = x, y, h, tr.v, 0.0
        o.lane, o.s, o.d, o.d_dot = ln, s, d, 0.0
        o.blinker, o.crashed_at, o.flags = tr.blinker, tr.crashed, set(tr.flags)
        o.stopped_since, o.stop_lane, o.stop_t = tr.still, (tr.stop_lane if ln is tr.lane else ""), tr.stop_t
        return o

    def _ped_where(self, x, y, v):
        """(crosswalk a person at this spot is on, "signal" if standing at the kerb of one) — judged
        from where the person is, not from their plan."""
        on, on_d, wait = None, 9.0, ""
        for cw in self.map.crosswalks_near(x, y, 32.0):
            (ax, ay), (bx, by) = cw.a, cw.b
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            if L2 <= 0:
                continue
            tt = ((x - ax) * dx + (y - ay) * dy) / L2
            tc = min(max(tt, 0.0), 1.0)
            dist = math.hypot(x - ax - tc * dx, y - ay - tc * dy)
            if 0.03 < tt < 0.97 and dist < 2.2:
                if dist < on_d:
                    on, on_d = cw.id, dist
            elif dist < 2.5 and v < 0.4:
                wait = "signal"
        return on, ("" if on is not None else wait)

    def _observe_ped(self, p: Ped, x=None, y=None) -> Ped:
        """A person as the cameras see them: where, how fast, which way. Not their pace when unhindered,
        their destination, their patience or whether they are the jaywalking kind."""
        o = object.__new__(Ped)
        o.id, o.length, o.width, o.z = p.id, p.length, p.width, p.z
        if x is None:
            o.x, o.y, o.v, o.h, o.vx, o.vy = p.x, p.y, p.v, p.h, p.vx, p.vy
        o.node = ""
        o.waypoints = []
        o.target_node = o.edge = o.alt_node = None
        o.late = o.reckless = o.dead = False
        o.jaywalk_p = o.blocked_since = 0.0
        o.legs_left = o.detours = o.tick_try = 0
        o.gate_since = -1.0
        o.room_for, o.room_t = -1, -1e9
        o.crashed_at = p.crashed_at
        o.flags = p.flags & self.SEEN_FLAGS  # (what it is, as a camera tells: a deer is not a person)
        if x is None:
            o.crosswalk, o.waiting = self._ped_where(p.x, p.y, p.v)
        return o

    SEEN_FLAGS = frozenset({"animal"})  # flags that are a matter of appearance, not of intent

    def _observe_actor(self, a: Actor) -> Actor:
        """An off-lane road user (wrong-way driver, darting child, debris) as seen: pose, size, motion.
        Not its scripted path, where it is on it, or what it is about to be told to do."""
        o = object.__new__(Actor)
        o.id, o.kind, o.length, o.width = a.id, a.kind, a.length, a.width
        o.path = None
        o.s = o.d = 0.0
        o.x, o.y, o.h, o.v, o.a = a.x, a.y, a.h, a.v, a.a
        o.vx, o.vy, o.yaw_rate = a.vx, a.vy, a.yaw_rate
        o.crashed_at, o.dead, o.is_ego = a.crashed_at, False, False
        o.lvl, o.zc, o.lvl_xy = a.lvl, a.zc, a.lvl_xy  # (which deck it is on shows)
        fl = set(a.flags & self.SEEN_FLAGS)  # what it looks like (a deer is not a person) shows
        if a.crashed_at >= 0:
            fl.add("crashed")
        spd = math.hypot(a.vx, a.vy)
        if spd > 1.0 and a.kind not in ("ped", "child", "debris"):
            ln, _ = self.map.nearest_lane(a.x, a.y)
            if ln is not None:
                s_, _ = ln.poly.project(a.x, a.y)
                _, _, hl = ln.poly.at(min(max(s_, 0.0), ln.length))
                dh = abs((math.atan2(a.vy, a.vx) - float(hl) + math.pi) % (2 * math.pi) - math.pi)
                if dh > 2.3:
                    fl.add("wrongway")  # moving against the lane it is in
        o.flags = fl
        return o

    def _track_free(self, o, t):
        """Track of a pedestrian / off-lane actor: last seen position and velocity."""
        tr = self._trk.get(o.id)
        if tr is None:
            tr = self._trk[o.id] = _Track()
        tr.t, tr.x, tr.y, tr.h, tr.v, tr.vx, tr.vy = t, o.x, o.y, o.h, o.v, o.vx, o.vy
        tr.flags = o.flags

    def _coast_free(self, r, tr, t):
        """A person / actor out of sight for a moment: last seen position carried on at the last seen
        velocity (straight; the tracker knows nothing else)."""
        dt = t - tr.t
        x, y = tr.x + tr.vx * dt, tr.y + tr.vy * dt
        if isinstance(r, Ped):
            o = self._observe_ped(r, x, y)
            o.crosswalk, o.waiting = self._ped_where(x, y, tr.v)
        else:
            o = object.__new__(Actor)
            o.id, o.kind, o.length, o.width = r.id, r.kind, r.length, r.width
            o.path = None
            o.s = o.d = o.a = o.yaw_rate = 0.0
            o.crashed_at, o.dead, o.is_ego = r.crashed_at, False, False
            o.lvl, o.zc, o.lvl_xy = r.lvl, r.zc, r.lvl_xy
            o.flags = set(tr.flags)
        o.x, o.y, o.h, o.v, o.vx, o.vy = x, y, tr.h, tr.v, tr.vx, tr.vy
        return o

    def _noisy_observations(self, real, ego):
        """Rain / fog / snow degrade the camera measurements: position error grows with distance and is
        correlated over time (an AR(1) per tracked object, like a real tracker's bias), speed error too.
        Applies to what is seen this frame (`real`: {key: (true object, its observation)})."""
        c = self.weather.cur
        k = 0.0015 * (2.0 * c["rain"] + 3.0 * c["fog"] + 2.0 * c["snow"])
        if k <= 0.0:
            return False
        g = self._wx_rng.gauss
        seen = set()
        for r, o in real.values():
            key = (type(r).__name__, r.id)
            seen.add(key)
            st = self._obs_noise.get(key)
            if st is None:
                st = [g(0, 1), g(0, 1), g(0, 1)]
            else:
                st = [0.9 * st[0] + 0.436 * g(0, 1), 0.9 * st[1] + 0.436 * g(0, 1), 0.9 * st[2] + 0.436 * g(0, 1)]
            self._obs_noise[key] = st
            sx = k * math.hypot(r.x - ego.x, r.y - ego.y)
            o.x = r.x + st[0] * sx
            o.y = r.y + st[1] * sx
            f = max(0.0, 1.0 + 12.0 * k * st[2])  # ~5% speed error in heavy rain
            o.v = max(0.0, r.v * f)
            if hasattr(o, "vx"):
                o.vx, o.vy = getattr(r, "vx", 0.0) * f, getattr(r, "vy", 0.0) * f
            if isinstance(o, Vehicle) and o.lane is not None:
                o.s, o.d = o.lane.poly.project(o.x, o.y)
        for key in [kk for kk in self._obs_noise if kk not in seen]:
            del self._obs_noise[key]
        return True

    @contextmanager
    def perceived_view(self, ids, visible=None):
        """Everything the ego planner may know about other road users, for the duration of one plan:
        the ones its cameras are tracking (`ids`; None = all, i.e. perfect perception) within
        OBS_RADIUS, each replaced by an *observation* (see _observe_*). `visible` (default: ids.visible
        when the rig supplied one, else all of ids) are those actually seen this frame; a tracked one
        that is hidden right now is served as the tracker's coasted estimate — last seen position
        carried on at the last seen speed — never its true current pose, and one that has never been
        seen is not served at all. Ground truth is restored afterwards; NPC logic never runs inside."""
        ego = self.ego
        t = self.t
        keep = None if ids is None else ids if isinstance(ids, (set, frozenset)) else set(ids)
        if visible is None:
            visible = getattr(ids, "visible", None)
        vis = keep if visible is None else visible
        R2 = self.OBS_RADIUS ** 2
        ex, ey = ego.x, ego.y
        multi = self._multilevel
        trk = self._trk
        coasted = []

        def obs(o, kind):
            """Observation of the real object `o`, or None when the ego has nothing on it."""
            if keep is not None and o.id not in keep:
                return None
            if keep is None or o.id in vis:
                if (o.x - ex) ** 2 + (o.y - ey) ** 2 >= R2 or (multi and self.levels_apart(ego, o)):
                    return None  # (up on a bridge / down below: the cameras' depth puts it on another level)
                p = self._observe_vehicle(o) if kind == 0 else self._observe_ped(o) if kind == 1 \
                    else self._observe_actor(o)
                real[id(o)] = (o, p)
                return p
            tr = trk.get(o.id)
            if tr is None or t - tr.t > 3.0:
                return None  # tracked by the rig but never seen inside our range: no track to coast
            p = self._coast_vehicle(o, tr, t) if kind == 0 else self._coast_free(o, tr, t)
            if (p.x - ex) ** 2 + (p.y - ey) ** 2 >= R2 or (multi and self.levels_apart(ego, p)):
                return None
            coasted.append(p)
            return p

        saved = (self.vehicles, self._occ, self.objs, self.peds, self.actors,
                 self.A_x, self.A_y, self.A_h, self.A_v, self.A_l, self.A_w, self.A_ped, self.A_id,
                 self.A_vx, self.A_vy, self.A_lv, self.A_z)
        real = {}
        mine = False
        try:
            proxy = {}
            veh = {}
            for k, v in saved[0].items():
                if v is ego:
                    veh[k] = v
                elif (p := obs(v, 0)) is not None:
                    veh[k] = proxy[id(v)] = p
            peds = {}
            for k, q in saved[3].items():
                if (p := obs(q, 1)) is not None:
                    peds[k] = proxy[id(q)] = p
            acts = {}
            for k, a in saved[4].items():
                if (p := obs(a, 2)) is not None:
                    acts[k] = proxy[id(a)] = p
            noisy = self.weather.active and keep is not None and self._noisy_observations(real, ego)
            # the tracks take in what was seen this frame (noise and all)
            for r, o in real.values():
                if isinstance(o, Vehicle):
                    self._track_vehicle(o, t)
                else:
                    self._track_free(o, t)
            if self.tick % 100 < 2 and len(trk) > len(proxy):
                for i in [i for i, tr in trk.items() if t - tr.t > 10.0]:
                    del trk[i]
            m = np.fromiter((o is ego or id(o) in proxy for o in saved[2]), bool, len(saved[2]))
            self.objs = [o if o is ego else proxy[id(o)] for o, k in zip(saved[2], m) if k]
            self.vehicles, self.peds, self.actors = veh, peds, acts
            occ: dict[str, list] = {}
            for v in veh.values():
                occ.setdefault(v.lane.id, []).append((v.s, v))
            for lst in occ.values():
                lst.sort(key=lambda e: e[0])
            self._occ = occ
            (self.A_x, self.A_y, self.A_h, self.A_v, self.A_l, self.A_w, self.A_ped, self.A_id,
             self.A_vx, self.A_vy, self.A_lv, self.A_z) = (a[m] for a in saved[5:])
            if noisy or coasted:
                # the arrays must say what the observations say, not what is true
                cset = {id(o) for o in coasted}
                for i, o in enumerate(self.objs):
                    if o is ego or not (noisy or id(o) in cset):
                        continue
                    self.A_x[i], self.A_y[i], self.A_h[i], self.A_v[i] = o.x, o.y, o.h, o.v
                    if hasattr(o, "vx"):
                        self.A_vx[i], self.A_vy[i] = o.vx, o.vy
                    else:
                        self.A_vx[i], self.A_vy[i] = o.v * math.cos(o.h), o.v * math.sin(o.h)
                    if multi and id(o) in cset:
                        lv = self.elev(o)
                        self.A_lv[i] = np.nan if lv is None else lv
                        if self.elevated:
                            z = self.deck_z(o)
                            self.A_z[i] = np.nan if z is None else z
            # the wall: from here to the end of the plan nobody can ask a signal controller anything
            mine = self._sealed is None  # (a view inside a view: the outer one unseals)
            if mine:
                self._sealed, self.map.signals = self.map.signals, _SEALED
            yield
        finally:
            if mine and self._sealed is not None:
                self.map.signals, self._sealed = self._sealed, None
            (self.vehicles, self._occ, self.objs, self.peds, self.actors,
             self.A_x, self.A_y, self.A_h, self.A_v, self.A_l, self.A_w, self.A_ped, self.A_id,
             self.A_vx, self.A_vy, self.A_lv, self.A_z) = saved
            for r, o in real.values():  # the planner may tag what it saw (e.g. "erratic") for display
                if "erratic" in o.flags:
                    r.flags.add("erratic")

    def lane_leader(self, lane_id, s, me, max_dist=150.0):
        """Nearest vehicle ahead in this lane or its successors. Returns (s in this lane's frame, veh)."""
        lanes = self.map.lanes
        offset = 0.0
        lid = lane_id
        for _ in range(4):
            for so, veh in self._occ.get(lid, ()):
                if veh is me:
                    continue
                if so + offset > s:
                    return (so + offset, veh)
            offset += lanes[lid].length
            if offset - s > max_dist:
                return None
            succ = lanes[lid].successors
            if len(succ) != 1:
                # several branches: take the closest vehicle at the start of any of them
                best = None
                for q in succ:
                    occ = [(so, v) for so, v in self._occ.get(q, ()) if v is not me]
                    if occ and (best is None or occ[0][0] < best[0]):
                        best = occ[0]
                return None if best is None or best[0] + offset - s > max_dist else (best[0] + offset, best[1])
            lid = succ[0]
        return None

    def lane_follower(self, lane_id, s, me, max_dist=150.0):
        """Nearest vehicle behind in this lane or its predecessors. Returns (s in this lane's frame, veh)."""
        lanes = self.map.lanes
        best = None
        for so, veh in self._occ.get(lane_id, ()):
            if veh is me:
                continue
            if so < s:
                best = (so, veh)
            else:
                break
        if best is not None:
            return best
        frontier = [(lane_id, 0.0)]
        for _ in range(3):
            nxt = []
            for lid, off in frontier:
                for p in lanes[lid].predecessors:
                    po = off - lanes[p].length
                    if s - (po + lanes[p].length) > max_dist:
                        continue
                    occ = [(so, v) for so, v in self._occ.get(p, ()) if v is not me]
                    if occ:
                        cand = (occ[-1][0] + po, occ[-1][1])
                        if best is None or cand[0] > best[0]:
                            best = cand
                    else:
                        nxt.append((p, po))
            if best is not None:
                return best
            frontier = nxt
        return None

    # ---------------------------------------------------------- junctions without signals: giving way
    def conflicts(self, conn_id):
        """Other turn paths through the same junction that cross or join this one (map geometry, cached):
        list of (s on this path where the shared space starts, where it ends, other id, s on the other)."""
        cache = self.__dict__.setdefault("_cf_cache", {})
        out = cache.get(conn_id)
        if out is not None:
            return out
        lanes = self.map.lanes
        ln = lanes[conn_id]
        out = []
        if ln.node is not None and ln.kind in ("connector", "bike"):
            by_node = self.__dict__.get("_node_conns")
            if by_node is None:
                by_node = self.__dict__["_node_conns"] = {}
                for c in lanes.values():
                    if c.node is not None and c.kind in ("connector", "bike"):  # incl. bike-lane paths
                        by_node.setdefault(c.node, []).append(c)
            ss = np.arange(0.0, ln.length + 0.25, 0.5)
            P = np.column_stack([np.interp(ss, ln.poly.s, ln.poly.pts[:, 0]), np.interp(ss, ln.poly.s, ln.poly.pts[:, 1])])
            mine = set(ln.predecessors)
            for c in by_node.get(ln.node, ()):
                if c.id == conn_id or (mine & set(c.predecessors)):
                    continue  # the same lane fanning out
                if ln.level is not None and c.level is not None and ln.level != c.level:
                    continue
                cs = np.arange(0.0, c.length + 0.25, 0.5)
                Q = np.column_stack([np.interp(cs, c.poly.s, c.poly.pts[:, 0]), np.interp(cs, c.poly.s, c.poly.pts[:, 1])])
                D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
                near = D.min(axis=1) < 2.4  # car bodies would overlap (not just neighbouring lanes)
                if near.any():
                    i0 = int(np.argmax(near))
                    i1 = len(near) - 1 - int(np.argmax(near[::-1]))
                    out.append((float(ss[i0]), float(ss[i1]), c.id, float(cs[int(np.argmin(D[i0]))])))
            out.sort()
        cache[conn_id] = out
        return out

    def cross_eta(self, conn, me, know_routes=True, join=None):
        """Seconds until a vehicle that `me` must give way to reaches the part of the junction that the
        turn path `conn` uses (0 = it is there now, inf = nobody coming). Right of way comes from the
        signs (Lane.pri); between equals at stop signs, whoever stopped at their line first goes first.
        know_routes=False: judge only by where vehicles are and how fast (not where they intend to go).
        join = (own front bumper to the start of `conn`, reaction allowance s): paths that JOIN ours (one
        exit lane) are then judged as a driver joining traffic judges them — not "am I out of the shared
        space before it arrives" (there is no leaving it: we stay in front of it) but "can it fall in
        behind me with gentle braking": 0 if not, and not counted if it can."""
        lanes = self.map.lanes
        t = self.t
        best = math.inf
        mine = (me.stop_t, me.id) if me.stop_lane == me.lane.id and me.stop_t >= 0 else None
        for s0, s1, cid, sc in self.conflicts(conn.id):
            c = lanes[cid]
            joins = None
            if join is not None and c.pri > conn.pri and not set(c.successors).isdisjoint(conn.successors):
                joins = self._time_to(me, max(join[0] + s0, 0.0), conn)  # (s until our nose is in, speed then)
            for so, v in self._occ.get(cid, ()):
                if v is me or so - v.length / 2 > sc + 2.5:
                    continue  # through the shared space already
                if (v.v < 0.3 and v.stopped_since >= 0 and t - v.stopped_since > 4.0
                        and sc - so - v.length / 2 > 3.0):
                    continue  # sitting well short of our path, waiting for something else
                if joins is not None and self._falls_in(v, sc - so, joins, join[1]):
                    continue
                return 0.0
            if c.pri < conn.pri:
                continue  # they give way to us
            for pid in c.predecessors:
                p = lanes[pid]
                for so, v in self._occ.get(pid, ()):
                    if v is me:
                        continue
                    d_line = p.length - so - v.length / 2
                    d = d_line + sc
                    if d > 150.0:
                        continue
                    if know_routes and not v.is_ego and v.route and v.route[0] != cid and v.route[0] in p.successors:
                        continue  # indicating another way
                    if know_routes and v.yield_for == me.id and (v.v < 0.5 or v.v * v.v / (2.0 * v.bcomf) < d_line - 0.5):
                        continue  # holding back to let us go (an offer counts once it is slow enough to stop)
                    if c.pri == conn.pri:
                        if c.control == "stop" and v.stop_lane == pid and t - v.stop_t < 12.0:
                            # stopped at its line too: earlier arrival first (ties: lower id)
                            if mine is None or (v.stop_t, v.id) < mine:
                                return 0.0
                        continue
                    if v.v < 0.3 and v.stopped_since >= 0 and t - v.stopped_since > 4.0:
                        if not (know_routes and -1.0 < d_line < 2.0 and v.held_id != me.id and me.lane.id != conn.id):
                            continue  # standing still for a while: held up, not coming
                        # (and once we are on the turn path ourselves, inside the junction, whoever stands at
                        # their line is waiting for us: who is already in the junction goes first — Charlotte,
                        # merge, 9202: a car half-way along a long slip road and a car at the line of the turn
                        # it crosses each waited for the other for over a minute)
                        # ...unless it stands at its own line, waiting for the same gap we are: it goes
                        # first when the gap comes (Charlotte, rush hour in the rain, 9201: a truck at a
                        # stop sign and a truck turning off the main street both waited for one car, both
                        # set off the moment it had gone, and met in the junction)
                        best = min(best, math.sqrt(2.0 * max(d, 0.0) / 1.2))
                        continue
                    if v.v < 1.0 and d_line > 6.0:
                        continue  # queued back from the junction
                    if joins is not None:
                        if self._falls_in(v, d, joins, join[1]):
                            continue
                        return 0.0
                    best = min(best, self._eta_picking_up(v.v, d, c.speed_limit) if know_routes else d / max(v.v, 1.0))
        return best

    ETA_ACC = 1.2  # m/s2: how hard a driver judging a gap assumes someone pulling away may pick up speed

    @classmethod
    def _eta_picking_up(cls, v0, d, vlim):
        """Seconds for a vehicle now at v0 to cover d m if it picks up speed (ETA_ACC) towards the speed of
        its path — never more than holding its speed (or 1 m/s) would take. Holding its speed is how a
        car just pulling away looks 'far off': three cars waited at the lines of one junction for the same
        gap in the main-street traffic; the one with right of way went first, the two at stop signs saw it
        rolling at under 1 m/s, took it for 12 s away, went too, and the three locked in the middle
        (Charlotte, rush hour, 9200). Only what anyone can see goes in: where it is and how fast."""
        v0 = max(v0, 0.0)
        hold = d / max(v0, 1.0)
        vtop = max(v0, vlim, 1.0)
        a = cls.ETA_ACC
        t_acc = (vtop - v0) / a
        d_acc = v0 * t_acc + 0.5 * a * t_acc * t_acc
        t = (-v0 + math.sqrt(v0 * v0 + 2.0 * a * d)) / a if d <= d_acc else t_acc + (d - d_acc) / vtop
        return min(hold, t)

    JOIN_BRAKE = 2.0  # m/s2: braking a driver joining traffic may ask of the one who falls in behind

    def _falls_in(self, v, d, joins, react) -> bool:
        """Can `v`, its centre d m short of where our paths join, fall in behind us without more than
        gentle braking? The room it needs: what it covers until our nose is in (joins[0] s) and it has
        seen that (react s), plus slowing to the speed we have by then (joins[1]) at JOIN_BRAKE, plus a
        little standing room."""
        dv = max(v.v - joins[1], 0.0)
        return d - v.length / 2 > v.v * (joins[0] + react) + dv * dv / (2.0 * self.JOIN_BRAKE) + 2.0

    @staticmethod
    def _time_to(veh, dist, conn):
        """(seconds, speed on arrival) for `veh` to cover `dist` pulling away at 80 % of what it has,
        up to the speed the turn path `conn` is driven at."""
        a = veh.amax * 0.8
        vmax = max(min(conn.speed_limit, 9.0), 4.0)
        v = min(max(veh.v, 0.0), vmax)
        d_acc = (vmax * vmax - v * v) / (2.0 * a)
        if dist <= d_acc:
            v1 = math.sqrt(v * v + 2.0 * a * dist)
            return (v1 - v) / a, v1
        return (vmax - v) / a + (dist - d_acc) / vmax, vmax

    GIVE_WAY_AT_LINE_M = 20.0  # the paths meet further than this beyond the line: give way there, not at the line

    def give_way(self, veh, conn, dist_end, at_line=True):
        """Must `veh` hold before the stop / yield controlled turn path `conn`? At its line (at_line), or
        — on a long slip road, where the paths only meet far beyond the line — on the path itself, short
        of where they meet (dist_end is then minus the distance already driven along it). Giving way 87 m
        back from the merge asked for a 15-second hole in the traffic: sixteen cars stood two minutes
        beside a stream moving at walking pace, where drivers let one in who is waiting at the merge."""
        if at_line and conn.control == "stop" and not veh.runner and veh.stop_lane != veh.lane.id:
            return True  # stop sign: come to a full stop first (careless drivers roll through)
        confs = self.conflicts(conn.id)
        if not confs:
            return False
        if at_line and min(c[0] for c in confs) > self.GIVE_WAY_AT_LINE_M:
            return False  # nothing to give way to here: drive on to where the paths meet
        # time to get clear of the shared space from here
        d = dist_end + max(c[1] for c in confs) + veh.length + 1.0
        v, tt, x = max(veh.v, 0.0), 0.0, 0.0
        vmax = max(min(conn.speed_limit, 9.0), 4.0)
        while x < d and tt < 15.0:
            v = min(v + veh.amax * 0.8 * 0.1, vmax)
            x += v * 0.1
            tt += 0.1
        if at_line:
            waited = (self.t - veh.stop_t) if veh.stop_lane == veh.lane.id else 0.0
        else:
            waited = (self.t - veh.stopped_since) if veh.stopped_since >= 0 else 0.0
        margin = max(0.5, 2.0 - waited / 12.0)  # the longer the wait, the smaller the gap people take
        return self.cross_eta(conn, veh, join=(dist_end, margin / 2.0)) < tt + margin

    # ---------------------------------------------------------- permissive (flashing-yellow) left turns
    def left_conflicts(self, conn_id):
        """Opposing through/right connectors a left-turn connector crosses (map geometry, cached):
        list of (s_on_left where the conflict zone starts, s_on_left where it ends, other_id, s_on_other)."""
        cache = self.__dict__.setdefault("_lc_cache", {})
        if conn_id in cache:
            return cache[conn_id]
        lanes = self.map.lanes
        ln = lanes[conn_id]
        out = []
        if ln.signal is not None and ln.phase and ln.phase.endswith("_left"):
            base = ln.phase[:-5]
            ss = np.arange(0.0, ln.length, 0.5)
            P = np.array([ln.poly.point(x)[:2] for x in ss]) if hasattr(ln.poly, "point") else None
            if P is None:
                P = np.column_stack([np.interp(ss, ln.poly.s, ln.poly.pts[:, 0]), np.interp(ss, ln.poly.s, ln.poly.pts[:, 1])])
            h0 = math.atan2(*(ln.poly.pts[1] - ln.poly.pts[0])[::-1])
            for c in lanes.values():
                if c.signal != ln.signal or c.phase != base or c.movement == "left" or c.id == ln.id:
                    continue
                hc = math.atan2(*(c.poly.pts[1] - c.poly.pts[0])[::-1])
                if abs((hc - h0 + math.pi) % (2 * math.pi) - math.pi) < 2.0:
                    continue  # same-direction movement, not oncoming
                cs = np.arange(0.0, c.length, 0.5)
                Q = np.column_stack([np.interp(cs, c.poly.s, c.poly.pts[:, 0]), np.interp(cs, c.poly.s, c.poly.pts[:, 1])])
                D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
                near = D.min(axis=1) < 2.4  # car bodies would overlap (not just neighbouring lanes)
                if near.any():
                    i0 = int(np.argmax(near))
                    i1 = len(near) - 1 - int(np.argmax(near[::-1]))
                    j = int(np.argmin(D[i0]))
                    out.append((float(ss[i0]), float(ss[i1]), c.id, float(cs[j])))
        out.sort()
        cache[conn_id] = out
        return out

    @staticmethod
    def arrive_time(d, v, vcap=13.0, acc=1.8):
        """Seconds to cover d metres from speed v while speeding up at `acc` towards vcap: a queue pulling
        away from a green light is coming, although distance / speed says it never will."""
        if d <= 0.0:
            return 0.0
        v = max(v, 0.0)
        if v >= vcap:
            return d / v
        t1 = (vcap - v) / acc
        d1 = v * t1 + 0.5 * acc * t1 * t1
        if d1 >= d:
            return (-v + math.sqrt(v * v + 2.0 * acc * d)) / acc
        return t1 + (d - d1) / vcap

    def oncoming_eta(self, conn_id, me=None, know_routes=True, seen=None):
        """Smallest time (s) until an oncoming vehicle reaches the conflict zone of this left turn.
        Judged from where the oncoming vehicles are, how fast they are and how they could speed up, and
        from what the turner's own signal head says about them (flashing yellow: they have green; solid
        yellow: theirs is ending; green arrow / red: they are held). know_routes=False (always for the
        ego): nothing about where they intend to go. seen=(colour or None, seconds it has been watched
        showing it): the turner's head as its own camera reads it — then the signal itself is not asked."""
        lanes = self.map.lanes
        ln = lanes[conn_id]
        if me is not None and me.is_ego:
            know_routes = False
        t = self.t
        col, fy_for = "FY", 1e9
        if ln.signal is not None and seen is not None:
            col, fy_for = seen[0] or "FY", seen[1]  # (cannot read it: assume the others have green)
        elif ln.signal is not None:
            sig = self.map.signals[ln.signal]
            col = sig.color(ln.phase, t)
            if col == "FY":
                fy_for = sig.phase_at(t)[1]
        best = math.inf
        for s0, s1, cid, sc in self.left_conflicts(conn_id):
            c = lanes[cid]
            vcap = max(c.speed_limit, 4.0)
            for so, v in self._occ.get(cid, ()):
                if v is me:
                    continue
                if so - v.length / 2 > sc + 3.0:
                    continue  # already through the conflict
                if v.v < 0.3 and v.stopped_since >= 0 and t - v.stopped_since > 2.0:
                    continue  # standing still, yielding to us: a standoff is broken by the turner going
                d = max(sc - so - v.length / 2, 0.0)
                best = min(best, 0.0 if d < 2.0 else self.arrive_time(d, v.v, vcap))
            # the approach: back along the lanes that feed this movement, 150 m
            front = [(pid, sc, cid) for pid in c.predecessors]
            for _ in range(3):
                nxt = []
                for pid, base, toward in front:
                    p = lanes[pid]
                    for so, v in self._occ.get(pid, ()):
                        if v is me:
                            continue
                        d_line = p.length - so - v.length / 2 + (base - sc)
                        d = d_line + sc
                        if d > 150.0:
                            continue
                        if know_routes and not v.is_ego and v.route and v.route[0] != toward \
                                and v.route[0] in p.successors:
                            continue  # going another way
                        if know_routes and me is not None and v.yield_for == me.id:
                            continue  # holding back to let us go
                        if col != "FY" and v.v * v.v / (2 * (3.5 if col == "Y" else 4.5)) < d_line - 1.0:
                            continue  # their light is ending / red and they can stop for it
                        if v.v < 0.3 and v.stopped_since >= 0 and min(fy_for, t - v.stopped_since) > 6.0:
                            continue  # did not move off with its green: held up, not coming
                        best = min(best, self.arrive_time(d, v.v, vcap))
                    if base + p.length < 150.0:
                        nxt += [(q, base + p.length, pid) for q in p.predecessors]
                front = nxt
                if not front:
                    break
        return best

    def clear_time(self, veh, d, vmax):
        """Seconds for `veh` to cover d metres from its speed now, pulling away as it normally does."""
        v, tt, x = max(veh.v, 0.0), 0.0, 0.0
        acc = veh.amax * 0.8
        while x < d and tt < 15.0:
            v = min(v + acc * 0.1, vmax)
            x += v * 0.1
            tt += 0.1
        return tt

    def left_must_wait(self, veh, conn, at):
        """Permissive left turn: is the gap in oncoming traffic too small for `veh` to get through the
        oncoming lanes from where it is? `at` = front bumper to the start of the turn path (negative on it)."""
        confs = self.left_conflicts(conn.id)
        if not confs:
            return False
        tt = self.clear_time(veh, at + max(c[1] for c in confs) + veh.length + 1.0,
                             max(min(conn.speed_limit, 9.0), 4.0))
        waited = (self.t - veh.stopped_since) if veh.stopped_since >= 0 else 0.0
        margin = max(1.0, 2.5 - waited / 12.0)  # the longer the wait, the smaller the gap people take
        return self.oncoming_eta(conn.id, veh) < tt + margin

    def signal_color(self, conn) -> str:
        if conn.signal is None:
            return "G"
        return self.map.signals[conn.signal].color(conn.phase, self.t)  # (raises while the brain is thinking)

    def lamp(self, conn) -> str:
        """The lit lamp itself. For sim.observe only, which decides whether the camera can read it."""
        sig = self._sealed if self._sealed is not None else self.map.signals
        return sig[conn.signal].color(conn.phase, self.t)

    def red_elapsed(self, conn) -> float:
        sig = self.map.signals[conn.signal]
        tc = (self.t + sig.offset) % sig.cycle
        acc = 0.0
        end = 0.0
        for name, dur in sig.phases:
            acc += dur
            if name == conn.phase + "_Y":
                end = acc
        return (tc - end) % sig.cycle

    # -------------------------------------------------------- path sampling
    def path_ahead(self, veh: Vehicle, length: float, route=None, step=2.0, from_front=True):
        """Sample the lane path ahead of a vehicle. Returns xs, ys, hs, ss (ss from start point)."""
        lanes = self.map.lanes
        route = veh.route if route is None else route
        lane = veh.lane
        s = veh.s + (veh.length / 2 if from_front else 0.0)
        xs, ys, hs, ss = [], [], [], []
        acc = 0.0
        ri = 0
        while acc < length:
            if s > lane.length:
                nxt = route[ri] if ri < len(route) else None
                ri += 1
                if nxt is None:
                    break
                s -= lane.length
                lane = lanes[nxt]
                continue
            seg = min(lane.length - s, length - acc)
            n = max(1, int(seg / step))
            loc = s + np.linspace(0.0, seg, n + 1)[:-1] if seg > 0 else np.array([s])
            x, y, h = lane.poly.at(loc)
            xs.append(np.atleast_1d(x))
            ys.append(np.atleast_1d(y))
            hs.append(np.atleast_1d(h))
            ss.append(acc + (loc - s))
            acc += max(seg, 1e-3)
            s = lane.length + 1e-6
        if not xs:
            x, y, h = lane.poly.at(min(s, lane.length))
            return (np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(h), np.zeros(1))
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(hs), np.concatenate(ss)

    def corridor_obstacle(self, veh: Vehicle, px, py, ph, ps, margin=0.35, predict=True, skip=()):
        """Nearest obstacle along a path. Returns (gap, speed_along, obj) or (None, None, None)."""
        R = ps[-1] + 12.0 if len(ps) else 20.0
        dx0 = self.A_x - veh.x
        dy0 = self.A_y - veh.y
        near = (dx0 * dx0 + dy0 * dy0) < R * R
        near &= self.A_id != veh.id
        for i in skip:
            near &= self.A_id != i
        if self._multilevel:
            lv = self.elev(veh)
            if lv is not None:
                near &= ~(np.isfinite(self.A_lv) & (self.A_lv != lv))  # traffic on an overpass / underpass
            if self.elevated:
                zv = self.deck_z(veh)
                if zv is not None:
                    near &= ~(np.isfinite(self.A_z) & (np.abs(self.A_z - zv) > 3.5))
        idx = np.nonzero(near)[0]
        if len(idx) == 0 or len(px) == 0:
            return None, None, None
        ox, oy = self.A_x[idx], self.A_y[idx]
        dx = ox[:, None] - px[None, :]
        dy = oy[:, None] - py[None, :]
        d2 = dx * dx + dy * dy
        j = np.argmin(d2, axis=1)
        lat = np.sqrt(d2[np.arange(len(idx)), j])
        rel = self.A_h[idx] - ph[j]
        c = np.abs(np.cos(rel))
        sn = np.abs(np.sin(rel))
        l, w = self.A_l[idx], self.A_w[idx]
        half_perp = sn * l / 2 + c * w / 2
        half_along = c * l / 2 + sn * w / 2
        inside = lat < veh.width / 2 + half_perp + margin
        # exclude things behind our front bumper
        fx, fy, fh = px[0], py[0], ph[0]
        along0 = (ox - fx) * math.cos(fh) + (oy - fy) * math.sin(fh)
        inside &= along0 > -half_along
        arc = ps[j] - half_along
        best_gap, best_v, best_obj = None, None, None
        for k in np.nonzero(inside)[0]:
            g = max(arc[k], 0.0)
            if best_gap is None or g < best_gap:
                o = self.objs[idx[k]]
                spd = self.A_v[idx[k]] * math.cos(rel[k])
                best_gap, best_v, best_obj = g, max(spd, 0.0), o
        if predict:
            # crossing agents / peds: where will they be in the next seconds?
            cross = (c < 0.7) | self.A_ped[idx]
            cand = np.nonzero(cross & ~inside)[0]
            if len(cand):
                for tt in (0.6, 1.2, 1.8, 2.5):
                    qx = ox[cand] + self.A_vx[idx[cand]] * tt
                    qy = oy[cand] + self.A_vy[idx[cand]] * tt
                    ddx = qx[:, None] - px[None, :]
                    ddy = qy[:, None] - py[None, :]
                    dd2 = ddx * ddx + ddy * ddy
                    jj = np.argmin(dd2, axis=1)
                    ll = np.sqrt(dd2[np.arange(len(cand)), jj])
                    ins = ll < veh.width / 2 + half_perp[cand] + margin
                    for k in np.nonzero(ins)[0]:
                        g = max(ps[jj[k]] - half_along[cand[k]], 0.0)
                        # only matters if we would be there around then
                        if g > veh.v * tt + 12.0:
                            continue
                        if best_gap is None or g < best_gap:
                            best_gap, best_v, best_obj = g, 0.0, self.objs[idx[cand[k]]]
        return best_gap, best_v, best_obj

    # ------------------------------------------------------------- NPC logic
    def _ensure_route(self, veh: Vehicle, n=2, ahead=0.0):
        """Keep the route at least n lanes long — and long enough to cover `ahead` metres of road: a
        driver looks down the road it is going to take (_npc_lead), and where that is a string of short
        pieces two of them are 14 m (a car came off a turn at 10 m/s and only saw the bus standing 20 m
        ahead, beyond the end of its route, when it was 10 m away)."""
        lanes = self.map.lanes
        last = lanes[veh.route[-1]] if veh.route else veh.lane
        cover = math.inf
        if ahead > 0.0:
            cover = veh.lane.length - veh.s
            for r in veh.route:
                cover += lanes[r].length
        while len(veh.route) < n or (cover < ahead and len(veh.route) < 12):
            succ = last.successors
            if not succ:
                return
            if veh.kind == "bike" and not last.is_bike:
                def _fw(lid):
                    cn = lanes[lid]
                    return cn.freeway or is_hw(cn) or any(lanes[q].freeway or is_hw(lanes[q]) for q in cn.successors)
                succ = [q for q in succ if not _fw(q)]
                if not succ:  # only a freeway ahead: the cyclist turns off here
                    veh.dead = True
                    return
            if len(succ) > 1 and veh.length > 6.0:
                # a bus / truck takes the turns it fits round, and keeps out of a lane it could only
                # leave round a corner too tight for it — wherever the road gives it the choice
                fit = [q for q in succ if self._long_fits(veh.length, veh.width, lanes[q])]
                if fit:
                    succ = [q for q in fit if self._long_way_on(veh.length, veh.width, lanes[q])] or fit
            if len(succ) > 1:
                keep = self._lane_keeping(last)
                succ = [q for q in succ if q in keep] or succ
            if len(succ) == 1:
                nxt = succ[0]
            else:
                w = []
                for sid in succ:
                    mv = lanes[sid].movement
                    w.append(0.6 if mv == "straight" else 0.2)
                nxt = self.rng.choices(succ, weights=w)[0]
            veh.route.append(nxt)
            last = lanes[nxt]
            cover += last.length

    KERB_ROOM = 0.375 + 0.35 + 0.1  # half a person, the room a driver leaves them (corridor_obstacle), a little over

    def _long_fits(self, length: float, width: float, conn) -> bool:
        """Can a bus / truck of this size take turn path `conn` without its body passing over a spot where
        people wait to cross? A long vehicle cuts inside a tight turn (its body lies on the chord between
        its axles, Vehicle.update_pose): round a corner whose kerb is close, its flank sweeps the
        pavement. Drivers of long vehicles do not take such corners when there is another way. Map
        geometry only, worked out once per turn path and vehicle size — the very corridor the driver
        looks down as it turns (_npc_lead), against every waiting spot beside it."""
        if length <= 6.0 or not turn_path(conn):
            return True
        cache = self.__dict__.setdefault("_fit_cache", {})
        key = (conn.id, length, width)
        got = cache.get(key)
        if got is None:
            got = cache[key] = self._long_fits_calc(length, width, conn)
        return got

    def _long_fits_calc(self, length, width, conn) -> bool:
        m = self.map
        if not m.ped_nodes:
            return True
        if getattr(self, "_pn_n", -1) != len(m.ped_nodes):
            self._pn_keys = list(m.ped_nodes)
            self._pn_xy = np.array([m.ped_nodes[k] for k in self._pn_keys], float)
            self._pn_n = len(m.ped_nodes)
        lanes = m.lanes
        run = length / 2 + 8.0  # road either side of the turn over which the body is still swinging
        xs, ys, hs = [], [], []
        pre = next((lanes[q] for q in conn.predecessors if q in lanes), None)
        suc = next((lanes[q] for q in conn.successors if q in lanes), None)
        if pre is not None:
            x, y, h = pre.poly.at(np.arange(max(pre.length - run, 0.0), pre.length, 1.0))
            xs.append(x), ys.append(y), hs.append(h)
        x, y, h = conn.poly.at(np.minimum(np.arange(0.0, conn.length + 1.0, 1.0), conn.length))
        xs.append(x), ys.append(y), hs.append(h)
        if suc is not None:
            x, y, h = suc.poly.at(np.arange(1.0, min(run, suc.length), 1.0))
            xs.append(x), ys.append(y), hs.append(h)
        px, py, ph = np.concatenate(xs), np.concatenate(ys), np.concatenate(hs)
        if len(px) < 3:
            return True
        cx, cy, _ = conn.poly.at(conn.length / 2)
        near = (self._pn_xy[:, 0] - float(cx)) ** 2 + (self._pn_xy[:, 1] - float(cy)) ** 2 \
            < (conn.length / 2 + run + 6.0) ** 2
        N = self._pn_xy[near]
        if not len(N):
            return True
        half = length / 2 - 1.0
        ds = np.maximum(np.hypot(np.diff(px), np.diff(py)), 0.5)
        sag = np.clip(0.5 * half * half * np.append(_dheading(ph) / ds, 0.0), -2.0, 2.0)  # + = towards the left
        reach2 = (width / 2 + self.KERB_ROOM) ** 2
        for qx, qy in ((px, py), (px - sag * np.sin(ph), py + sag * np.cos(ph))):
            if float(((N[:, 0, None] - qx[None, :]) ** 2 + (N[:, 1, None] - qy[None, :]) ** 2).min()) < reach2:
                return False
        return True

    def _long_way_on(self, length: float, width: float, ln) -> bool:
        """From lane `ln`, is there a way on that a vehicle of this size fits round? (Also where the road
        simply carries on, or ends.) For a turn path: from the lane it leads into."""
        if length <= 6.0:
            return True
        lanes = self.map.lanes
        if turn_path(ln):
            nxt = [lanes[q] for q in ln.successors if q in lanes]
            return not nxt or any(turn_path(q) or self._long_way_on(length, width, q) for q in nxt)
        succ = [lanes[q] for q in ln.successors if q in lanes]
        return not succ or any(self._long_fits(length, width, q) for q in succ)

    def _lane_keeping(self, lane):
        """Successors of `lane` a driver normally takes (map geometry, cached): where several turn paths
        go the same way onto the same road, the one that keeps the lane position (counted from the left;
        from the right for right turns) — not the ones that cross over to another lane inside the junction."""
        cache = self.__dict__.setdefault("_keep_cache", {})
        got = cache.get(lane.id)
        if got is None:
            lanes = self.map.lanes

            def pos(ln, side):
                n = 0
                while getattr(ln, side) and n < 12:
                    ln = lanes[getattr(ln, side)]
                    n += 1
                return n, ln.id

            groups: dict = {}
            for sid in lane.successors:
                c = lanes[sid]
                tgt = lanes[c.successors[0]] if c.kind == "connector" and len(c.successors) == 1 else c
                side = "right" if c.movement == "right" else "left"
                k, edge = pos(tgt, side)
                groups.setdefault((c.movement, edge), []).append((abs(k - pos(lane, side)[0]), sid))
            got = set()
            for g in groups.values():
                best = min(d for d, _ in g)
                got.update(sid for d, sid in g if d == best)
            cache[lane.id] = got
        return got

    def _gives_way(self, p, c) -> bool:
        """Traffic entering a junction by turn path `p` has to give way to traffic entering by `c`
        (red light, stop / yield sign, lower-priority road)."""
        if p.signal is not None and self.signal_color(p) == "R":
            return True
        return p.pri < c.pri or (p.control is not None and c.control is None)

    def _merge_leader(self, veh: Vehicle):
        """Virtual leader across converging paths. Where another lane or turn path joins the lane we are
        about to use, whoever is nearer the joining point goes first (lower id on a tie) and the other
        falls in behind as if already following it — before the bodies meet. Returns (gap, vehicle,
        own distance to the joining point) or None. A vehicle standing short of the joining point is not
        going anywhere now; one still on its approach that has to give way to us is not followed either."""
        route = veh.route
        if not route:
            return None
        lanes = self.map.lanes
        occ = self._occ
        d = veh.lane.length - veh.s  # own centre to the joining point
        prev = veh.lane
        reach = max(30.0, veh.v * 4.0 + 15.0)
        t = self.t
        best = None
        mo = self._merge_order
        if len(mo) > 400 and self.tick % 200 == 0:
            for k_ in [k_ for k_, v_ in mo.items() if t - v_[1] > 5.0]:
                del mo[k_]
        for k, nid in enumerate(route[:2]):
            m = lanes[nid]
            if len(m.predecessors) > 1:
                for pid in m.predecessors:
                    if pid == prev.id:
                        continue
                    p = lanes[pid]
                    # how far ahead we look is measured to where the two paths close up, not to where
                    # they end: on a long tapered join that is 70 m earlier (two cars came down a ramp
                    # and the lane beside it level with each other, and each first looked for the other
                    # when they were already side by side in the taper)
                    close = self._merge_close(prev, p)
                    if k and d - close > reach:
                        continue
                    inbox = turn_path(p)
                    srcs = [(pid, 0.0, True)]
                    if inbox and p.length - close < reach:
                        srcs += [(q, p.length, False) for q in p.predecessors]
                    yields = None
                    waits_at = -1.0  # (worked out when somebody is on the path)
                    for lid, extra, on_p in srcs:
                        lst = occ.get(lid)
                        if not lst:
                            continue
                        ln_len = lanes[lid].length
                        for so, o in lst:
                            if o is veh:
                                continue
                            rem = ln_len - so + extra
                            # who goes first is settled once and kept (two cars level with each other must
                            # not swap places every time one of them eases off): the one clearly nearer;
                            # level, the one that will be there first. It changes hands only when the other
                            # has got clearly ahead.
                            key = (veh.id, o.id) if veh.id < o.id else (o.id, veh.id)
                            st = mo.get(key)
                            if st is not None and t - st[1] < 1.0:
                                first = st[0]
                                if first == veh.id and rem < d - 6.0:
                                    first = o.id
                                elif first == o.id and d < rem - 6.0:
                                    first = veh.id
                            elif abs(rem - d) < 5.0:
                                e_me, e_o = d / max(veh.v, 2.0), rem / max(o.v, 2.0)
                                first = o.id if (e_o < e_me or (e_o == e_me and o.id < veh.id)) else veh.id
                            else:
                                first = o.id if rem < d else veh.id
                            mo[key] = (first, t)
                            if first == veh.id:
                                continue  # it falls in behind us
                            if (o.v < 0.5 and o.stopped_since >= 0 and t - o.stopped_since > 1.5
                                    and rem - o.length / 2 > 2.0):
                                continue
                            if not (on_p and inbox):
                                # still approaching: only if it really comes this way and need not wait for us
                                if not on_p and not (o.route and o.route[0] == pid):
                                    continue
                                if yields is None:
                                    yields = self._gives_way(p, prev)
                                if yields:
                                    continue
                            elif p.control is not None and p.signal is None:
                                # on a slip road whose giving-way is done on the path (give_way): until its
                                # nose is in the space the paths share it is waiting for us, not going first
                                if waits_at == -1.0:
                                    cf = self.conflicts(pid)
                                    q0 = min(q[0] for q in cf) if cf else 0.0
                                    waits_at = q0 - 0.5 if (q0 > self.GIVE_WAY_AT_LINE_M and self._gives_way(p, prev)) else None
                                if waits_at is not None and so + o.length / 2 < waits_at and veh.yield_for != o.id \
                                        and o.runner != "reckless":
                                    continue
                            g = d - rem - (o.length + veh.length) / 2
                            if best is None or g < best[0]:
                                # room left before the two paths have closed up to a body's width (long
                                # before the joining point where two lanes taper into one)
                                best = (g, o, d - close)
            d += m.length
            prev = m
        return best

    def _merge_close(self, own, other) -> float:
        """How far before their common end the paths `own` and `other` are already within a body's width
        of each other (m, along `own`) — where two vehicles side by side would touch."""
        key = (own.id, other.id)
        c = self._merge_close_c.get(key)
        if c is None:
            n = min(own.length, other.length, 90.0)
            c = 0.0
            r = 2.0
            while r <= n:
                xa, ya, _ = own.poly.at(own.length - r)
                xb, yb, _ = other.poly.at(other.length - r)
                if math.hypot(float(xa) - float(xb), float(ya) - float(yb)) > 3.0:
                    break
                c = r
                r += 2.0
            self._merge_close_c[key] = c
        return c

    def _exit_blocked(self, veh: Vehicle, conn) -> bool:
        """Keep the junction clear: no room for `veh` beyond the turn path `conn` — a queue reaches back
        towards the junction, counting everyone already on their way into that space."""
        lanes = self.map.lanes
        route = veh.route
        eid = route[1] if len(route) > 1 else (conn.successors[0] if len(conn.successors) == 1 else None)
        if eid is None:
            return False
        occ = self._occ
        for so, o in occ.get(conn.id, ()):
            # someone is standing on our own path through the junction: follow them in only if the whole
            # vehicle fits behind them — nobody queues with their nose across the line and the crosswalk
            if o is not veh and o.v < 2.0 and so - o.length / 2 < veh.length + veh.s0 + 1.0:
                return True
        room, used, off, lid = None, 0.0, 0.0, eid
        for _ in range(3):
            for so, o in occ.get(lid, ()):
                if o is veh:
                    continue
                if o.v < 2.0:
                    room = off + so - o.length / 2
                    break
                used += o.length + 2.5
            if room is not None:
                break
            off += lanes[lid].length
            succ = lanes[lid].successors
            if off > 45.0 or len(succ) != 1:
                break
            lid = succ[0]
        if room is None or room > 45.0:
            return False
        for pid in lanes[eid].predecessors:
            for so, o in occ.get(pid, ()):
                if o is not veh:
                    used += o.length + 2.5
        return room - used < veh.length + veh.s0 + 1.0

    def _box_manners(self, veh: Vehicle, conn, at) -> float:
        """How drivers treat a vehicle that stands (or creeps) inside the junction short of their path,
        waiting to get across it — any vehicle. Nobody barges past its nose at speed; some stop at their
        line and let it go (the longer it has been stuck there, the more of them do), for a few seconds.
        `at` = front bumper to the start of our turn path `conn` (negative once on it). Returns an
        acceleration limit (inf = none)."""
        confs = self.conflicts(conn.id)
        t = self.t
        lim = math.inf
        yielding = False
        if confs:
            occ = self._occ
            for s0, s1, cid, sc in confs:
                lst = occ.get(cid)
                if not lst:
                    continue
                for so, x in lst:
                    if x is veh or x.v > 1.5 or x.crashed_at >= 0 or x.stall_until > t:
                        continue
                    gapn = sc - so - x.length / 2  # its nose to where the paths meet
                    if gapn < 0.3 or gapn > 12.0:
                        continue  # already in our path (the body check handles it) / nowhere near
                    dz = at + s0  # our front bumper to the shared space
                    if dz < -1.0:
                        continue  # we are past it
                    if at > 2.0 and not veh.runner and not yielding:
                        if veh.yield_for == x.id:
                            yielding = t < veh.yield_until
                        elif t > veh.yield_cool and veh.v * veh.v / (2.0 * veh.bcomf) < at - 2.0:
                            waited = (t - x.stopped_since) if x.stopped_since >= 0 else 0.0
                            u = ((veh.id * 2654435761 + x.id * 40503) & 0xFFFF) / 65536.0
                            if u < 0.3 + waited / 20.0 and not self._queued(x):
                                veh.yield_for, veh.yield_until, veh.yield_cool = x.id, t + 12.0, t + 30.0
                                yielding = True
                    if gapn < 2.5 and dz > 0.0:
                        # passing close in front of its nose: slowly enough to stop if it moves
                        vp = 4.0 + 2.0 * gapn
                        if veh.v > vp:
                            lim = min(lim, (vp * vp - veh.v * veh.v) / (2.0 * max(dz, 1.0)))
        if yielding:
            veh.flags.add("yielding")
            lim = min(lim, idm_accel(veh.v, veh.v0, max(at - 1.0, 0.0), veh.v, veh.amax, veh.bcomf, 0.5, veh.T))
        elif veh.yield_for >= 0:
            veh.yield_for = -1
            veh.flags.discard("yielding")
        return lim

    def _queued(self, x: Vehicle) -> bool:
        """Standing behind another standing vehicle (held up by a queue, not waiting for a gap)."""
        lead = self.lane_leader(x.lane.id, x.s, x, 20.0)
        return lead is not None and lead[1].v < 1.0 and lead[0] - x.s - (lead[1].length + x.length) / 2 < 8.0

    def _npc_lead(self, veh: Vehicle):
        """What is physically in the way along this vehicle's path: (gap, speed along, object) and the
        sampled path (x, y, heading, arc length)."""
        L = max(30.0, veh.v * 4.0 + 15.0)
        px, py, ph, ps = self.path_ahead(veh, L)
        gap, lv, obj = self.corridor_obstacle(veh, px, py, ph, ps)
        if gap is not None and gap < 0.5 and self._clears(veh, obj):
            # standing beside us, and our own body, driven on along our path, passes it: not in our way
            veh.squeeze_t = self.t
            gap, lv, obj = self.corridor_obstacle(veh, px, py, ph, ps, skip=(obj.id,))
        if abs(veh.d) > 0.3:
            # mid lane change: the body is still (partly) in the old lane, which the target-lane path
            # misses — also check the track we're actually on, fading the offset out over the change
            rem = max(veh.lc_T - veh.lc_t, 0.5) if veh.lc_T > 0 else 1.0
            fade = np.clip(1.0 - ps / max(veh.v * rem + 4.0, 6.0), 0.0, 1.0)
            dd = veh.d * fade
            g2, lv2, o2 = self.corridor_obstacle(veh, px + dd * np.sin(ph), py - dd * np.cos(ph), ph, ps)
            if g2 is not None and (gap is None or self._asks_more(veh, g2, lv2, gap, lv)):
                gap, lv, obj = g2, lv2, o2
        half = veh.length / 2 - 1.0
        dh = _dheading(ph) if veh.length > 6.0 and len(ps) > 2 else None
        if dh is not None and float(np.abs(dh).max()) * half * half >= 0.3:
            # a bus / truck cuts inside the curve (its body lies on the chord between its axles): whatever
            # stands on the inside of the turn ahead is in its way too (a near-straight path has no inside)
            k = np.append(dh / np.maximum(np.diff(ps), 0.5), 0.0)
            sag = np.clip(0.5 * half * half * k, -2.0, 2.0)  # + = towards the left
            if float(np.abs(sag).max()) > 0.3:
                g3, lv3, o3 = self._sweep_obstacle(veh, px - sag * np.sin(ph), py + sag * np.cos(ph), ph, ps)
                if g3 is not None and (gap is None or g3 < gap):
                    gap, lv, obj = g3, lv3, o3
                    self._ask_room(veh, o3)
                # ...and whoever is alongside its front half on that side (a cyclist on the inside of the
                # turn): the body sweeps over that spot as it goes round — look down the flank as well
                qx, qy, qh, qs = self.path_ahead(veh, half + 6.0, from_front=False)
                if len(qs) > 2:
                    k2 = np.append(_dheading(qh) / np.maximum(np.diff(qs), 0.5), 0.0)
                    sg2 = np.clip(0.5 * half * half * k2, -2.0, 2.0)
                    if float(np.abs(sg2).max()) > 0.3:
                        g4, lv4, o4 = self._sweep_obstacle(veh, qx - sg2 * np.sin(qh), qy + sg2 * np.cos(qh), qh, qs)
                        if g4 is not None and g4 < veh.length / 2 and (gap is None or gap > 0.0):
                            gap, lv, obj = 0.0, lv4, o4
                            self._ask_room(veh, o4)
        if veh.length > 6.0:
            g6, o6 = self._standing_in_sweep(veh)
            if g6 is not None and (gap is None or g6 < gap):
                gap, lv, obj = g6, 0.0, o6
        if veh.length <= 6.0:
            g5, o5 = self._behind_long_turner(veh, px, py, ph, ps)
            if g5 is not None and (gap is None or g5 < gap):
                gap, lv, obj = g5, o5.v, o5
        return gap, lv, obj, px, py, ph, ps

    BACK_V, BACK_MAX = 0.6, 3.0  # m/s and metres a driver backs up to let a bus / truck round a corner

    def _backs_for(self, veh: Vehicle) -> bool:
        """A bus or truck has stopped part-way round a corner because our nose, at the line of the street
        it is turning into, is where its body has to pass — and we are waiting for it to go. Nobody can
        move forward. Drivers sort that out by backing up a car length's worth, and so does this one:
        slowly, by at most BACK_MAX, and only with room behind. (Charlotte, rush hour in the rain, seed
        9201: once the truck no longer swept over the other truck's nose, the two stood face to face.)
        True while it is backing."""
        t = self.t
        ask = self._back_asks.get(veh.id)
        if ask is not None and t - ask[1] < 0.5 and not veh.is_ego and not veh.scripted \
                and veh.backed < self.BACK_MAX + 2.0 and not turn_path(veh.lane):
            # the one in front of us is backing up for a bus / truck and we are close behind it: we back
            # up too (designed city, merge, 9304: the car in a bus's swing could not, with one 1.8 m
            # behind it, and three queues stood there a minute and more)
            return self._back_step(veh)
        o = self.vehicles.get(veh.held_id)
        if o is None or o.length <= 6.0 or veh.is_ego or veh.scripted or veh.backed >= self.BACK_MAX:
            return False
        if turn_path(veh.lane) or not turn_path(o.lane):
            return False
        if veh.backed == 0.0:  # to start: both have stood, and it is us it waits for
            if o.held_id != veh.id or o.v > 0.3 or veh.stopped_since < 0 or t - veh.stopped_since < 2.0 \
                    or o.stopped_since < 0 or t - o.stopped_since < 2.0:
                return False
        elif o.v > 1.0 or self._sweep_hit(o, veh, 0.5) is None:
            return False  # ...then on until its body clears us with room to spare (it creeps as we go)
        return self._back_step(veh)

    def _back_step(self, veh: Vehicle) -> bool:
        """One tick of backing up slowly, if there is room behind; if somebody is close behind, they are
        asked to back up too (they do, next tick, if they have room)."""
        step = self.BACK_V * DT
        tail = veh.s - veh.length / 2
        if tail - step < 0.5:
            return False  # (the start of our lane: not backing out into the junction behind)
        for so, f in self._occ.get(veh.lane.id, ()):
            if f is not veh and so < veh.s and tail - (so + f.length / 2) < 2.0:
                if f.v < 0.3:
                    if len(self._back_asks) > 500:
                        self._back_asks = {k: a for k, a in self._back_asks.items() if self.t - a[1] < 1.0}
                    self._back_asks[f.id] = (veh.id, self.t)
                return False  # somebody close behind
        veh.s -= step
        veh.backed += step
        veh.update_pose(self.map.lanes)
        return True

    def _standing_in_sweep(self, veh: Vehicle):
        """A bus or truck about to go round a corner, or going round it: is anything standing where its
        body will pass? The corridor ahead of its front bumper (and the sag drawn in from it) sees what is
        in front; the body cuts the corner along its flank, behind the bumper. Charlotte, rush hour in the
        rain, seed 9201: a truck turning left swept its side over the nose of a truck waiting at the stop
        line of the street it turned into — the exact sweep said 'in the way' all along, but nothing asked
        it, because the corridor had not picked that truck out. Everything standing near the turn is put
        to the exact sweep (_sweep_hit). -> (metres it can go on, what stands there) or (None, None)."""
        lanes = self.map.lanes
        ln = veh.lane
        if turn_path(ln):
            conn = ln
        elif veh.route and ln.length - veh.s - veh.length / 2 < 20.0 and turn_path(lanes[veh.route[0]]):
            conn = lanes[veh.route[0]]
        else:
            return None, None
        if conn.movement not in ("left", "right") or len(self.A_x) == 0:
            return None, None
        R = veh.length + 25.0
        c, sn = math.cos(veh.h), math.sin(veh.h)
        dx, dy = self.A_x - veh.x, self.A_y - veh.y
        near = (dx * dx + dy * dy < R * R) & (self.A_v < 0.3) & (self.A_id != veh.id) & ~self.A_ped \
            & (dx * c + dy * sn > 0.0)  # (ahead of our middle: the queue behind is not in our way)
        best, who = None, None
        for i in np.nonzero(near)[0]:
            o = self.objs[i]
            if not isinstance(o, Vehicle) or o.lane is ln or self.levels_apart(veh, o):
                continue  # (one standing in our own lane ahead is the corridor's to see)
            a = self._sweep_hit(veh, o, 0.3)
            if a is not None and (best is None or a < best):
                best, who = a, o
        if best is None:
            return None, None
        return max(best - 0.5, 0.0), who

    def _twin_turns(self, conn):
        """Turn paths that run side by side with `conn` through the junction: the other lane of a double
        left (or right) — from the lane beside ours into the lane beside our exit."""
        sib = self._twin_cache.get(conn.id)
        if sib is None:
            lanes = self.map.lanes
            sib = []
            if conn.movement in ("left", "right") and conn.predecessors and conn.successors:
                inl, outl = lanes[conn.predecessors[0]], lanes[conn.successors[0]]
                for nb in (inl.left, inl.right):
                    for cid in (lanes[nb].successors if nb in lanes else ()):
                        c = lanes[cid]
                        if c.movement == conn.movement and c.successors and c.successors[0] in (outl.left, outl.right):
                            sib.append(cid)
            self._twin_cache[conn.id] = sib
        return sib

    def _behind_long_turner(self, veh: Vehicle, px, py, ph, ps):
        """A bus or truck going round the other lane of a double turn: its body lies on the chord between
        its axles and cuts in towards the inside lane, more the further round it gets. Drivers do not draw
        level with it there — they let it round and follow its tail. (Designed city, rush hour in the rain,
        seed 9303: a car caught up a truck in a double left and stopped beside it 40 cm from its flank; the
        car could not go on without its tail swinging into the truck, the truck could not go on without
        its body sweeping over the car, and both stood there for the rest of the run, the junction filling
        up behind them.) -> (gap to keep behind its tail along our path, the vehicle) or (None, None)."""
        lanes = self.map.lanes
        ln = veh.lane
        if turn_path(ln):
            conn = ln
        elif veh.route and ln.length - veh.s - veh.length / 2 < 25.0 and turn_path(lanes[veh.route[0]]):
            conn = lanes[veh.route[0]]
        else:
            return None, None
        sibs = self._twin_turns(conn)
        if not sibs or len(px) < 2:
            return None, None
        c0, s0 = math.cos(ph[0]), math.sin(ph[0])
        best, who = None, None
        for cid in sibs:
            for lid in (cid, lanes[cid].successors[0]):
                for so, o in self._occ.get(lid, ()):
                    if o.length <= 6.0 or o is veh or (lid != cid and so - o.length / 2 > 0.0):
                        continue  # (on the exit lane: only while its tail is still in the turn)
                    rx, ry = o.x - math.cos(o.h) * o.length / 2, o.y - math.sin(o.h) * o.length / 2
                    if (rx - px[0]) * c0 + (ry - py[0]) * s0 <= 0.0:
                        continue  # its tail is level with our nose or behind it: it is the one to wait (_in_sweep)
                    d2 = (px - rx) ** 2 + (py - ry) ** 2
                    j = int(np.argmin(d2))
                    if d2[j] > 4.5 ** 2:
                        continue
                    g = max(float(ps[j]), 0.0)
                    if best is None or g < best:
                        best, who = g, o
        return best, who

    SQUEEZE_V = 2.5  # m/s past something standing that we clear by less than the room we normally keep

    def _clears(self, veh: Vehicle, o, pad=0.1) -> bool:
        """Something stands right at the edge of our path — a truck that stopped part-way round a left
        turn, 20 cm from a car turning right at the same corner. The room we normally keep says it is in
        the way, and we stand; the truck cannot move without its body sweeping over us, so it stands too,
        for good (designed city, rush hour, 9102). A driver there looks at what is really there: the thing
        is not moving, and the car's own body, driven on along its path, clears it. Then it edges away
        (SQUEEZE_V). Tried pose by pose: where the body WOULD touch (a car beside a truck in a double turn,
        its tail swinging into the truck's flank) it stays put — see _behind_long_turner for that one."""
        if not isinstance(o, Vehicle) or veh.length > 6.0 or o.v > 0.3 or veh.v > self.SQUEEZE_V + 0.5:
            return False
        if o.stopped_since < 0 or self.t - o.stopped_since < 1.0:
            return False  # (only just stopped: it may be about to go again)
        qx, qy, qh, qs = self.path_ahead(veh, o.length + veh.length + 2.0, step=0.25, from_front=False)
        if len(qs) < 3:
            return False
        box = (o.x, o.y, o.h, o.length, o.width)
        return not any(obb_overlap((float(x), float(y), float(h), veh.length + 2 * pad, veh.width + 2 * pad), box)
                       for x, y, h in zip(qx, qy, qh))

    @staticmethod
    def _asks_more(veh: Vehicle, g1, v1, g2, v2) -> bool:
        """Half-way through a lane change there are two things ahead: one on the track we are still on,
        one on the path into the lane we are taking. Which one do we drive by? Not simply the nearer: a
        car keeping our pace 15 m ahead in the lane we are leaving asks nothing of us, a car broken down
        50 m ahead in the lane we are entering asks for the brakes now (a truck drove into one at 12 m/s
        watching the first). The one that asks for more."""
        a1 = idm_accel(veh.v, veh.v0, g1, veh.v - v1, veh.amax, veh.bcomf, veh.s0, veh.T)
        a2 = idm_accel(veh.v, veh.v0, g2, veh.v - v2, veh.amax, veh.bcomf, veh.s0, veh.T)
        return a1 < a2

    def _sweep_obstacle(self, veh: Vehicle, sx, sy, ph, ps):
        """Nearest thing in the way of a long vehicle's body on the inside of the turn: the corridor there
        (the path moved in by the full sag) is drawn generously, so whatever it finds *standing* is tried
        against the body's real sweep, and passed over if the body clears it."""
        skip = []
        for _ in range(4):
            g, lv, o = self.corridor_obstacle(veh, sx, sy, ph, ps, predict=False, skip=skip)
            if g is None or self._in_sweep(veh, o):
                return g, lv, o
            skip.append(o.id)
        return None, None, None

    def _in_sweep(self, veh: Vehicle, o, pad=0.3) -> bool:
        """Is `o`, where it stands, really in the way of this long vehicle's body as it goes round? The
        body lies on the chord between its axles (Vehicle.update_pose): it is moved along the path ahead,
        pose by pose, against the thing's own outline. Anything that is moving counts as in the way."""
        if getattr(o, "v", 0.0) > 0.3:
            return True
        return self._sweep_hit(veh, o, pad) is not None

    def _sweep_hit(self, veh: Vehicle, o, pad=0.3):
        """How far this long vehicle's centre can go on along its path before its body (on the chord
        between its axles) touches `o` where `o` stands: metres, or None if the body clears it."""
        half = veh.length / 2 - 1.0
        dist = math.hypot(o.x - veh.x, o.y - veh.y)
        qx, qy, _, qs = self.path_ahead(veh, min(1.6 * dist + veh.length + 6.0, 90.0), step=0.5, from_front=False)
        if len(qs) < 3:
            return 0.0
        # the path under the rear half of the body as well (the lane it came off)
        back = np.arange(-half, 0.0, 0.5)
        lanes = self.map.lanes
        bp = [veh._lane_pt(veh.s + b, lanes) for b in back]
        ux = np.concatenate(([q[0] for q in bp], qx))
        uy = np.concatenate(([q[1] for q in bp], qy))
        us = np.concatenate((back, qs))
        box = (o.x, o.y, o.h, o.length, o.width)
        reach2 = (veh.length / 2 + max(o.length, o.width) / 2 + pad + 1.0) ** 2
        L_, W_ = veh.length + 2 * pad, veh.width + 2 * pad
        for a in np.arange(0.0, float(us[-1]) - half, 0.5):
            xr, yr = np.interp(a - half, us, ux), np.interp(a - half, us, uy)
            xf, yf = np.interp(a + half, us, ux), np.interp(a + half, us, uy)
            x, y = 0.5 * (xr + xf), 0.5 * (yr + yf)
            if (x - o.x) ** 2 + (y - o.y) ** 2 > reach2:
                continue
            if obb_overlap((x, y, math.atan2(yf - yr, xf - xr), L_, W_), box):
                return float(a)
        return None

    ROOM_HOLD_S = 12.0  # s someone keeps back from a bus / truck that last had them in the way of its body

    def _ask_room(self, veh: Vehicle, o):
        """The body of a turning bus / truck is about to pass over the spot where `o` is. Someone in the
        road it waits for, as it must. Someone on the pavement steps back from the kerb and lets it
        round (_gives_room) — people at a corner do not stand their ground against the flank of a bus,
        and the driver, already part-way round, cannot give them the corner back."""
        if isinstance(o, Ped) and o.crosswalk is None and o.crashed_at < 0 \
                and "jaywalk" not in o.flags and "in_road" not in o.flags:
            o.room_for, o.room_t = veh.id, self.t

    def _gives_room(self, p: Ped, dt) -> bool:
        """Someone on the pavement whom a turning bus / truck found where its body is about to pass
        (_ask_room): they step back, straight away from the path it is taking, and keep back until it has
        gone by. True while they do."""
        t = self.t
        veh = self.vehicles.get(p.room_for)
        if veh is None or veh.crashed_at >= 0 or t - p.room_t > self.ROOM_HOLD_S:
            p.room_for = -1
            return False
        if (p.x - veh.x) * math.cos(veh.h) + (p.y - veh.y) * math.sin(veh.h) < -(veh.length / 2 + 0.5):
            p.room_for = -1  # it has gone by
            return False
        p.v = p.vx = p.vy = 0.0
        p.waiting = "room"
        if t - p.room_t > 0.5:
            return True  # clear of it: wait here until it is past
        qx, qy, _, _ = self.path_ahead(veh, veh.length / 2 + 14.0, step=1.0, from_front=False)
        j = int(np.argmin((qx - p.x) ** 2 + (qy - p.y) ** 2))
        dx, dy = p.x - float(qx[j]), p.y - float(qy[j])
        d = math.hypot(dx, dy)
        if d < 1e-3:
            return True
        step = p.speed * dt
        nx, ny = p.x + dx / d * step, p.y + dy / d * step
        if self._steps_into_road(p.x, p.y, nx, ny):
            return True  # nowhere to go but the road: stand
        p.x, p.y = nx, ny
        p.v = p.speed
        p.vx, p.vy = p.speed * dx / d, p.speed * dy / d
        return True

    def _steps_into_road(self, x0, y0, x1, y1, pad=0.3) -> bool:
        """Would the step x0,y0 -> x1,y1 put someone on a traffic lane, or further onto one?"""
        ln, _ = self.map.nearest_lane(x1, y1, kinds=("drive", "ramp", "connector", "bike"))
        if ln is None:
            return False
        lat1 = abs(ln.poly.project(x1, y1)[1])
        return lat1 < ln.width / 2 + pad and lat1 <= abs(ln.poly.project(x0, y0)[1])

    def _through_conflict(self, veh: Vehicle, conn, at):
        """Turning gives way to through traffic that runs alongside on the same green or the same main
        road and whose path the turn crosses or joins (a cyclist going straight on in the bike lane, a car
        in the next lane): distance ahead of the front bumper to hold at, or None. `at` = front bumper to
        the start of the turn path (negative once on it). Permissive lefts and signed approaches have their
        own rules (left_must_wait, give_way)."""
        if conn.movement not in ("right", "left") or conn.control is not None:
            return None
        if conn.phase and conn.phase.endswith("_left"):
            return None
        confs = self.conflicts(conn.id)
        if not confs:
            return None
        lanes = self.map.lanes
        occ = self._occ
        t = self.t
        vmax = max(min(conn.speed_limit, 9.0), 4.0)
        hold = None
        for s0, s1, cid, sc in confs:
            c = lanes[cid]
            if c.movement != "straight" or c.signal != conn.signal or at + s0 < 0.5:
                continue  # (nose already in the shared space: clear it)
            if hold is not None and at + s0 - 1.0 >= hold:
                continue
            cands = []
            for so, o in occ.get(cid, ()):
                d = sc - so - o.length / 2
                if o is veh or d < -(o.length + 1.5):
                    continue
                if o.v < 0.3 and o.stopped_since >= 0 and t - o.stopped_since > 2.0 and d > 3.0:
                    continue  # standing well short of our path, waiting for something else
                cands.append((d, o))
            red = None
            for pid in c.predecessors:
                lst = occ.get(pid)
                if not lst:
                    continue
                pl = lanes[pid].length
                for so, o in lst:
                    d_line = pl - so - o.length / 2
                    if o is veh or d_line + sc > 60.0 or (o.route and o.route[0] != cid):
                        continue
                    if o.v < 1.0 and d_line > 6.0:
                        continue  # queued back from the junction
                    if red is None:
                        red = c.signal is not None and self.signal_color(c) == "R"
                    if red:
                        break
                    cands.append((d_line + sc, o))
            if not cands:
                continue
            my_in = self.clear_time(veh, at + s0 - 0.5, vmax)
            my_out = self.clear_time(veh, at + s1 + veh.length + 1.0, vmax)
            for d, o in cands:
                vo = max(o.v, 1.0)
                if max(d, 0.0) / vo < my_out + 1.0 and (d + o.length + 2.0) / vo > my_in - 0.5:
                    hold = at + s0 - 1.0
                    break
        return hold

    def _path_taken(self, veh: Vehicle, conn, at):
        """A vehicle on a turn path that crosses ours already has its nose in the space the two paths
        share (or is rolling into it) and will not be out of it by the time we get there: hold short of
        that space instead of driving up against its side — whoever has the right of way (a car that
        started its turn and then had to wait for people on the crossing; the cyclist coming up beside it
        waits behind its nose, not wedged against its door). Judged from where it is and how fast it moves.
        `at` = our front bumper to the start of `conn` (negative once on it). Returns the distance ahead
        of the front bumper to hold at, or None."""
        confs = self.conflicts(conn.id)
        if not confs:
            return None
        occ = self._occ
        lanes = self.map.lanes
        rev = self.__dict__.setdefault("_cf_rev", {})
        hold = None
        mine = None
        for s0, s1, cid, sc in confs:
            lst = occ.get(cid)
            if not lst:
                continue
            dz = at + s0
            if dz < 0.5 or (hold is not None and dz - 1.0 >= hold):
                continue  # our nose is in it already: get clear (the body check covers the rest)
            key = (conn.id, cid)
            r = rev.get(key)
            if r is None:
                if mine is None:
                    mine = set(conn.successors)
                r = False  # paths that join (one exit lane) follow each other: _merge_leader
                if not (mine & set(lanes[cid].successors)):
                    for q0, q1, qid, _ in self.conflicts(cid):
                        if qid == conn.id:
                            r = (q0, q1)
                            break
                rev[key] = r
            if r is False:
                continue
            t_me = dz / max(veh.v, 1.0)
            for so, x in lst:
                if x is veh:
                    continue
                tail = so - x.length / 2
                if tail > r[1]:
                    continue  # through it
                vx = x.v
                if so + x.length / 2 + (2.0 * vx if vx > 0.5 else 0.0) < r[0] + 0.5:
                    continue  # not in it, and not about to be
                if vx > 0.5 and (r[1] - tail) / vx + 0.5 < t_me:
                    continue  # gone before we arrive
                hold = dz - 1.0
                break
        return hold

    def _lane_end_courtesy(self, veh: Vehicle) -> float:
        """Letting in a vehicle whose lane ends beside ours (an on-ramp lane, a lane drop): when it is a
        little ahead and not faster, many drivers ease off and leave it a gap — more of them the longer it
        has been stuck at the end of its lane. Returns an acceleration limit (inf = none)."""
        lanes = self.map.lanes
        occ = self._occ
        ln = veh.lane
        lim = math.inf
        for nb_id in (ln.left, ln.right):
            lst = occ.get(nb_id) if nb_id else None
            if not lst:
                continue
            nb = lanes[nb_id]
            if nb.successors:
                continue
            k = ln.length / max(nb.length, 1e-6)
            for so, o in lst:
                if nb.length - so > max(80.0, 4.0 * o.v) or o.v > veh.v + 1.0 or o.in_lane_change:
                    continue
                if veh.v > 12.0 or veh.v - o.v > 6.0:
                    continue  # at speed nobody brakes for it (they move over: see _npc_lane_change)
                g = so * k - veh.s - (o.length + veh.length) / 2
                if g < 2.0 or g > max(40.0, veh.v * 4.0):
                    continue  # level with us or behind (it falls in behind us), or far ahead
                waited = (self.t - o.stopped_since) if o.stopped_since >= 0 else 0.0
                u = ((veh.id * 2654435761 + o.id * 40503) & 0xFFFF) / 65536.0
                if u > 0.4 + waited / 15.0:
                    continue
                am = idm_accel(veh.v, veh.v0, g, veh.v - o.v, veh.amax, veh.bcomf, veh.s0, veh.T * 0.6)
                if am > -2.5:  # only when it can be done gently: nobody stands on the brakes for this
                    lim = min(lim, am)
        return lim

    def _trait(self, veh, salt: int) -> float:
        """A fixed number in [0, 1) for this driver and run (one per `salt`): a personal trait."""
        h = ((veh.id * 2654435761) ^ (self.seed * 40503 + salt * 0x9E3779B1)) & 0xFFFFFFFF
        return (((h ^ (h >> 15)) * 2246822519) >> 9 & 0xFFFF) / 65536.0

    def _weather_habits(self, veh):
        """Set this driver's speed and headway for the weather as it is now (undoing what was applied
        for the weather before). Whether a driver takes any notice of the weather is a fixed trait."""
        cur = self.weather.cur
        fv, fT = human_adapt(None, cur, oblivious=self._trait(veh, 5) < 0.18)
        veh.v0 *= fv / veh.wx_fv
        veh.T *= fT / veh.wx_fT
        veh.wx_fv, veh.wx_fT, veh.wx_bad = fv, fT, badness(cur)

    def _weather_readapt(self):
        """Drivers already on the road change their habits when the weather does (a few each second, not
        all at once): the rain that starts mid-drive slows down the cars that were there before it."""
        bad = badness(self.weather.cur)
        k = self.tick // 20
        for veh in self.vehicles.values():
            if (veh.id + k) % 4 == 0 and not veh.is_ego and not veh.scripted and veh.kind != "bike" \
                    and abs(bad - veh.wx_bad) > 0.08 and "real" not in veh.flags:
                self._weather_habits(veh)

    def _attend(self, veh, gap, lv, obj):
        """A driver does not watch the vehicle ahead continuously. Its picture of the leader (gap, speed)
        is taken in afresh every `react` seconds; in between it acts on that picture, carried forward by
        its own motion at the leader's speed as last seen — so a leader that brakes is answered late.
        What nobody misses is taken in at once: a different vehicle ahead, one very close, one being
        closed on fast. Returns the (gap, leader speed) the driver acts on."""
        if gap is None or obj is None or veh.react <= 0.0:
            veh.seen_lead = None
            return gap, lv
        t = self.t
        sl = veh.seen_lead
        dv = veh.v - lv
        if sl is None or sl[1] != obj.id or t - sl[0] >= veh.react or gap < 4.0 or (dv > 0.0 and gap < 1.5 * dv):
            veh.seen_lead = [t, obj.id, gap, lv, t]
            return gap, lv
        g = sl[2] - (veh.v - sl[3]) * (t - sl[4])
        sl[2], sl[4] = g, t
        return max(g, 0.1), sl[3]

    def _courtesy(self, veh) -> float:
        """How much notice this driver takes of others wanting in: 0 (always makes room) .. 1 (never).
        A fixed trait of the driver, drawn from the run's seed."""
        return self._trait(veh, 1)

    def _signal_courtesy(self, veh: Vehicle) -> float:
        """How drivers treat a neighbour's turn signal — any vehicle's, judged only from what can be seen
        of it (its lamp, where it is, whether it is drifting over). A vehicle that has begun to move into
        our lane ahead of us is our leader from that moment: nobody accelerates into it. One still in the
        next lane, level with us or just ahead, whose indicator towards our lane has been on for a moment:
        some drivers ease off and open a gap for it, most at least do not close the gap, a few take no
        notice (a fixed trait per driver, see _courtesy); patience with one that does not use the room
        runs out after a few seconds. Returns an acceleration limit (inf = none)."""
        ln = veh.lane
        occ = self._occ
        lim = math.inf
        hl = veh.length / 2
        lst = occ.get(ln.id)
        if lst is not None and len(lst) > 1:
            for so, o in lst:
                if so <= veh.s or abs(o.d) < 1.0 or not (o.d * o.d_dot < 0.0 or o.in_lane_change):
                    continue  # behind us / in the lane already (a body in our path: _npc_lead) / not coming over
                # (one that has started over and is standing there half out of its old lane is coming too)
                g = so - veh.s - o.length / 2 - hl
                if g > max(30.0, 3.0 * veh.v):
                    continue
                dv = veh.v - o.v
                am = idm_accel(veh.v, veh.v0, max(g, 0.5), dv, veh.amax, veh.bcomf, veh.s0, veh.T * 0.5)
                # ease off; brake only as hard as closing in on it demands (leaving room was its job)
                lim = min(lim, max(am, -min(6.0, 1.0 + max(dv, 0.0) ** 2 / (2.0 * max(g, 1.0)))))
        if not (ln.left or ln.right) or veh.cutin or veh.runner == "reckless" or turn_path(ln):
            return lim
        c = self._courtesy(veh)
        if c >= 0.85:
            return lim  # the few who take no notice
        lanes = self.map.lanes
        t = self.t
        for nb_id, want in ((ln.left, "right"), (ln.right, "left")):
            lst = occ.get(nb_id) if nb_id else None
            if not lst:
                continue
            nb = lanes[nb_id]
            k = ln.length / max(nb.length, 1e-6)
            for so, o in lst:
                if o.blinker != want or t - o.blink_t < 0.6:
                    continue
                rel = so * k - veh.s
                if rel <= 0.0:
                    continue  # level with our rear half or behind: it falls in behind us
                g = rel - o.length / 2 - hl
                if g > max(15.0, 2.0 * veh.v) or o.v > veh.v + 3.0:
                    continue  # well ahead, or pulling away: it needs nothing from us
                if nb.length - so < max(35.0, 3.5 * o.v) and any(lanes[i].movement == want for i in nb.successors):
                    continue  # signalling the turn its own lane makes at the junction, not for our lane
                if veh.sig_for != o.id or t > veh.sig_until + 30.0:
                    veh.sig_for, veh.sig_until = o.id, t + 8.0
                elif t > veh.sig_until:
                    continue  # it had its chance
                if c < 0.35:
                    am = idm_accel(veh.v, veh.v0, max(g, 0.5), veh.v - o.v, veh.amax, veh.bcomf, veh.s0, veh.T * 0.5)
                    lim = min(lim, max(am, -2.0))
                else:
                    lim = min(lim, 0.0)
        return lim

    def _cw_geom(self, cid):
        """A crosswalk's painted area as half-planes (edge normals, offsets) plus centre and radius."""
        g = self._cw_geo.get(cid)
        if g is None:
            P = np.asarray(self._cw_by_id[cid].poly, float)
            Q = np.roll(P, -1, axis=0)
            area2 = float(np.sum(P[:, 0] * Q[:, 1] - Q[:, 0] * P[:, 1]))
            sgn = 1.0 if area2 >= 0 else -1.0
            N = np.column_stack([(Q[:, 1] - P[:, 1]) * sgn, -(Q[:, 0] - P[:, 0]) * sgn])  # outward normals
            b = N[:, 0] * P[:, 0] + N[:, 1] * P[:, 1]
            c = P.mean(axis=0)
            g = self._cw_geo[cid] = (N, b, float(c[0]), float(c[1]), float(np.hypot(*(P - c).T).max()))
        return g

    def _cw_for_lane(self, ln):
        """Crosswalks a vehicle on this lane can have within its look-ahead (map geometry, cached)."""
        seen = {}
        by_id = self._cw_by_id
        near = self.map.crosswalks_near
        for q in np.linspace(0.0, ln.length, max(2, int(ln.length // 40.0) + 2)):
            x, y, _ = ln.poly.at(float(q))
            for cw in near(float(x), float(y), 110.0):
                if cw.id in by_id:
                    seen[cw.id] = True
        out = self._cw_lane[ln.id] = tuple(seen)
        return out

    def _yield_peds(self, veh: Vehicle, px, py, ph, ps) -> float:
        """Give way to people on the crosswalks this path crosses: stop short of a crossing someone is on
        or about to be on our side of; once on it (or beside it), never move past a person on it who is
        within arm's reach of our side — standing or walking. Returns an acceleration limit."""
        lim = math.inf
        cand = self._cw_lane.get(veh.lane.id)
        if cand is None:
            cand = self._cw_for_lane(veh.lane)
        if not cand:
            return lim
        on = self._peds_on_cw
        m = 0
        for cid in cand:
            peds = on.get(cid)
            if not peds:
                continue
            if m == 0:
                m = min(len(px), 25)
                reach = float(ps[m - 1]) + 3.0
                x0, y0 = float(px[0]), float(py[0])
                hw = veh.width / 2
            N, b, gx, gy, gr = self._cw_geo.get(cid) or self._cw_geom(cid)
            if (gx - x0) ** 2 + (gy - y0) ** 2 >= (reach + gr) ** 2:
                continue
            # path points inside the painted crossing itself (not its bounding box)
            ins = ((px[:m, None] * N[None, :, 0] + py[:m, None] * N[None, :, 1]) <= b[None, :]).all(axis=1)
            if ins.any():
                k = int(np.argmax(ins))
                if ps[k] >= 0.5:  # not on it yet
                    cx, cy = px[k], py[k]
                    if any(math.hypot(p.x - cx, p.y - cy) < 6.0 or
                           math.hypot(p.x + p.vx * 2.0 - cx, p.y + p.vy * 2.0 - cy) < 4.0 for p in peds):
                        lim = min(lim, idm_accel(veh.v, veh.v0, max(ps[k] - 1.0, 0.0), veh.v, veh.amax, veh.bcomf,
                                                 0.5, veh.T))
                        continue
            for p in peds:
                jj = int(np.argmin((px[:m] - p.x) ** 2 + (py[:m] - p.y) ** 2))
                dx, dy = p.x - px[jj], p.y - py[jj]
                c_, s_ = math.cos(ph[jj]), math.sin(ph[jj])
                la = -dx * s_ + dy * c_
                arc = ps[jj] + dx * c_ + dy * s_
                if arc < -0.3 or arc > 8.0 or abs(la) > hw + 1.2:
                    continue
                if abs(la) > hw + 0.5 and (-p.vx * s_ + p.vy * c_) * (1.0 if la > 0 else -1.0) > 0.3:
                    continue  # walking away from our path
                lim = min(lim, idm_accel(veh.v, veh.v0, max(arc - 1.5, 0.0), veh.v, veh.amax, veh.bcomf, 0.5, veh.T))
        return lim

    RELAX_S = 12.0  # how long it takes a driver to re-open the headway after someone moved in ahead

    def _npc_decide(self, veh: Vehicle):
        lanes = self.map.lanes
        self._ensure_route(veh, ahead=max(30.0, veh.v * 4.0 + 15.0))
        t = self.t
        if veh.crashed_at >= 0:
            veh.a_cmd = -8.0
            return
        if veh.stall_until > t:
            veh.a_cmd = -3.5 if veh.v > 0.1 else 0.0
            veh.flags.add("stalled")
            return
        veh.flags.discard("stalled")
        if veh.lc_T > 0.0 and veh.lc_dir is not None:
            self._lc_look_again(veh)
        gap, lv, obj, px, py, ph, ps = self._npc_lead(veh)
        veh.held_id = obj.id if obj is not None and gap is not None and gap < 3.0 else -1
        if veh.v > 0.5:
            veh.backed = 0.0
        elif veh.v < 0.1 and self._backs_for(veh):
            veh.a_cmd = 0.0
            return
        gap, lv = self._attend(veh, gap, lv, obj)
        T = veh.T
        if obj is not None and t - getattr(obj, "lc_last", -1e9) < self.RELAX_S:
            # whoever is ahead has just moved into this lane: drivers put up with the short gap and open
            # it again over the next seconds — they do not stand on the brakes to get their headway back
            T *= 0.4 + 0.6 * max(t - obj.lc_last, 0.0) / self.RELAX_S
        a = idm_accel(veh.v, veh.v0, gap, (veh.v - lv) if gap is not None else 0.0,
                      veh.amax, veh.bcomf, veh.s0, T)
        if veh.lc_T > 0.0 or veh.lc_yaw != 0.0:
            a = min(a, self._leaving_lane_limit(veh))
        if veh.squeeze_t == t:
            a = min(a, 1.5 * (self.SQUEEZE_V - veh.v))  # edging past something that stands beside us
        # traffic signal / dead end ahead
        dist_end = veh.lane.length - veh.s - veh.length / 2
        box = None  # (turn path, front bumper to its start) of the junction we are at or in
        if veh.route:
            conn = lanes[veh.route[0]]
            hold = False
            if conn.signal is not None and dist_end < 80.0:
                col = self.signal_color(conn)
                if col == "R":
                    if veh.runner == "reckless":
                        hold = False
                    elif veh.runner == "late" and self.red_elapsed(conn) < 2.0:
                        hold = False
                    else:
                        hold = True
                elif col == "Y" and veh.runner == "":
                    hold = veh.v * veh.v / (2 * 3.5) < dist_end - 1.0
                elif col == "FY":
                    # flashing yellow arrow: yield — go only with a clear gap in oncoming traffic
                    hold = veh.runner != "reckless" and self.left_must_wait(veh, conn, dist_end)
                if veh.runner and dist_end < 30 and col == "R":
                    veh.flags.add("runner")
            elif conn.signal is None and conn.control is not None and dist_end < 70.0:
                # stop / yield sign (or a left off the main street): hold at the line until it is our turn
                hold = self.give_way(veh, conn, dist_end) and (dist_end > 0.3 or veh.v < 2.0)
            if turn_path(conn) and dist_end < 45.0:
                box = (conn, dist_end)
                if not hold and dist_end > 1.0:
                    # don't block the box: enter only when there is room beyond it
                    hold = self._exit_blocked(veh, conn)
            if hold:
                a = min(a, idm_accel(veh.v, veh.v0, max(dist_end - 1.0, 0.0), veh.v, veh.amax, veh.bcomf, 0.5, veh.T))
        elif dist_end < 60 and veh.lane.successors == [] and veh.lane.aux == "on":
            a = min(a, idm_accel(veh.v, veh.v0, max(dist_end - 1.0, 0.0), veh.v, veh.amax, veh.bcomf, 0.5, veh.T))
        ln = veh.lane
        if turn_path(ln):
            nose = veh.s + veh.length / 2
            box = (ln, -nose)
            if ln.signal is not None and ln.phase and ln.phase.endswith("_left") and veh.runner != "reckless":
                # permissive left, already in the junction: wait short of the oncoming lanes for a gap
                # (once the nose is in them, clear them)
                confs = self.left_conflicts(ln.id)
                if confs and nose < confs[0][0] - 0.5 and self.signal_color(ln) != "G" \
                        and self.left_must_wait(veh, ln, -nose):
                    a = min(a, idm_accel(veh.v, veh.v0, max(confs[0][0] - nose - 1.0, 0.0), veh.v,
                                         veh.amax, veh.bcomf, 0.5, veh.T))
            elif ln.signal is None and ln.control is not None and veh.runner != "reckless":
                # a long slip road under a yield / stop sign: the giving-way is done here, short of where
                # the paths meet (once the nose is in that space, clear it)
                confs = self.conflicts(ln.id)
                s0 = min(c[0] for c in confs) if confs else 0.0
                if s0 > self.GIVE_WAY_AT_LINE_M and 0.5 < s0 - nose < 45.0 and self.give_way(veh, ln, -nose, False):
                    a = min(a, idm_accel(veh.v, veh.v0, max(s0 - nose - 1.0, 0.0), veh.v, veh.amax, veh.bcomf, 0.5, veh.T))
        if box is not None:
            occ_ = self._occ
            busy = False
            for cf in self.conflicts(box[0].id):
                if occ_.get(cf[2]):
                    busy = True  # somebody is on a path that meets ours
                    break
            if busy:
                a = min(a, self._box_manners(veh, box[0], box[1]))
            elif veh.yield_for >= 0:
                veh.yield_for = -1
                veh.flags.discard("yielding")
            hd = self._through_conflict(veh, box[0], box[1])
            if hd is not None:
                a = min(a, idm_accel(veh.v, veh.v0, max(hd, 0.0), veh.v, veh.amax, veh.bcomf, 0.5, veh.T))
            hd = self._path_taken(veh, box[0], box[1]) if busy else None
            if hd is not None:
                a = min(a, max(idm_accel(veh.v, veh.v0, max(hd, 0.0), veh.v, veh.amax, veh.bcomf, 0.5, veh.T), -4.0))
        elif veh.yield_for >= 0:
            veh.yield_for = -1
            veh.flags.discard("yielding")
        if ln.left or ln.right:
            a = min(a, self._lane_end_courtesy(veh))
            if not ln.successors:
                a = min(a, self._lane_end_speed(veh))
        a = min(a, self._signal_courtesy(veh))
        # another lane / turn path joins ours ahead: fall in behind whoever is nearer the joining point
        ml = self._merge_leader(veh)
        if ml is not None:
            g, o, dm = ml
            am = idm_accel(veh.v, veh.v0, max(g, 0.1), veh.v - o.v, veh.amax, veh.bcomf, veh.s0, veh.T * 0.6)
            # no harder than it takes to be stopped where the two paths close up (gentle while that is
            # far off, firm once there is little road left to drop in behind)
            floor = -min(5.0, max(1.5, veh.v * veh.v / (2.0 * max(dm - veh.length / 2 - 1.0, 1.0))))
            a = min(a, max(am, floor))
        if veh.lane.signal is None:
            veh.flags.discard("runner")
        # yield to pedestrians on crosswalks the path crosses (cyclists too)
        if self._peds_on_cw:
            a = min(a, self._yield_peds(veh, px, py, ph, ps))
        # curves
        if len(ps) > 2:
            k = path_curvature(ph, ps)
            if float(k.max()) * veh.v * veh.v > 2.19:  # (else no bend ahead is too tight for this speed)
                vmax = np.sqrt(2.2 / np.maximum(k, 1e-4))
                need = (veh.v ** 2 - vmax ** 2) / (2 * np.maximum(ps, 1.0))
                worst = float(np.max(need))
                if worst > 0:
                    a = min(a, -worst)
        if veh.brake_until > t:
            a = -6.0
            veh.flags.add("brake")
        else:
            veh.flags.discard("brake")
        veh.a_cmd = max(-9.0, min(a, veh.amax))
        self._npc_turn_signal(veh)
        if veh.pending_lc is not None and not veh.in_lane_change:
            self._npc_pending_lc(veh, gap, lv, obj)
        elif t >= veh.next_lc_check and not veh.in_lane_change and not veh.is_ego:
            veh.next_lc_check = t + (0.5 if veh.cutin else 1.0)
            self._npc_lane_change(veh, gap, lv, obj)

    def _npc_turn_signal(self, veh: Vehicle):
        """Blinker before a turn at an intersection (if this driver signals), off once through it."""
        if veh.in_lane_change or veh.pending_lc is not None:
            return
        lanes = self.map.lanes
        ln = veh.lane
        if ln.kind == "connector":
            return  # keep whatever we had through the turn
        nxt = lanes[veh.route[0]] if veh.route else None
        mv = getattr(nxt, "movement", None) if nxt is not None else None
        if mv in ("left", "right") and ln.length - veh.s < max(35.0, veh.v * 3.5):
            if veh.turn_sig_for != nxt.id:
                veh.turn_sig_for = nxt.id
                veh.blinker = mv if self.rng.random() < veh.signal_habit else veh.blinker_stuck
            return
        if veh.turn_sig_for and veh.blinker != veh.blinker_stuck:
            veh.blinker = veh.blinker_stuck
        veh.turn_sig_for = ""

    def _npc_pending_lc(self, veh: Vehicle, gap=None, lv=0.0, obj=None):
        """Signalled a lane change: go once the blinker has been on a moment and the gap is still there
        (and there is still road enough ahead to steer out); give up (blinker off) if it never opens."""
        d, t_go, dur, t_quit = veh.pending_lc
        t = self.t
        if t < t_go:
            return
        lanes = self.map.lanes
        nb = veh.lane.left if d == "left" else veh.lane.right
        if not nb or veh.s >= veh.lane.lc_ok_until or veh.lane.signal is not None:
            veh.pending_lc, veh.blinker = None, veh.blinker_stuck
            return
        nbl = lanes[nb]
        s2 = veh.s * nbl.length / max(veh.lane.length, 1e-6)
        lead = self.lane_leader(nbl.id, s2, veh)
        fol = self.lane_follower(nbl.id, s2, veh)
        gf = None if not lead else lead[0] - s2 - (lead[1].length + veh.length) / 2
        gb = None if not fol else s2 - fol[0] - (fol[1].length + veh.length) / 2
        ok = (gf is None or gf > 3.0) and (gb is None or gb > 4.0)
        mand, urgency = self._mandatory_dir(veh) if ok else (None, 0.0)
        if ok and fol is not None:
            f = fol[1]
            b_safe = 6.0 if veh.cutin else (4.0 + (3.0 if mand == d and urgency < 150 else 0.0))
            ok = idm_accel(f.v, f.v0, gb, f.v - veh.v, f.amax, f.bcomf, f.s0, f.T * 0.4) > -b_safe
        if ok and lead is not None and veh.v > lead[1].v:
            # ...and we must be able to fall in behind whoever is ahead there without standing on the brakes
            ok = (veh.v - lead[1].v) ** 2 / (2.0 * max(gf - 2.0, 0.5)) < min(self._lc_brake_ok(veh, mand == d), 4.0)
        if ok and self._lc_contested(veh, nbl, s2, d):
            ok = False
        if ok and not self._room_to_pull_out(veh, gap, lv, obj, dur):
            ok = False  # came up close behind something since signalling
        if ok:
            veh.pending_lc = None
            veh.start_lane_change(d, lanes, dur)
        elif t > t_quit:
            veh.pending_lc, veh.blinker = None, veh.blinker_stuck
            veh.next_lc_check = t + 2.0

    def _lc_brake_ok(self, veh: Vehicle, must: bool) -> float:
        """The braking (m/s²) a driver accepts having to do straight after moving over, for whoever is
        ahead in that lane: nobody chooses a lane in which the brakes are needed at once — less still on
        a wet road. Having to get over (the lane ends, the exit is here) it takes what a firm stop allows."""
        mu = self.weather.mu_at(veh.x, veh.y) if self.weather.active else 1.0
        return (5.0 if must else 2.5) * min(max(mu, 0.25), 1.0)

    def _lc_look_again(self, veh: Vehicle) -> bool:
        """A driver who has decided to move over keeps looking until the car is actually across the
        line. The decision may be old — standing still the change does not start at all, at a crawl it
        takes many seconds — and somebody may have come alongside since, or be coming up too fast to
        stop now. Then it does not go: it stays in (or steers back into) its lane and tries again later.
        Once its front corner is over the line it is committed, and everybody can see it coming.
        Judged from what a driver sees in the mirror: where the others are and how fast they close."""
        ln = veh.lane  # the lane it is moving into
        lanes = self.map.lanes
        old_id = ln.right if veh.lc_dir == "left" else ln.left
        old = lanes.get(old_id) if old_id else None
        if old is None:
            return False
        moved = abs(veh.lc_d0) - abs(veh.d)
        if moved > (old.width - veh.width) / 2 + 0.3:
            return False  # across the line
        hl = veh.length / 2
        mu = self.weather.mu_at(veh.x, veh.y) if self.weather.active else 1.0
        b_full = 7.0 * min(max(mu, 0.25), 1.0)

        def in_the_way(rel, o):
            """`o`, `rel` m ahead of us (centre to centre) along the lane we want."""
            if rel >= 0.0:
                return rel - o.length / 2 - hl < 1.0  # right there, level with us or just ahead
            gb = -rel - o.length / 2 - hl
            if gb < 1.0:
                return True  # level with us or right behind
            dv = o.v - veh.v
            # ...or closing so fast that not even a full stop would keep it off us
            return dv > 0.5 and gb < dv * (o.react + 0.3) + dv * dv / (2.0 * b_full)

        lead = self.lane_leader(ln.id, veh.s, veh, 40.0)
        fol = self.lane_follower(ln.id, veh.s, veh, 60.0)
        go = not (lead is not None and in_the_way(lead[0] - veh.s, lead[1])) \
            and not (fol is not None and in_the_way(fol[0] - veh.s, fol[1]))
        if go:
            # somebody who has started to leave that lane for the one beyond it is counted over there
            # already — but is still here until their body has gone
            far_id = ln.left if veh.lc_dir == "left" else ln.right
            lst = self._occ.get(far_id) if far_id else None
            if lst:
                side = 1.0 if veh.lc_dir == "left" else -1.0
                k = ln.length / max(lanes[far_id].length, 1e-6)
                for so, o in lst:
                    if o.d * side > 1.0 and in_the_way(so * k - veh.s, o):
                        go = False
                        break
        if go:
            return False
        if moved < 0.15:
            veh.cancel_lane_change(lanes)
        else:
            veh.abort_lane_change(lanes, max(1.5, 2.0 * veh.lc_T * moved / max(abs(veh.lc_d0), 1e-6)))
        veh.pending_lc = None
        veh.blinker = veh.blinker_stuck
        veh.next_lc_check = self.t + 2.0
        return True

    def _lc_contested(self, veh: Vehicle, nbl, s2, d) -> bool:
        """The space we want in lane nbl is not ours to take although the lane's own queue shows a gap:
        somebody who has begun to leave nbl towards the far side still has their body in it, or somebody
        on the far side is indicating into it, level with us or a little ahead (two cannot take the same
        space — the one behind waits). Judged from what is seen: where their body is, their lamp."""
        far_id = nbl.left if d == "left" else nbl.right
        lst = self._occ.get(far_id) if far_id else None
        if not lst:
            return False
        want = "right" if d == "left" else "left"
        side = 1.0 if d == "left" else -1.0  # which way from the far lane's centre lane nbl lies (+right)
        k = nbl.length / max(self.map.lanes[far_id].length, 1e-6)
        for so, o in lst:
            rel = so * k - s2
            half = (o.length + veh.length) / 2
            if o.d * side > 1.2:
                # counted in the far lane already, but its body is still (partly) in the lane we want
                if (rel >= 0.0 and rel - half < 3.0 + 2.0 * max(veh.v - o.v, 0.0)) or \
                        (rel < 0.0 and -rel - half < 4.0 + 2.0 * max(o.v - veh.v, 0.0)):
                    return True
            elif o.blinker == want and -half <= rel - half < 6.0 + 3.0 * max(veh.v - o.v, 0.0):
                return True
        return False

    def _lane_end_speed(self, veh: Vehicle) -> float:
        """Our lane ends ahead (an on-ramp, a lane drop): line up with a gap in the lane we have to join
        while there is still road left, instead of running to the end and stopping. Somebody level with
        us who is not pulling ahead: drop back gently to the gap behind them. Somebody just ahead and
        slower: come down to their speed (a gap is only usable at its own speed). Acceleration limit."""
        ln = veh.lane
        lanes = self.map.lanes
        lim = math.inf
        for nb_id in (ln.left, ln.right):
            if not nb_id or not lanes[nb_id].successors:
                continue
            lst = self._occ.get(nb_id)
            if not lst:
                continue
            k = ln.length / max(lanes[nb_id].length, 1e-6)
            for so, o in lst:
                g = so * k - veh.s - (o.length + veh.length) / 2
                if g < -(o.length + veh.length) - 2.0 or g > 40.0:
                    continue  # behind us / far ahead
                if g < 3.0:
                    if o.v < veh.v + 1.0:
                        lim = min(lim, -0.8)  # level with us and staying there
                elif veh.v > o.v + 1.0:
                    lim = min(lim, max(-2.0, 0.6 * (o.v - veh.v), -(veh.v - o.v) ** 2 / (2.0 * g) - 0.3))
                break  # the nearest one level with us or ahead: the gap behind it is ours
        return lim

    def _mandatory_dir(self, veh):
        if not veh.lane.id.startswith("hw:"):
            return None, 0.0
        si, k = self._lane_seg(veh.lane)
        if veh.lane.aux == "on":
            return "left", veh.lane.length - veh.s
        if veh.target_exit is not None:
            if si > veh.target_exit:
                veh.target_exit = None
                return None, 0.0
            from .maps.highway import BOUNDS
            dist_to_exit = BOUNDS[veh.target_exit + 1] - (BOUNDS[si] + veh.s)
            if si == veh.target_exit and k == 2:
                return "right", dist_to_exit
            if k < 2 and dist_to_exit < 1100:
                return "right", dist_to_exit
        return None, 0.0

    PULL_OUT_LEAD_B = 3.0  # m/s²: how firmly the one ahead may stop while we are pulling out from behind it

    def _room_to_pull_out(self, veh: Vehicle, gap, lv, obj, dur) -> bool:
        """Is there road enough ahead to steer out of this lane? Moving over takes forward travel — a car
        cannot crab sideways (Vehicle.step_lateral) — and until its body is clear of the one in front
        sideways, every metre it rolls is a metre nearer that one's corner. Close behind something that
        is standing, or slower, there is no pulling out: wait in the queue until there is room."""
        if gap is None or obj is None:
            return True
        clear = (veh.width + getattr(obj, "width", 1.8)) / 2 + 0.4  # sideways, until the bodies no longer overlap
        # the road that takes: for the front to get over, and for the rear — which follows the front a
        # wheelbase later (Vehicle._follow_front) — to have come over too before it reaches that corner
        travel = max(0.6 * dur * veh.v, 2.0 * clear + 1.5) + max(veh.length - 2.0, 0.0)
        closing = travel * max(1.0 - max(lv, 0.0) / max(veh.v, 0.5), 0.0)  # ...and how much of it the gap loses
        # ...or would lose if the one ahead stopped now, as crawling traffic does without notice (a firm
        # stop, PULL_OUT_LEAD_B): a car that had pulled out 5 m behind a bus at walking pace stood for
        # over a minute with its nose 0.6 m from the corner of the bus, half in each lane, when the bus
        # stopped — a car cannot steer on from a standstill, nor back. At road speed the one ahead rolls
        # further than the pull-out takes and this asks nothing more.
        closing = max(closing, travel - max(lv, 0.0) ** 2 / (2.0 * self.PULL_OUT_LEAD_B))
        return gap > closing + 0.8

    def _leaving_lane_limit(self, veh: Vehicle) -> float:
        """Mid lane change: whoever is ahead in the lane we are leaving is still in our way until our
        body has moved clear of theirs sideways. Pulling out behind a bus that has stopped, the nose must
        not reach its corner before it is past it. (The corridor ahead is judged from each body's middle,
        which for a long vehicle close ahead is well beyond where our path has left its lane.) Returns an
        acceleration limit."""
        ln = veh.lane
        # the rear axle is the last of it to come over (it trails the front, Vehicle._follow_front): the
        # body is clear of the one ahead once that is, and not before
        tail = veh.d - (veh.length - 2.0) * math.sin(veh.lc_yaw) if veh.lc_yaw != 0.0 else veh.d
        if abs(veh.d) > abs(tail):
            tail = veh.d
        old_id = ln.right if tail > 0 else ln.left
        if not old_id or abs(tail) < 0.3:
            return math.inf
        old = self.map.lanes[old_id]
        s2 = veh.s * old.length / max(ln.length, 1e-6)
        lead = self.lane_leader(old.id, s2, veh, 60.0)
        if lead is None:
            return math.inf
        o = lead[1]
        sep = (ln.width + old.width) / 2
        y_o = (sep if tail > 0 else -sep) + o.d  # both across the lane we are moving into (+ right)
        if abs(y_o - tail) > (veh.width + o.width) / 2 + 0.3:
            return math.inf  # clear of it sideways
        g = lead[0] - s2 - (o.length + veh.length) / 2
        return idm_accel(veh.v, veh.v0, max(g, 0.01), veh.v - o.v, veh.amax, veh.bcomf, 0.8, 0.3)

    def _npc_lane_change(self, veh: Vehicle, gap, lv, obj=None):
        lanes = self.map.lanes
        ln = veh.lane
        if veh.s >= ln.lc_ok_until or veh.lane.signal is not None or veh.kind == "bike":
            return
        if not self._room_to_pull_out(veh, gap, lv, obj, 3.0):
            return  # right behind something standing or slower: no room to steer out (it would hang half-way)
        mand, urgency_dist = self._mandatory_dir(veh)
        if mand is not None:
            # having to get over (the lane ends, the exit is coming): the indicator goes on now and stays on
            if veh.blinker != mand and (veh.id * 2654435761 >> 7 & 0xFF) / 256.0 < veh.signal_habit:
                veh.blinker = mand
        elif veh.blinker is not None and veh.blinker != veh.blinker_stuck and not veh.turn_sig_for:
            veh.blinker = veh.blinker_stuck  # no longer needed
        options = []
        for d, nb in (("left", ln.left), ("right", ln.right)):
            if not nb:
                continue
            nbl = lanes[nb]
            if nbl.aux == "off" and mand != "right":
                continue  # don't wander into an exit lane
            if nbl.aux == "on" or not nbl.successors:
                continue  # ...nor into a lane that ends
            if veh.length > 6.0 and not self._long_way_on(veh.length, veh.width, nbl) \
                    and self._long_way_on(veh.length, veh.width, ln):
                continue  # ...nor, in a bus / truck, into one it could only leave round a corner too tight for it
            options.append((d, nbl))
        if not options:
            return
        # moving over for a vehicle stuck at the end of the lane beside ours (an on-ramp lane that ends)
        away = None
        if mand is None:
            for side, other in (("right", "left"), ("left", "right")):
                nb_id = getattr(ln, side)
                if nb_id and getattr(ln, other) and not lanes[nb_id].successors:
                    k = ln.length / max(lanes[nb_id].length, 1e-6)
                    if any(o.v < veh.v - 6.0 and 10.0 < so * k - veh.s < 220.0 for so, o in self._occ.get(nb_id, ())):
                        away = other
        cur_lead = self.lane_leader(ln.id, veh.s, veh)
        a_cur = idm_accel(veh.v, veh.v0, None if not cur_lead else cur_lead[0] - veh.s - (cur_lead[1].length + veh.length) / 2,
                          veh.v - cur_lead[1].v if cur_lead else 0.0, veh.amax, veh.bcomf, veh.s0, veh.T)
        best = None
        for d, nbl in options:
            s2 = veh.s * nbl.length / max(ln.length, 1e-6)
            lead = self.lane_leader(nbl.id, s2, veh)
            fol = self.lane_follower(nbl.id, s2, veh)
            gf = None if not lead else lead[0] - s2 - (lead[1].length + veh.length) / 2
            gb = None if not fol else s2 - fol[0] - (fol[1].length + veh.length) / 2
            min_front = 1.0 if veh.cutin else 3.0
            min_back = 1.0 if veh.cutin else 4.0
            if gf is not None and gf < min_front:
                continue
            if gb is not None and gb < min_back:
                continue
            if fol is not None and veh.v < 3.0 and fol[1].v > veh.v + 1.0:
                # moving over takes time and the driver behind cannot react before it shows: it must still
                # be able to stop short of us on this road (pulling out slowly into a lane that is moving)
                f = fol[1]
                dv_ = f.v - veh.v
                mu_ = self.weather.mu_at(veh.x, veh.y) if self.weather.active else 1.0
                b_ok = (6.0 if veh.cutin else 4.0) * min(max(mu_, 0.25), 1.0)
                if gb < dv_ * (f.react + 0.6) + dv_ * dv_ / (2.0 * b_ok):
                    continue
            if lead is not None and veh.v > lead[1].v \
                    and (veh.v - lead[1].v) ** 2 / (2.0 * max(gf - 2.0, 0.5)) > self._lc_brake_ok(veh, mand == d):
                continue  # closing too fast on whoever is ahead in that lane
            if self._lc_contested(veh, nbl, s2, d):
                continue
            b_safe = 6.0 if veh.cutin else (4.0 + (3.0 if mand == d and urgency_dist < 150 else 0.0))
            a_fn_new = a_fn_cur = 0.0
            if fol is not None:
                f = fol[1]
                a_fn_new = idm_accel(f.v, f.v0, gb, f.v - veh.v, f.amax, f.bcomf, f.s0, f.T)
                # safe = what the driver behind will actually have to do (it puts up with a short gap for
                # a while, see RELAX_S); the full discomfort still counts against the change below
                if idm_accel(f.v, f.v0, gb, f.v - veh.v, f.amax, f.bcomf, f.s0, f.T * 0.4) < -b_safe:
                    continue
                f_lead = self.lane_leader(nbl.id, fol[0], f)
                g_old = None if not f_lead else f_lead[0] - fol[0] - (f_lead[1].length + f.length) / 2
                a_fn_cur = idm_accel(f.v, f.v0, g_old, f.v - f_lead[1].v if f_lead else 0.0, f.amax, f.bcomf, f.s0, f.T)
            a_new = idm_accel(veh.v, veh.v0, gf, veh.v - lead[1].v if lead else 0.0, veh.amax, veh.bcomf, veh.s0, veh.T)
            incentive = a_new - a_cur + veh.politeness * (a_fn_new - a_fn_cur)
            if is_hw(ln):
                incentive += 0.15 if d == "right" else -0.15
            thresh = 0.25 if is_hw(ln) else 0.6
            if mand == d:
                incentive += 10.0
            elif mand is not None:
                incentive -= 10.0
            elif away == d:
                incentive += 1.0
            # cut-in drivers like squeezing in front of the ego
            if veh.cutin and self.ego.lane.id == nbl.id and 3.0 < (veh.s * nbl.length / max(ln.length, 1e-6) - self.ego.s) < 18.0:
                incentive += 1.0
            if incentive > thresh and (best is None or incentive > best[0]):
                best = (incentive, d)
        if best:
            dur = 2.2 if veh.cutin else (3.5 if is_hw(ln) else 3.0)
            if veh.length > 6.0:
                dur *= 1.5  # a bus or a truck: the rear has a long way to follow
            if veh.blinker == best[1] and self.t - veh.blink_t > 0.8:
                pass  # already indicating that way for a while: go
            elif self.rng.random() < veh.signal_habit:
                # signal first, move after a moment (re-checking the gap then)
                lead_t = self.rng.uniform(0.3, 0.8) if veh.cutin else self.rng.uniform(0.8, 2.0)
                veh.blinker = best[1]
                veh.pending_lc = (best[1], self.t + lead_t, dur, self.t + lead_t + 4.0)
                if veh.cutin:
                    veh.flags.add("cutin")
                return
            if veh.start_lane_change(best[1], lanes, dur):
                if veh.cutin:
                    veh.flags.add("cutin")

    # ------------------------------------------------------------ peds
    def _ped_traffic_safe(self, ax, ay, bx, by, p=None):
        mx, my = (ax + bx) / 2, (ay + by) / 2
        multi = p is not None and self._multilevel
        for veh in self.vehicles.values():
            dx, dy = mx - veh.x, my - veh.y
            if dx * dx + dy * dy > 90 * 90:
                continue
            if multi and self.levels_apart(p, veh):
                continue  # traffic on the bridge overhead (or in the cutting below) is not traffic on this street
            ch, sh = math.cos(veh.h), math.sin(veh.h)
            along = dx * ch + dy * sh
            lat = abs(-dx * sh + dy * ch)
            if lat > 12.0 or along < -4.0:
                continue
            if along < 14.0:
                return False
            if veh.v * veh.v / (2 * max(along - 8.0, 0.5)) > 2.0:
                return False
        return True

    def _ped_crosswalk_safe(self, ax, ay, bx, by, waited=0.0, p=None):
        """Unsignalised crosswalk: step out unless a vehicle is driving over the crossing or can't stop for
        it. A car stopped (or stopping comfortably) short of the crossing is yielding - drivers must yield
        to people in a crosswalk, and waiting for it to leave would deadlock with a driver waiting for us.
        A queue standing across the crossing does not close it: people walk between the stopped cars —
        cars that have *stood* there (STOOD_S), not a bus that pauses half-way round the corner: while any
        body on the crossing is still rolling, or has only just come to rest, nobody steps off into it.
        The longer someone has waited at the kerb, the smaller the gap they accept."""
        mx, my = (ax + bx) / 2, (ay + by) / 2
        firm = 2.5 + min(waited, 40.0) / 40.0 * 1.5
        multi = p is not None and self._multilevel
        seg = math.hypot(bx - ax, by - ay)
        cdir = math.atan2(by - ay, bx - ax)
        strip = (mx, my, cdir, seg, 3.0)
        for veh in self.vehicles.values():
            dx, dy = mx - veh.x, my - veh.y
            d2 = dx * dx + dy * dy
            if d2 > 90 * 90:
                continue
            if multi and self.levels_apart(p, veh):
                continue
            if d2 < ((veh.length + seg) / 2 + 3.0) ** 2 and not self._has_stood(veh) and obb_overlap(
                    (veh.x, veh.y, veh.h, veh.length + 1.0, veh.width + 1.0), strip):
                return False  # its body is on the crossing, and it has not settled there
            ch, sh = math.cos(veh.h), math.sin(veh.h)
            along = dx * ch + dy * sh
            lat = abs(-dx * sh + dy * ch)
            # (how far the crossing itself reaches to either side of the vehicle's line, measured from its
            # middle: a long crossing over a wide street is crossed by a lane near one end of it, metres
            # from the middle — Charlotte, a bus at 13 m/s reached a 15 m crossing 5 m from its middle,
            # was taken for something passing beside it, and the person at that end stepped off)
            span = seg / 2 * abs(math.cos(cdir - veh.h - math.pi / 2))
            if lat > 12.0 + span or along < -4.0:
                continue
            front_gap = along - veh.length / 2 - 2.0  # bumper to the near edge of the crossing
            if front_gap < 0.5:
                if lat < veh.width / 2 + 2.0 + span and veh.v >= 0.3:
                    return False  # it's driving over the crossing
                continue
            if veh.v < 0.5:
                continue  # stopped short of it: yielding
            if veh.v * veh.v / (2 * max(front_gap - 1.0, 0.5)) > firm:
                return False  # too close / too fast to stop comfortably
        return True

    @staticmethod
    def _walk_cut(path, f):
        """Split a walk path at fraction f of its length: (points before, the point there, points after),
        every point (x, y, z)."""
        P = [(float(q[0]), float(q[1]), float(q[2]) if len(q) > 2 else 0.0) for q in path]
        seg = [math.hypot(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]) for i in range(len(P) - 1)]
        left = f * sum(seg)
        for i, L in enumerate(seg):
            if left <= L or i == len(seg) - 1:
                u = min(max(left / L, 0.0), 1.0) if L > 1e-9 else 0.0
                a, b = P[i], P[i + 1]
                return P[1:i + 1], tuple(a[k] + u * (b[k] - a[k]) for k in range(3)), P[i + 1:-1]
            left -= L
        return [], P[0], []

    def _ped_plan(self, p: Ped):
        m = self.map
        rng = self.rng
        opts = m.ped_graph.get(p.node, [])
        if not opts:
            p.dead = True
            return
        prev = p.target_node
        choices = [o for o in opts if o[0] != prev] or opts
        v, info = rng.choice(choices)
        vx, vy = m.ped_nodes[v]
        zv = m.ped_z.get(v, 0.0)
        if info["type"] == "cross":
            p.waypoints = [("gate_cw", info["cw"]), ("go", vx, vy, zv), ("node", v)]
        elif info["type"] == "walk" and info.get("opp") and rng.random() < p.jaywalk_p:
            e, opp = info["edge"], info["opp"]
            if p.node == e[0]:
                o0, o1 = opp
            else:
                o1, o0 = opp
            f = rng.uniform(0.25, 0.75)
            nx, ny = m.ped_nodes[p.node]
            q0, q1 = m.ped_nodes[o0], m.ped_nodes[o1]
            z0, zo0, zo1 = m.ped_z.get(p.node, 0.0), m.ped_z.get(o0, 0.0), m.ped_z.get(o1, 0.0)
            # along the sidewalk itself to where they step off, and along the far one afterwards — at the
            # height of the pavement under them all the way (not the height of the corner they left)
            pa = info.get("path")
            if pa:
                head, (ax, ay, az), rest = self._walk_cut(pa if p.node == e[0] else pa[::-1], f)
            else:
                head, (ax, ay, az), rest = [], (nx + f * (vx - nx), ny + f * (vy - ny), z0 + f * (zv - z0)), []
            # (if the gap never comes they stay on this side: the rest of this pavement, to its far corner)
            stay = [("go", *q) for q in rest] + [("go", vx, vy, zv), ("node", v)]
            oi = next((i2 for v2, i2 in m.ped_graph.get(o0, ()) if v2 == o1 and i2.get("path")), None)
            if oi is not None:
                _, (bx, by, bz), tail = self._walk_cut(oi["path"] if oi["edge"][0] == o0 else oi["path"][::-1], f)
            else:
                tail, (bx, by, bz) = [], (q0[0] + f * (q1[0] - q0[0]), q0[1] + f * (q1[1] - q0[1]),
                                          zo0 + f * (zo1 - zo0))
            p.waypoints = ([("go", *q) for q in head] + [("go", ax, ay, az), ("gate_jay", ax, ay, bx, by, stay),
                                                         ("go", bx, by, bz)]
                           + [("go", *q) for q in tail] + [("go", q1[0], q1[1], zo1), ("node", o1)])
            v = o1
        else:
            path = info.get("path")
            if path:  # follow the sidewalk itself
                pts = path if p.node == info["edge"][0] else path[::-1]
                p.waypoints = [("go", q[0], q[1], q[2] if len(q) > 2 else 0.0) for q in pts[1:]] + [("node", v)]
            else:
                p.waypoints = [("go", vx, vy, zv), ("node", v)]
        p.target_node = p.node

    STOOD_S = 1.5  # s at rest before people take a vehicle for standing in their way rather than pausing

    def _has_stood(self, veh) -> bool:
        return veh.v < 0.1 and veh.stopped_since >= 0 and self.t - veh.stopped_since >= self.STOOD_S

    def _boxes_near(self, x, y):
        """Bodies of standing / slow vehicles around a point: (box, has stood?, id) — a grid lookup."""
        g = self._veh_grid
        ix, iy = int(x // 8.0), int(y // 8.0)
        for cx in (ix - 1, ix, ix + 1):
            for cy in (iy - 1, iy, iy + 1):
                lst = g.get((cx, cy))
                if lst:
                    yield from lst

    def _ped_blocked(self, p, nx, ny):
        """A vehicle body occupies the spot just ahead of this pedestrian: its box when it has stood there
        a moment (to walk round), () when it is rolling slowly or has only just stopped (nobody walks into
        the side of a moving car, or round the end of one that may move again at once: wait)."""
        probe = (nx, ny, p.h, 0.5, 0.5)
        for box, still, _ in self._boxes_near(nx, ny):
            if abs(box[0] - nx) > 7.0 or abs(box[1] - ny) > 7.0:
                continue
            if obb_overlap(probe, box):
                return box if still else ()
        return None

    def _ped_path_clear(self, p, x0, y0, x1, y1) -> bool:
        """No standing or slow vehicle body on the straight walk x0,y0 -> x1,y1 (probed every 0.5 m)."""
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 0.5))
        h = math.atan2(y1 - y0, x1 - x0)
        for i in range(1, n + 1):
            qx, qy = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
            for box, _, _ in self._boxes_near(qx, qy):
                if abs(box[0] - qx) > 7.0 or abs(box[1] - qy) > 7.0:
                    continue
                if obb_overlap((qx, qy, h, 0.5, 0.5), box):
                    return False
        return True

    def _ped_detour(self, p, box, tx, ty):
        """Walk round a stopped vehicle past whichever end is clear (nearer end first), 0.8 m off it."""
        ox, oy, h, L, W = box
        c, s_ = math.cos(h), math.sin(h)
        def loc(x, y):
            return (x - ox) * c + (y - oy) * s_, -(x - ox) * s_ + (y - oy) * c
        def glob(u, v):
            return ox + u * c - v * s_, oy + u * s_ + v * c
        pu, pv = loc(p.x, p.y)
        tu, tv = loc(tx, ty)
        sv = 1.0 if pv >= 0 else -1.0
        near = 1.0 if (pu + tu) >= 0 else -1.0
        best = None
        for off_end, off_side in ((0.8, 0.6), (0.45, 0.4)):  # comfortably clear first, then squeezing by
            side = W / 2 + off_side
            for end in (near, -near):
                eu = (L / 2 + off_end) * end
                pts = [glob(eu, sv * side)]
                if tv * sv < 0:  # target is across the vehicle: go round the end to the other side
                    pts.append(glob(eu, -sv * side))
                legs = [(p.x, p.y)] + pts
                if all(self._ped_path_clear(p, *legs[i], *legs[i + 1]) for i in range(len(legs) - 1)):
                    best = pts
                    break
            if best is not None:
                break
        if best is None:
            return None
        return [("go", x, y) for x, y in best]

    def _ped_keep_clear(self, p):
        """The side of a rolling vehicle within arm's reach of this person: the way to step back from it
        (unit vector), else None. Somebody beside a bus that starts to pull round does not stand there
        while its flank comes at them — and what they were walking round is no longer where it was.
        (Not for the car under test: how much room it leaves people is its own business to get right.)"""
        ego_id = self.ego.id
        for box, still, vid in self._boxes_near(p.x, p.y):
            if still or vid == ego_id:
                continue
            ox, oy, h, L, W = box
            c, s_ = math.cos(h), math.sin(h)
            u = (p.x - ox) * c + (p.y - oy) * s_
            v = -(p.x - ox) * s_ + (p.y - oy) * c
            if abs(u) > L / 2 + 0.3 or not W / 2 - 0.3 <= abs(v) <= W / 2 + 0.6:
                continue  # (not beside it. In front of its bumper is the driver's to stop for)
            if self._multilevel and self.levels_apart(p, self.vehicles[vid]):
                continue
            sg = 1.0 if v >= 0.0 else -1.0
            return -s_ * sg, c * sg
        return None

    JAY_PATIENCE_S = 40.0  # how long someone waits mid-block for a gap before walking on to the corner

    def _step_peds(self, dt):
        t = self.t
        grid: dict = {}
        for o in self.vehicles.values():
            if o.v <= 5.0:
                grid.setdefault((int(o.x // 8.0), int(o.y // 8.0)), []).append(
                    ((o.x, o.y, o.h, o.length + 0.2, o.width + 0.2), self._has_stood(o), o.id))
        self._veh_grid = grid
        for p in self.peds.values():
            if p.crashed_at >= 0:
                p.v = p.vx = p.vy = 0.0
                continue
            if p.room_for >= 0:
                if self._gives_room(p, dt):
                    continue
                p.waiting = ""
            away = self._ped_keep_clear(p)
            if away is not None:
                # wherever they are — at the kerb, in the road, half-way round it — they step back from it
                while len(p.waypoints) > 1 and p.waypoints[0][0] == "go" and len(p.waypoints[0]) == 3:
                    p.waypoints.pop(0)  # (the way round it was planned for where it stood)
                if p.waiting not in ("blocked", "gap", "signal"):
                    p.blocked_since = t
                    p.waiting = "blocked"
                if self._ped_blocked(p, p.x + away[0] * 0.5, p.y + away[1] * 0.5) is None:
                    step = p.speed * dt
                    p.x, p.y = p.x + away[0] * step, p.y + away[1] * step
                    p.vx, p.vy, p.v = away[0] * p.speed, away[1] * p.speed, p.speed
                else:
                    p.v = p.vx = p.vy = 0.0
                continue
            if not p.waypoints:
                self._ped_plan(p)
                if p.dead:
                    continue
            wp = p.waypoints[0]
            tag = wp[0]
            if tag == "gate_cw":
                cw = wp[1]
                if cw.signal is None:  # stop-sign / residential corner: cross in a gap in the traffic
                    walk = "WALK"
                    if p.gate_since < 0:
                        p.gate_since = t
                    ok = p.reckless or self._ped_crosswalk_safe(*cw.a, *cw.b, t - p.gate_since, p)
                    if not ok:
                        p.waiting = "gap"
                        p.v = p.vx = p.vy = 0.0
                        continue
                    p.gate_since = -1.0
                else:
                    walk = self.map.signals[cw.signal].walk(cw.walk_group, t)
                    ok = walk == "WALK" or (walk == "FDW" and p.late)
                    if ok and not p.reckless and not self._ped_crosswalk_safe(*cw.a, *cw.b, 40.0, p):
                        # WALK, and still a look first: someone who went on the yellow is still clearing the
                        # junction (Charlotte, merge in the rain, 9203: a truck that entered on yellow at
                        # 11 m/s was 5 m from the crossing when WALK came on, and the person stepped off)
                        ok = False
                    if not ok and p.reckless and walk == "DW":
                        ok = self._ped_traffic_safe(*cw.a, *cw.b, p) and self.rng.random() < 0.02
                if ok:
                    p.waypoints.pop(0)
                    p.crosswalk = cw.id
                    p.waiting = ""
                    if walk == "DW":
                        p.flags.add("jaywalk")
                else:
                    p.waiting = "signal"
                    p.v = p.vx = p.vy = 0.0
                    continue
                wp = p.waypoints[0]
                tag = wp[0]
            if tag == "gate_jay":
                ax, ay, bx, by = wp[1:5]
                if p.gate_since < 0:
                    p.gate_since = t
                if p.reckless or self._ped_traffic_safe(ax, ay, bx, by, p):
                    p.waypoints.pop(0)
                    p.flags.add("jaywalk")
                    p.waiting = ""
                    p.speed = max(p.speed, 1.5)
                    p.gate_since = -1.0
                elif t - p.gate_since > self.JAY_PATIENCE_S:
                    # the gap never comes: nobody stands mid-block for ever — on along the pavement to
                    # the corner and across there, like everybody else
                    p.waypoints = list(wp[5]) if len(wp) > 5 else []
                    p.jaywalk_p = 0.0
                    p.gate_since = -1.0
                    p.waiting = ""
                    p.v = p.vx = p.vy = 0.0
                    continue
                else:
                    p.waiting = "gap"
                    p.v = p.vx = p.vy = 0.0
                    continue
                wp = p.waypoints[0]
                tag = wp[0]
            if tag == "node":
                p.node = wp[1]
                p.waypoints.pop(0)
                p.crosswalk = None
                p.detours = 0
                p.alt_node = None
                p.flags.discard("jaywalk")
                p.flags.discard("in_road")
                p.legs_left -= 1
                if p.legs_left <= 0:
                    ego = self.ego
                    if (p.x - ego.x) ** 2 + (p.y - ego.y) ** 2 > self.STAGE_M ** 2:
                        p.dead = True  # out of every camera's reach: they have arrived
                    else:
                        p.legs_left = 1  # nobody vanishes in view: walk on, and leave the scene out of sight
                continue
            _, tx, ty = wp[0], wp[1], wp[2]
            dx, dy = tx - p.x, ty - p.y
            dist = math.hypot(dx, dy)
            step = p.speed * dt
            blk = self._ped_blocked(p, p.x + dx / dist * 0.5, p.y + dy / dist * 0.5) if dist > 1e-6 else None
            if blk is not None:
                # nobody walks *into* a stopped car: pause, then step round it (give up after a few tries)
                if p.waiting != "blocked":
                    p.blocked_since = t
                p.waiting = "blocked"
                p.v = p.vx = p.vy = 0.0
                waited = t - p.blocked_since
                if waited > 1.0 and blk and (p.tick_try or 0) <= self.tick:
                    p.tick_try = self.tick + 10  # re-look for a way round every 0.5 s
                    # (a spot that is itself under the vehicle cannot be reached round either end of it:
                    # no dancing in front of a truck that stands over the corner — wait for it to move)
                    dt_ = self._ped_detour(p, blk, tx, ty) if p.detours < 12 \
                        and not obb_overlap((tx, ty, p.h, 0.5, 0.5), blk) else None
                    if dt_:
                        p.detours += 1
                        p.waypoints[0:0] = dt_
                        p.waiting = ""
                    elif waited > 15.0:
                        # boxed in: give up this way and walk back where we came from; if that way is
                        # shut too, try the far side again next (nobody stays standing in the road)
                        far = next((q[1] for q in reversed(p.waypoints) if q[0] == "node"), None)
                        goal = p.alt_node if (far == p.node and p.alt_node in self.map.ped_nodes) else p.node
                        p.alt_node = far if far != goal else p.node
                        nx_, ny_ = self.map.ped_nodes.get(goal, (p.x, p.y))
                        p.waypoints = [("go", nx_, ny_, self.map.ped_z.get(goal, p.z)), ("node", goal)]
                        if p.crosswalk is not None:
                            p.flags.add("in_road")  # still out on the road until they reach a kerb
                        p.crosswalk = None
                        p.detours = 0
                        p.blocked_since = t
                continue
            if p.waiting == "blocked":
                p.waiting = ""
            zt = wp[3] if len(wp) > 3 else None
            if dist <= step:
                p.x, p.y = tx, ty
                if zt is not None:
                    p.z = zt
                p.waypoints.pop(0)
            else:
                if zt is not None:
                    p.z += (zt - p.z) * (step / dist)
                p.x += dx / dist * step
                p.y += dy / dist * step
            if dist > 1e-6:
                p.h = math.atan2(dy, dx)
            p.v = p.speed
            p.vx = p.speed * math.cos(p.h)
            p.vy = p.speed * math.sin(p.h)

    # ------------------------------------------------------------ stress
    def _stress_events(self):
        t = self.t
        ego = self.ego
        if t >= self._next_hardbrake:
            self._next_hardbrake = self._schedule(self.cfg.get("hardbrake"))
            lead = self.lane_leader(ego.lane.id, ego.s, ego)
            cand = None
            if lead and lead[0] - ego.s < 70 and lead[1].kind != "bike" and not lead[1].is_ego:
                cand = lead[1]
            else:
                pool = [v for v in self.vehicles.values() if not v.is_ego and v.v > 5 and v.kind != "bike"]
                if pool:
                    cand = self.rng.choice(pool)
            if cand:
                cand.brake_until = t + 2.5
        if t >= self._next_stall:
            self._next_stall = self._schedule(self.cfg.get("stall"))
            lead = self.lane_leader(ego.lane.id, ego.s, ego)
            if lead and 40 < lead[0] - ego.s < 160 and lead[1].kind != "bike":
                lead[1].stall_until = t + 30.0
                self.event("warn", f"Stress: vehicle #{lead[1].id} stalls ahead")

    # ------------------------------------------------------------ physics
    ego_abs = False

    def slip_measurement(self):
        """The car's own friction estimate (ESC: wheel slip against the IMU). It can only tell how much
        grip there is once the tyres are using a good part of it: on a road that would give 9 m/s², a
        gentle 1 m/s² proves no more than "at least 0.1" — which the accelerometer says anyway. So it is
        silent while less than ~45 % of the available grip is in use (braking, driving or cornering) and
        when coasting or crawling; the closer to the limit, the sharper the estimate. Never below what
        the tyres are transmitting right now."""
        ego = self.ego
        if ego.v < 1.0:
            return None
        kap = float(ego.lane.poly.curvature(min(max(ego.s, 0.0), ego.lane.length)))
        dem = math.hypot(ego.a, ego.v * ego.v * kap)  # m/s² the tyres are asked for
        if dem < 0.6:
            return None
        mu = self.weather.mu_at(ego.x, ego.y) if self.weather.active else 1.0
        use = dem / max(mu * G, 0.3)
        if use < 0.45:
            return None
        sd = 0.03 + 0.25 * (1.0 - min(use, 1.0))
        return max(0.05, dem / G, min(1.1, mu + self._wx_rng.gauss(0.0, sd)))

    def step(self, dt: float = DT):
        self.t += dt
        self.tick += 1
        self.events_tick = []
        self._rebuild_occ()
        self._peds_on_cw = {}
        for p in self.peds.values():
            if p.crosswalk is not None:
                self._peds_on_cw.setdefault(p.crosswalk, []).append(p)
        if self.scenario_hook is not None:
            self.scenario_hook(self)
        if self.replay is not None:
            self.replay.pre(self)
        if self.tick % 40 == 0:
            self._check_gridlock()
        if self.tick % 20 == 0 and (self.weather.active or self._wx_was):
            self._wx_was = self.weather.active
            self._weather_readapt()
        far2 = 260.0 ** 2 if self._bubble else None
        ex, ey = self.ego.x, self.ego.y
        for veh in list(self.vehicles.values()):
            if veh.is_ego or veh.scripted:
                continue
            if far2 is not None and (veh.x - ex) ** 2 + (veh.y - ey) ** 2 > far2:
                # level of detail on whole-city maps: beyond every camera's range drivers think at 5 Hz
                if (veh.id + self.tick) % 4 == 0:
                    self._npc_decide(veh)
            elif (veh.id + self.tick) % 2 == 0:
                self._npc_decide(veh)
        self._stress_events()
        lanes = self.map.lanes
        wx = self.weather
        wx.step(self.t)
        wx_on = wx.active
        for veh in list(self.vehicles.values()):
            jerk = 30.0 if (veh.a_cmd < -4.5 or veh.is_ego and veh.a_cmd < -3.5) else 8.0
            da = max(-jerk * dt, min(jerk * dt, veh.a_cmd - veh.a))
            veh.a += da
            if wx_on:
                # tyres transmit only what the road allows (ABS / traction control at the limit)
                mu = wx.mu_at(veh.x, veh.y)
                bmax, amax_ = grip_limits(mu)
                lim_hit = False
                if veh.a < -bmax:
                    veh.a = -bmax
                    lim_hit = True
                elif veh.a > amax_:
                    veh.a = amax_
                    lim_hit = True
                if veh.is_ego:
                    self.ego_mu = mu
                    # ABS / traction-control intervention lamp: a real signal every modern car has
                    self.ego_abs = lim_hit
            if veh.v <= 0.0 and veh.a < 0:
                veh.a = 0.0 if veh.a_cmd >= 0 else veh.a
            nv = veh.v + veh.a * dt
            if nv < 0:
                nv = 0.0
            veh.s += 0.5 * (veh.v + nv) * dt
            veh.v = nv
            veh.step_lateral(dt)
            if wx_on and veh.v > 4.0 and veh.lc_T <= 0.0:
                # more cornering force asked than the road gives: the car slides wide (understeer)
                mu = wx.mu_at(veh.x, veh.y)
                if mu < 0.95:
                    kap = float(veh.lane.poly.curvature(min(veh.s, veh.lane.length)))
                    alat = veh.v * veh.v * abs(kap)
                    lim = lateral_limit(mu)
                    if alat > lim:
                        veh.d += (1.0 if kap > 0 else -1.0) * min(alat - lim, 4.0) * dt * 0.6
                        veh.flags.add("skidding")
                    elif "skidding" in veh.flags and abs(veh.d) < 0.2:
                        veh.flags.discard("skidding")
            while veh.s > veh.lane.length:
                if not veh.route and not veh.is_ego:
                    self._ensure_route(veh, 1)
                if not veh.route:
                    if veh.is_ego:
                        veh.s = veh.lane.length
                        veh.v = 0.0
                        veh.a = 0.0
                    else:
                        veh.dead = True
                    break
                nxt = veh.route.pop(0)
                veh.last_lane_id = veh.lane.id
                veh.s -= veh.lane.length
                veh.lane = lanes[nxt]
                veh.stop_lane = ""
            veh.update_pose(lanes)
            if veh.lc_T > 0.0:
                veh.lc_last, veh.lc_last_dir = self.t, veh.lc_dir
            if veh.blinker != veh.blink_on:
                veh.blink_on, veh.blink_t = veh.blinker, self.t
            if veh.a < -4.0:
                veh.hard_brake_t = self.t
            if veh.v < 0.1:
                if veh.stopped_since < 0:
                    veh.stopped_since = self.t
                if veh.stop_lane != veh.lane.id and veh.lane.length - veh.s - veh.length / 2 < 4.5:
                    veh.stop_lane, veh.stop_t = veh.lane.id, self.t  # stood at this lane's line from now
            else:
                veh.stopped_since = -1.0
        if self.replay is not None:
            self.replay.post(self, dt)
        self._step_peds(dt)
        for ac in list(self.actors.values()):
            if ac.crashed_at >= 0:
                ac.a = ac.v = ac.d_rate = 0.0
                ac.update_pose(dt)
                continue
            ac.a += max(-30.0 * dt, min(30.0 * dt, ac.a_cmd - ac.a))
            ac.v = max(0.0, ac.v + ac.a * dt)
            if ac.kind in ("car", "truck", "bus", "bike"):
                self._actor_standing_ahead(ac, dt)
            ac.s += ac.v * dt
            ac.d += ac.d_rate * dt
            if ac.s > ac.path.length:
                ac.dead = True
                continue
            ac.update_pose(dt)
        self._collisions()
        self._cleanup_and_spawn()
        self._rebuild_arrays()

    ACTOR_SEES_S = 3.0  # s a vehicle must have been in plain view ahead before a scripted driver stops for it

    def _actor_standing_ahead(self, ac, dt):
        """A scripted driver or rider is still a driver. Its script is the hazard it creates (pulling out
        blind, cutting in, tailgating, swerving, running a light) and stays untouched — but it does not
        roll into the back of a vehicle that is *standing* ahead of it, in its own path and facing its
        way, when it has had that vehicle in plain view there for seconds: nobody drives through a car
        waiting at a red light they have been looking at all along, and nobody who has followed a car up
        to the light rides into it when it stops. It stops behind it and moves off again when the way
        clears. (How it closes on a vehicle that is still *moving* is its script's business.)"""
        tgt, best = None, 80.0
        view = self._actor_view.get(ac.id)
        if ac.v > 0.05 or ac.id in self._actor_vfree:
            there = {}
            for o in self.vehicles.values():
                if o.dead or abs(o.x - ac.x) > 80.0 or abs(o.y - ac.y) > 80.0:
                    continue
                s_o, lat = ac.path.project(o.x, o.y)
                ds = s_o - ac.s
                if not 0.0 < ds < 80.0 or abs(lat - ac.d) > (ac.width + o.width) / 2 + 0.2:
                    continue
                dh = (o.h - float(ac.path.at(s_o)[2]) + math.pi) % (2 * math.pi) - math.pi
                if abs(dh) >= 0.6:
                    continue
                there[o.id] = view.get(o.id, self.t) if view else self.t
                if o.v < 0.5 and ds < best:
                    tgt, best = o, ds
            view = self._actor_view[ac.id] = there
        if tgt is None:
            vf = self._actor_vfree.get(ac.id)
            if vf is not None:  # the way is clear again: back up to the speed it was doing
                if ac.v >= vf - 1e-3:
                    del self._actor_vfree[ac.id]
                else:
                    ac.v = min(vf, ac.v + 1.5 * dt)
            return
        if self.t - view[tgt.id] < self.ACTOR_SEES_S and ac.id not in self._actor_vfree:
            return
        gap = best - (ac.length + tgt.length) / 2
        cap = math.sqrt(2.0 * 3.0 * max(gap - 2.0, 0.0))
        if ac.v > cap:
            self._actor_vfree.setdefault(ac.id, ac.v)
            ac.v = max(cap, ac.v - 8.0 * dt)
        elif ac.id in self._actor_vfree:
            ac.v = min(cap, self._actor_vfree[ac.id], ac.v + 1.5 * dt)  # a queue creeping up

    def _collisions(self):
        objs = [o for o in list(self.vehicles.values()) + list(self.peds.values()) + list(self.actors.values())
                if not o.dead]
        n = len(objs)
        if n < 2:
            return
        X = np.array([o.x for o in objs])
        Y = np.array([o.y for o in objs])
        R = np.array([math.hypot(o.length, o.width) / 2 for o in objs])
        dx = X[:, None] - X[None, :]
        dy = Y[:, None] - Y[None, :]
        close = (dx * dx + dy * dy) < (R[:, None] + R[None, :]) ** 2
        ii, jj = np.nonzero(np.triu(close, 1))
        pairs = set()
        for i, j in zip(ii, jj):
            a, b = objs[i], objs[j]
            if isinstance(a, Ped) and isinstance(b, Ped):
                continue
            if self._multilevel and self.levels_apart(a, b):
                continue
            if self.replay is not None and "real" in getattr(a, "flags", ()) and "real" in getattr(b, "flags", ()) \
                    and "reactive" not in a.flags and "reactive" not in b.flags:
                continue
            if obb_overlap((a.x, a.y, a.h, a.length, a.width), (b.x, b.y, b.h, b.length, b.width)):
                key = (min(a.id, b.id), max(a.id, b.id))
                pairs.add(key)
                if key in self._colliding_pairs:
                    continue
                self._on_collision(a, b)
        self._colliding_pairs = pairs

    def _on_collision(self, a, b):
        t = self.t
        if getattr(a, "is_ego", False) or getattr(b, "is_ego", False):
            ego, other = (a, b) if getattr(a, "is_ego", False) else (b, a)
            info = self.classify_ego_collision(ego, other)
            self.ego_collisions.append(info)
            self.event("collision", f"COLLISION with {info['other_kind']} #{other.id}: {info['category']}")
            other.crashed_at = t
            self._stop_crashed(other)
            return
        self.npc_collisions += 1
        ego = self.ego
        self.npc_collision_log.append({
            "t": round(t, 2), "ids": [a.id, b.id], "kinds": [getattr(a, "kind", "ped"), getattr(b, "kind", "ped")],
            "lanes": [getattr(getattr(o, "lane", None), "id", None) for o in (a, b)],
            "v": [round(getattr(o, "v", 0.0), 2) for o in (a, b)],
            "x": round(a.x, 1), "y": round(a.y, 1),
            "ego_dist": round(math.hypot(a.x - ego.x, a.y - ego.y), 1)})
        del self.npc_collision_log[:-200]
        for o in (a, b):
            o.crashed_at = t
            self._stop_crashed(o)

    @staticmethod
    def _stop_crashed(o):
        """Impact kills the crashed agent's motion: it must not keep sliding through what it hit."""
        if getattr(o, "is_ego", False):
            return
        o.v = 0.0
        if hasattr(o, "a"):
            o.a = 0.0
        if hasattr(o, "d_rate"):
            o.d_rate = 0.0
        if hasattr(o, "vx"):
            o.vx = o.vy = 0.0

    def _junction_path(self, v):
        """(turn path, distance along it) a vehicle is on, has only just left, or is entering — else None."""
        lanes = self.map.lanes
        ln = v.lane
        if turn_path(ln):
            return ln, v.s
        if v.s < v.length and v.last_lane_id:
            p = lanes.get(v.last_lane_id)
            if p is not None and turn_path(p) and ln.id in p.successors:
                return p, p.length + v.s
        if v.route and ln.length - v.s - v.length / 2 < 2.0:
            c = lanes.get(v.route[0])
            if c is not None and turn_path(c) and c.id in ln.successors:
                return c, v.s - ln.length
        return None

    def _ego_priority(self, ego, other):
        """Who had to give way where the two met, by the rules of the road: True = the other, False = the
        ego, None = the rules do not say. Signals (the colour each entered on; a permissive left yields;
        on the same green the turning one yields to the one going straight), then signs and road rank
        (Lane.control / Lane.pri; at an all-way stop whoever stopped first), then merging order (the one
        nearer the joining point goes first)."""
        if not isinstance(other, Vehicle):
            return None
        je, jo = self._junction_path(ego), self._junction_path(other)
        if je is None or jo is None or je[0] is jo[0]:
            return None
        (pe, se), (po, so) = je, jo
        if not ((pe.node is not None and pe.node == po.node) or (pe.signal is not None and pe.signal == po.signal)
                or any(c[2] == po.id for c in self.conflicts(pe.id))):
            return None
        t = self.t
        if pe.signal is not None and po.signal == pe.signal:
            sig = self.map.signals[pe.signal]
            ce = sig.color(pe.phase, t - max(se, 0.0) / max(ego.v, 3.0))
            co = sig.color(po.phase, t - max(so, 0.0) / max(other.v, 3.0))
            if (ce == "R") != (co == "R"):
                return co == "R"
            if ce == "R":
                return None
            if (ce == "FY") != (co == "FY"):
                return co == "FY"
        elif pe.signal is None and po.signal is None:
            if pe.pri != po.pri:
                return pe.pri > po.pri
            if pe.control == "stop" and po.control == "stop" and ego.stop_t >= 0 and other.stop_t >= 0 \
                    and ego.stop_t != other.stop_t:
                return ego.stop_t < other.stop_t
        else:
            return None
        te, to = pe.movement in ("left", "right"), po.movement in ("left", "right")
        if te != to:
            return to  # same green / same rank: turning gives way to straight on
        if set(pe.successors) & set(po.successors):
            de, do = pe.length - se, po.length - so  # merging into one lane: nearer the joining point first
            if abs(de - do) > 1.0:
                return de < do
        return None

    def _brake_cause(self, ego) -> bool:
        """Is there something on the road ahead of the ego to brake for (a body in its path, a red or
        yellow light, a stop / yield line)?"""
        gap, lv, _ = self._npc_lead(ego)[:3]
        if gap is not None and (gap < 6.0 + 2.0 * ego.v or (ego.v > lv and gap / (ego.v - lv) < 4.0)):
            return True
        if ego.route:
            conn = self.map.lanes.get(ego.route[0])
            if conn is not None and ego.lane.length - ego.s < 12.0 + ego.v * ego.v / 6.0:
                if conn.signal is not None and self.signal_color(conn) in ("R", "Y"):
                    return True
                if conn.signal is None and conn.control in ("stop", "yield"):
                    return True
        return False

    def classify_ego_collision(self, ego, other):
        """Who is responsible for a collision with the ego. The default is the ego ("at_fault"); it is let
        off only for a stated reason that the geometry *and* the history bear out:
          rear_ended                 struck from behind — unless it had just changed lane into the other's
                                     path (last 3 s) or had just braked hard with nothing to brake for
          head_on_by_wrong_way       a wrong-way driver, head on
          sideswiped_by_lane_changer a vehicle (not a person or a bike) moving over into the ego's side
                                     while the ego kept its lane
          hit_while_stopped          the ego had been standing for at least a second
          struck_from_side /         the other had to give way (signal, sign, road rank, merging order — see
          struck_by_merging          _ego_priority) and drove into the ego / across its path
          struck_while_creeping      the ego was nearly stopped in its lane and the other did the closing
        `why` says what decided it; `row` is who had priority (True = the ego) where the rules say."""
        t = self.t
        dx, dy = other.x - ego.x, other.y - ego.y
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        along = dx * ch + dy * sh
        lat = -dx * sh + dy * ch
        kind = getattr(other, "kind", "ped")
        person = isinstance(other, Ped) or kind in ("ped", "child")
        ov = getattr(other, "v", 0.0)
        ovx, ovy = getattr(other, "vx", None), getattr(other, "vy", None)
        if ovx is None:
            oh = getattr(other, "h", 0.0)
            ovx, ovy = ov * math.cos(oh), ov * math.sin(oh)
        L, Lo = ego.length, getattr(other, "length", 0.5)
        rel_h = abs((getattr(other, "h", 0.0) - ego.h + math.pi) % (2 * math.pi) - math.pi)
        into_us = (ovx * -sh + ovy * ch) * (-1.0 if lat > 0 else 1.0)  # its sideways speed towards the ego
        beside = abs(along) < max(L, Lo) / 2 and abs(lat) > 0.8
        ego_moved_over = ego.in_lane_change or t - ego.lc_last < 3.0
        # the ego's own sideways move of the last second, if any, was towards the other's side (moving
        # away from a car that then follows it over and hits its flank is not moving into it)
        ego_towards = (ego.in_lane_change or t - ego.lc_last <= 1.0) and \
            (ego.lc_last_dir is None or (ego.lc_last_dir == "left") == (lat > 0))
        stood = ego.v < 0.3 and ego.stopped_since >= 0 and t - ego.stopped_since >= 1.0
        cat, why, row = "at_fault", "", None
        if along < -L / 2 + 0.3 and ego.v < ov + 0.5:
            if ego_moved_over:
                why = "ego had just changed lane into its path"
            elif t - ego.hard_brake_t < 2.0 and not stood and not self._brake_cause(ego):
                why = "ego braked hard with nothing to brake for"
            else:
                cat = "rear_ended"
        elif rel_h > 2.3 and ov > 1.0 and "wrongway" in getattr(other, "flags", ()):
            cat = "head_on_by_wrong_way"
        elif beside and not person and kind != "bike" and not ego_towards and (
                (isinstance(other, Vehicle) and (other.in_lane_change or t - other.lc_last < 0.5))
                or (isinstance(other, Actor) and into_us > 0.3)):
            cat = "sideswiped_by_lane_changer"
        elif stood:
            cat = "hit_while_stopped"
        else:
            row = self._ego_priority(ego, other)
            ahead = along > L / 2 - 0.5  # the ego's own front is what met it
            if row and ov > 1.5 and not ego.in_lane_change and (not ahead or (rel_h > 0.6 and ov > 3.0)):
                cat = "struck_from_side" if 0.6 < rel_h < math.pi - 0.6 else "struck_by_merging"
                why = "the other had to give way"
            elif row is False:
                why = "ego had to give way"
            elif person and ego.v > 3.0 and along < L / 2 - 1.0 and into_us > 0.3 and not ego.in_lane_change \
                    and not turn_path(ego.lane) and getattr(other, "crosswalk", None) is None:
                cat = "struck_from_side"  # walked into the flank of a passing car, away from any crossing
                why = "walked into the ego's side"
            elif not ego.in_lane_change and ego.v < 3.0:
                # nearly stopped in our own lane: who did the closing? (velocity components towards the other)
                dist = max(math.hypot(dx, dy), 1e-3)
                ux, uy = dx / dist, dy / dist
                if -(ovx * ux + ovy * uy) > ego.v * (ch * ux + sh * uy) + 1.0:
                    cat = "struck_while_creeping"
        return {"t": round(t, 2), "other_id": other.id, "other_kind": kind, "category": cat,
                "why": why, "row": row,
                "ego_v": round(ego.v, 2), "other_v": round(ov, 2),
                "other_flags": sorted(getattr(other, "flags", set())),
                "x": round(ego.x, 1), "y": round(ego.y, 1)}

    def _space_free(self, ln, r):
        """No body within r m of a lane's start point (lanes from other roads / ramps can overlap there)."""
        x, y, _ = ln.poly.at(0.0)
        x, y = float(x), float(y)
        for o in list(self.vehicles.values()) + list(self.actors.values()):
            if (o.x - x) ** 2 + (o.y - y) ** 2 < (r + o.v) ** 2:  # ...nor one that gets there within a second
                return False
        return True

    GRIDLOCK_S = 60.0

    def _held_by_light(self, v: Vehicle) -> bool:
        """Standing at the line of a junction whose signal is against it, or has only just changed (a
        legal wait, however long the red). Standing somewhere back along the road is not that."""
        conn = self.map.lanes[v.route[0]] if v.route else None
        if conn is None or conn.signal is None or v.lane.length - v.s - v.length / 2 > 8.0:
            return False
        sig = self.map.signals[conn.signal]
        return sig.color(conn.phase, self.t) in ("R", "Y") or sig.color(conn.phase, self.t - 4.0) in ("R", "Y")

    def _check_gridlock(self):
        """Vehicles that have stood still for a long time for no reason the road gives (no red light, not
        broken down or crashed, not queued behind one that is) are a traffic deadlock. They are never
        removed quietly: each deadlocked queue is counted and logged once, with what blocks its head, in
        `self.gridlock` — the watcher (eval/overseer.py) reports it; the deadlock is a bug to fix."""
        t = self.t
        for vid in [k for k in self._gridlocked if k not in self.vehicles or self.vehicles[k].v > 0.5]:
            del self._gridlocked[vid]
        # How long each standing vehicle has stood *with no signal against it*. Time at a red light is a
        # legal wait however long it lasts — and so is the red that follows a green on which it could not
        # go: a left turn on a flashing yellow arrow gets no gap in rush-hour traffic, stands through the
        # next red too and goes on its green arrow, well over a minute after it stopped. Only the time it
        # was free to go and did not counts towards a deadlock.
        free = self._free_wait
        dt_chk = min(max(t - self._free_wait_t, 0.0), 5.0)
        self._free_wait_t = t
        for vid in [k for k in free if k not in self.vehicles or self.vehicles[k].stopped_since < 0]:
            del free[vid]
        for v in self.vehicles.values():
            if v.stopped_since >= 0 and not self._held_by_light(v):
                free[v.id] = free.get(v.id, 0.0) + min(dt_chk, t - v.stopped_since)
        heads: dict[int, list] = {}
        for v in self.vehicles.values():
            if v.stopped_since < 0 or t - v.stopped_since < self.GRIDLOCK_S or v.is_ego or v.scripted:
                continue
            if v.crashed_at >= 0 or v.stall_until > t or "real" in v.flags:
                continue
            head = v
            for _ in range(40):  # walk up the queue it stands in
                lead = self.lane_leader(head.lane.id, head.s, head, 30.0)
                if lead is None or lead[1].v > 0.5 or lead[0] - head.s - (lead[1].length + head.length) / 2 > 12.0:
                    break
                head = lead[1]
            if head.crashed_at >= 0 or head.stall_until > t or head.scripted or self._held_by_light(head):
                continue
            if head.stopped_since < 0 or free.get(head.id, 0.0) < self.GRIDLOCK_S:
                continue
            heads.setdefault(head.id, [head, 0])[1] += 1
        self.stuck_now = sum(n for _, n in heads.values())  # vehicles standing long, away from any red
        lanes = self.map.lanes
        for hid, (head, n) in heads.items():
            if hid in self._gridlocked:
                continue
            # who blocks whom: a closed chain = cars blocking each other; a chain that ends at a red
            # light, a breakdown or a moving vehicle is an ordinary wait
            chain, cur, why = [head.id], head, ("behind_ego" if head.is_ego else None)
            for _ in range(0 if head.is_ego else 10):
                ob = self._npc_lead(cur)[2]
                if ob is None:
                    break
                if not isinstance(ob, Vehicle):
                    why = "pedestrian" if isinstance(ob, Ped) or ob.kind in ("ped", "child") else "object"
                    chain.append(f"{why}:{ob.id}")
                    if getattr(ob, "v", 0.0) > 0.2 or ob.crashed_at >= 0:
                        why = "ok"
                    break
                if ob.id in chain:
                    why = "cycle"
                    break
                chain.append(ob.id)
                if ob.v > 0.5 or ob.crashed_at >= 0 or ob.stall_until > t or self._held_by_light(ob) \
                        or ob.stopped_since < 0 or t - ob.stopped_since < 20.0:
                    why = "ok"
                    break
                if ob.is_ego:
                    why = "behind_ego"
                    break
                cur = ob
            if why == "ok":
                continue
            if why is None:
                ln = cur.lane
                nxt = lanes[cur.route[0]] if cur.route else None
                if not ln.successors:
                    why = "lane_end"  # cannot get out of a lane that ends
                elif turn_path(ln):
                    why = "in_junction"
                elif nxt is not None and turn_path(nxt) and ln.length - cur.s - cur.length / 2 < 8.0:
                    why = "no_gap"  # at its line, never getting a turn
                else:
                    why = "mid_block"
            if why == "no_gap" and free.get(cur.id, 0.0) < 2.0 * self.GRIDLOCK_S:
                nx_ = lanes[cur.route[0]] if cur.route else None
                if nx_ is not None and nx_.signal is None and nx_.control is not None:
                    # at a stop / yield sign with nothing in front of it, waiting its turn: on a busy
                    # street in rush hour that takes over a minute (and then there are people on the
                    # crossing). Two minutes of it is no longer a wait — the same patience the watcher
                    # gives someone on foot waiting for a gap.
                    continue
            self._gridlocked[hid] = t
            ego = self.ego
            self.gridlock_count += 1
            self.gridlock.append({
                "t": round(t, 2), "id": head.id, "kind": head.kind, "lane": head.lane.id, "s": round(head.s, 1),
                "x": round(head.x, 1), "y": round(head.y, 1), "stopped_s": round(t - head.stopped_since, 1),
                "free_s": round(free.get(head.id, 0.0), 1),
                "queue": n, "why": why, "chain": chain, "cycle": why == "cycle",
                "in_junction": turn_path(head.lane), "head_is_ego": head.is_ego,
                "ego_dist": round(math.hypot(head.x - ego.x, head.y - ego.y), 1)})
            del self.gridlock[:-200]

    def _cleanup_and_spawn(self):
        t = self.t
        # (a vehicle that has stood still for a long time is NOT removed: see _check_gridlock)
        for vid in [k for k, v in self.vehicles.items() if not v.is_ego and (
                v.dead or (v.crashed_at >= 0 and t - v.crashed_at > 6.0))]:
            del self.vehicles[vid]
        for pid in [k for k, p in self.peds.items() if p.dead or (p.crashed_at >= 0 and t - p.crashed_at > 4.0)]:
            del self.peds[pid]
        for aid in [k for k, a in self.actors.items() if a.dead]:
            del self.actors[aid]
        if self._bubble and self.tick % 10 == 0:
            b = self._bubble
            ex, ey = self.ego.x, self.ego.y
            for vid in [k for k, v in self.vehicles.items() if not v.is_ego
                        and (v.x - ex) ** 2 + (v.y - ey) ** 2 > b["r_drop"] ** 2]:
                del self.vehicles[vid]
            for pid in [k for k, p in self.peds.items() if (p.x - ex) ** 2 + (p.y - ey) ** 2 > (b["ped_r"] + 80) ** 2]:
                del self.peds[pid]
            if self.tick % 40 == 0:
                self._bubble_update()
            self._rebuild_occ()
            rng = self.rng
            for _ in range(4):
                if self._count("veh") >= self._bubble_target:
                    break
                got = self._bubble_pick(b["r_min"])
                if got is None:
                    continue
                ln, s0 = got
                if self._clear(ln.id, s0, 16.0):
                    v_new = self._spawn_speed(ln, s0, ln.speed_limit * rng.uniform(0.5, 0.85))
                    if self._room_behind(ln, s0, v_new):
                        self._make_vehicle(ln, s0, v_new)
                        self._rebuild_occ()
            if self._count("bike") < self._bubble_bikes_target() and self.tick % 20 == 0:
                if self._bubble_bike(b["r_min"]) is not None:
                    self._rebuild_occ()
            for _ in range(6):
                if len(self.peds) >= self.cfg["peds"]:
                    break
                self._spawn_ped()
            return
        if self.tick % 10 == 0:
            self._rebuild_occ()
            rng = self.rng
            if self._count("veh") < self.cfg["cars"] and self.map.spawn_lanes:
                for _ in range(3):
                    ln = self.map.lanes[rng.choice(self.map.spawn_lanes)]
                    if self._clear(ln.id, 0.0, 22.0) and self._space_free(ln, 9.0):
                        v = ln.speed_limit * 0.85 if ln.kind != "ramp" else 20.0
                        self._make_vehicle(ln, 0.0, self._people_ahead_speed(ln, 0.0, v))
                        break
            if self._count("bike") < self.cfg["bikes"] and self.map.bike_spawn_lanes:
                ln = self.map.lanes[rng.choice(self.map.bike_spawn_lanes)]
                if self._clear(ln.id, 0.0, 10.0) and self._space_free(ln, 5.0):
                    self._make_vehicle(ln, 0.0, 4.5, "bike")
            if len(self.peds) < self.cfg["peds"]:
                self._spawn_ped()
