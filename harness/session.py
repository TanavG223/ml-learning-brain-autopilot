"""A driving session = the simulated world + the driving brain plugged into it + a referee (router for
arrivals / missed turns, law monitor). Used by the live server and the eval runner.

This is the only place where the two meet, and they meet as a car and a plug-in device do: the brain gets
the map data once and a sensor frame every planning tick (sim/bus.py: sense), and its answer — throttle,
lane change, turn signal, which way at the next fork — is applied to the car (sim/bus.py: act). The brain
never sees a simulator object and the simulator never calls brain code (tests/test_separation.py). By
default the brain runs in this process (fast, and tests can look inside it); FSD_BRAIN=process runs it
as its own program behind a pipe (brain/service.py) with exactly the same messages."""
from __future__ import annotations

import math
import time

import os

from laws.engine import LawMonitor
from sim import bus
from sim import scenarios as scn
from sim.agents import Actor
from sim.naive import LaneKeeper, NaiveDriver
from sim.nav import Route
from sim.sensors import CameraRig
from sim.world import DT, World, is_hw

from .eyes import MODES as SENSING
from .eyes import Eyes
from .link import open_brain

MPH = 0.44704

# what the driver can choose: mode -> (name shown, share of the limit it may go over, at most this many mph)
MODES = {"chill": ("Chill", 0.0, 0.0), "normal": ("Standard", 0.05, 3.0), "hurry": ("Hurry", 0.10, 6.0),
         "madmax": ("Mad Max", 0.15, 10.0), "assertive": ("Hurry", 0.10, 6.0)}


def _dp_keep(P, tol, Z=None):
    """Douglas-Peucker (iterative): mask of the points to keep. With heights Z, a point whose height is off
    the chord by more than tol is kept too (bridge ramps keep their shape)."""
    import numpy as np
    n = len(P)
    keep = np.zeros(n, bool)
    if n <= 3:
        keep[:] = True
        return keep
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        d = P[b] - P[a]
        L = float(np.hypot(*d)) or 1e-9
        seg = P[a + 1:b] - P[a]
        dist = np.abs(seg[:, 0] * d[1] - seg[:, 1] * d[0]) / L
        if Z is not None:
            t = np.clip((seg[:, 0] * d[0] + seg[:, 1] * d[1]) / (L * L), 0.0, 1.0)
            dist = np.maximum(dist, np.abs(Z[a + 1:b] - (Z[a] + (Z[b] - Z[a]) * t)))
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = a + 1 + k
            keep[m] = True
            stack += [(a, m), (m, b)]
    return keep


def _dp(pts, tol):
    import numpy as np
    P = np.asarray(pts, float)
    return P[_dp_keep(P, tol)]


_PACKED: dict[str, dict] = {}  # map cache tag -> its packed json (never altered: callers get a shallow copy)


def _compact_map(m: dict) -> dict:
    """Whole-city maps are ~25x a downtown map: send the browser simplified geometry (same look)."""
    import numpy as np

    def r1(P):
        return np.round(np.asarray(P, float), 1).tolist()

    def r2z(Z):
        return np.round(np.asarray(Z, float), 2).tolist()

    out = dict(m)

    def ring(sf, tol):
        P = np.asarray(sf["poly"], float)
        Z = np.asarray(sf["z"], float) if sf.get("z") is not None else None
        o = {**sf}
        if len(P) <= 4:
            return o
        sp = sf.get("split")
        if sp is not None and 2 <= sp <= len(P) - 2:
            # ribbon: simplify each side on its own so the four corners always survive
            A, B = np.arange(0, sp), np.arange(sp, len(P))
            ka = A[_dp_keep(P[A], tol, None if Z is None else Z[A])]
            kb = B[_dp_keep(P[B], tol, None if Z is None else Z[B])]
            sel = np.concatenate([ka, kb])
            o["poly"] = r1(P[sel])
            if Z is not None:
                o["z"] = r2z(Z[sel])
            o["split"] = int(len(ka))
            return o
        k = int(np.argmax(np.hypot(*(P - P[0]).T)))  # split the closed ring at its farthest point
        idx = np.arange(len(P))
        ia = idx[:k + 1]
        ib = np.append(idx[k:], 0)
        ka = ia[_dp_keep(P[ia], tol, None if Z is None else Z[ia])][:-1]
        kb = ib[_dp_keep(P[ib], tol, None if Z is None else Z[ib])][:-1]
        sel = np.concatenate([ka, kb])
        o["poly"] = r1(P[sel])
        if Z is not None:
            o["z"] = r2z(Z[sel])
        if "split" in sf:
            o["split"] = int(np.searchsorted(sel, sf["split"]))
        return o

    def line(rec, key, tol):
        P = np.asarray(rec[key], float)
        Z = np.asarray(rec["z"], float) if rec.get("z") is not None else None
        kp = _dp_keep(P, tol, Z)
        o = {**rec, key: r1(P[kp])}
        if Z is not None:
            o["z"] = r2z(Z[kp])
        if rec.get("g") is not None:  # ground under a bridge edge: stays in step with its points
            o["g"] = r2z(np.asarray(rec["g"], float)[kp])
        return o

    out["surfaces"] = [ring(sf, 0.15) for sf in m["surfaces"]]
    out["marks"] = [line(mk, "pts", 0.1) for mk in m["marks"]]
    out["decks"] = [line(dk, "pts", 0.1) for dk in m.get("decks", [])]
    out["lanes"] = [line(ln, "pts", 0.5) for ln in m["lanes"] if ln["kind"] != "connector"]
    seen: dict[str, list] = {}
    labels = []
    for lb in m.get("labels", []):
        near = seen.setdefault(lb["text"], [])
        if any((lb["x"] - x) ** 2 + (lb["y"] - y) ** 2 < 300.0 ** 2 for x, y in near):
            continue
        near.append((lb["x"], lb["y"]))
        labels.append(lb)
    out["labels"] = labels
    return out


class Session:
    def __init__(self, map_name="city", stress="normal", seed=None, scenario=None, driver="planner",
                 params=None, state=None, weather="clear"):
        self.scenario = None
        self.journal = None  # brain2.journal.Journal when the 2nd brain is listening
        self.driver = driver if driver in ("planner", "naive", "lanekeeper", "oracle") else "planner"
        if scenario is not None:
            road = scn.REGISTRY[scenario]["road"]
            map_name, stress = ("highway" if road == "highway" else "city"), "scenario"
        self.world = World(map_name, stress, seed, weather=weather)
        self.brain = open_brain(bus.hello(self.world), os.environ.get("FSD_BRAIN", "inproc"))
        self._lc_request = None  # the lane change the driver asked for, as the brain last reported it
        self._lc_new = None      # ...a fresh request not yet handed over
        self.brake_from = None   # the braking oracle in whole drives (eval/oversee.py): full brakes from this moment on
        self._cond = {}          # the brain's weather / grip belief, as last reported
        self.naive = (LaneKeeper if self.driver == "lanekeeper" else NaiveDriver)(self.world)
        # perception: "cameras" = plan only on what the 4-camera rig can see (occlusion, FOV, range);
        # "truth" = privileged ground truth (for A/B comparison)
        self.perception = os.environ.get("FSD_PERCEPTION", "cameras")
        if self.perception not in SENSING:
            self.perception = "cameras"
        self.rig = CameraRig(seed=self.world.seed)
        self.eyes = Eyes(self)  # what the brain's sensor messages are made from in each mode (harness/eyes.py)
        self.tour = False
        self._tour_i = 0
        self.leave_ok = False  # the tour may drive off the map (the live simulation: on to the next world)
        self.left_map = False  # it has: the road ends here, and nowhere on this map can be reached from it
        self._onward_c: dict[str, bool] = {}
        self._next_tour_lc = 25.0
        self.tour_lc = False
        # traffic-law pack: explicit choice, else the real location's state for OSM maps, else generic
        if state is None and str(map_name).startswith("osm:"):
            try:
                from sim.maps.osm import LOCATIONS
                state = LOCATIONS.get(map_name[4:], {}).get("state")
            except Exception:
                state = None
        if state is None and str(map_name).startswith("real:"):
            from sim.real_traffic import SITES
            state = SITES.get(map_name[5:], {}).get("state")
        self.laws = self._make_laws(state)
        self._law_tolerance()
        self.profile = "normal"
        self.speed_offset = 0.0
        self.manual = False
        self.throttle = 0.0
        self.user_dest = None
        self.route: Route | None = None
        self.roam = True
        self.plan: dict | None = None
        self.distance_m = 0.0
        self.interventions = 0
        self.arrivals = 0
        self.missed_turns = 0  # lane hand-overs after which the route got much longer (see _note_missed_turn)
        self.paused = False
        self.sim_speed = 1.0
        self._throttle_at = 0.0
        self._route_cache: dict[str, Route] = {}
        self._roam_i = self.world.rng.randrange(100)
        if scenario is not None:
            import random as _r
            self.scenario, dest = scn.setup(self.world, scenario, _r.Random(self.world.seed), params)
            self.route = Route(self.world.map, dest)
            self.user_dest = dest
            self.roam = False
            self.world.event("warn", f"Scenario: {self.scenario.name} — driver: {self.driver}")
        else:
            self._pick_roam()

    # ------------------------------------------------------------ routing
    def _route_for(self, dest):
        r = self._route_cache.get(dest.id)
        if r is None:
            r = self._route_cache[dest.id] = Route(self.world.map, dest)
        return r

    def _onward(self, d) -> bool:
        """Can one drive on from this trip end, or is it the last stretch of a road that leaves the map?"""
        ok = self._onward_c.get(d.id)
        if ok is None:
            ok = self._onward_c[d.id] = any(self._route_for(o).cost(d.lane, d.s) < float("inf")
                                            for o in self.world.map.destinations if o is not d)
        return ok

    def _check_left(self):
        """Out at the edge of the map: the lane ends, no lane beside it goes on, no trip end can be reached."""
        ego, lanes = self.world.ego, self.world.map.lanes
        ln = ego.lane
        if ln.length - ego.s > 60.0 or ln.successors or self.world.replay is not None:
            return
        for side in ("left", "right"):
            q = getattr(ln, side)
            while q is not None:
                if lanes[q].successors:
                    return
                q = getattr(lanes[q], side)
        self.left_map = True
        self.world.event("info", "Reached the edge of the map")

    def _pick_roam(self):
        m = self.world.map
        ego = self.world.ego
        dests = m.destinations
        if self.world.replay is not None:  # recorded section: drive on in whatever lane we are in
            k = self._real_lane_k()
            self.route = self._route_for(next(d for d in dests if d.id == f"d_end_{k}"))
            self.roam = True
            return
        if self.world.map_name == "highway" or (
                self.world.map_name == "metro" and is_hw(ego.lane)
                                                 and ego.lane.id != "ramp_off_3"):
            cands = [d for d in dests if d.id == "d_end" or (self.world.map_name == "metro"
                                                              and d.id.startswith("d_exit"))]
        else:
            cands = [d for d in dests]
            if self.world.map_name.startswith("osm:"):  # (a road off the map only when nothing else is left)
                i = self._roam_i % max(len(cands), 1)
                cands = cands[i:] + cands[:i]
                cands.sort(key=lambda d: not self._onward(d))
                for d in cands:
                    r = self._route_for(d)
                    if r.cost(ego.lane.id, ego.s) < float("inf") and not r.arrived(ego.lane.id, ego.s):
                        self._roam_i += 1
                        self.route, self.roam = r, True
                        return
                self.route = None
                return
        for k in range(len(cands)):
            d = cands[(self._roam_i + k) % len(cands)]
            r = self._route_for(d)
            if r.cost(ego.lane.id, ego.s) < float("inf") and not r.arrived(ego.lane.id, ego.s):
                self._roam_i += k + 1
                self.route = r
                self.roam = True
                return
        self.route = None

    def start_on_ramp(self, rng) -> bool:
        """Put the ego on a real on-ramp (entered from a city street) with a freeway trip end: every such
        drive starts with a merge onto the interstate. Traffic is re-seeded around the new start."""
        w = self.world
        lanes = w.map.lanes
        fw_dests = [d for d in w.map.destinations if d.id.startswith("d_exit_fw_")]
        if not fw_dests:
            return False
        ramps = []
        for ln in lanes.values():
            if ln.kind != "drive" or not ln.freeway or ln.speed_limit >= 49 * MPH or ln.length < 25.0:
                continue
            # entered from the street grid: some predecessor (or its predecessor across a junction) isn't freeway
            preds = [lanes[p] for p in ln.predecessors]
            if any(not p.freeway for p in preds):
                ramps.append(ln)
        rng.shuffle(ramps)
        for ln in ramps:
            dests = [d for d in fw_dests if self._route_for(d).cost(ln.id, 8.0) < float("inf")]
            if not dests:
                continue
            s0 = min(10.0, ln.length / 3)
            if not w._spot_free(ln, s0, rv=9.0, rp=3.0):
                continue
            ego = w.ego
            ego.lane, ego.s, ego.v, ego.d, ego.d_dot = ln, s0, min(9.0, ln.speed_limit * 0.6), 0.0, 0.0
            ego.lc_T, ego.lc_dir, ego.route = 0.0, None, []
            ego.update_pose()
            if getattr(w, "_bubble", None):  # traffic lives around the ego: re-seed it here
                for vid in [k for k, v in w.vehicles.items() if not v.is_ego]:
                    del w.vehicles[vid]
                w.peds.clear()
                w._bubble_update()
                w._populate()
                w._rebuild_arrays()
            self.set_destination(rng.choice(dests).id)
            w.event("info", f"Merge test: starting on {ln.road} onto the freeway")
            return True
        return False

    def _real_lane_k(self):
        ego = self.world.ego
        k = int(ego.lane.id.split(":")[2])
        return min(k, self.world.replay.nmain - 1)

    def set_destination(self, dest_id):
        w = self.world
        if dest_id is None:
            self.user_dest = None
            self._pick_roam()
            w.event("info", "Destination cleared — free roam")
            return
        d = next((d for d in w.map.destinations if d.id == dest_id), None)
        if d is None:
            w.event("warn", f"Unknown destination {dest_id}")
            return
        r = self._route_for(d)
        if r.cost(w.ego.lane.id, w.ego.s) == float("inf"):
            w.event("warn", f"No route to {d.name} from here")
            return
        self.user_dest = d
        self.route = r
        self.roam = False
        w.event("info", f"Navigating to {d.name}")

    def exit_command(self, action):
        w = self.world
        if not w.ego.lane.id.startswith(("hw", "ramp_on")):
            w.event("warn", "Exit commands apply on the highway")
            return
        ego = w.ego
        exits = sorted([d for d in w.map.destinations if d.id.startswith("d_exit_")], key=lambda d: d.x)
        ahead = [d for d in exits if d.x > ego.x + 250 and self._route_for(d).cost(ego.lane.id, ego.s) < float("inf")]
        if action == "take":
            if not ahead:
                w.event("warn", "No reachable exit ahead")
                return
            self.set_destination(ahead[0].id)
        else:
            cur = self.route.dest if self.route else None
            if cur is not None and cur.id.startswith("d_exit_"):
                later = [d for d in ahead if d.x > cur.x]
                self.set_destination(later[0].id if later else "d_end")
                w.event("info", f"Skipping {cur.name}")
            elif ahead:
                later = ahead[1:]
                self.set_destination(later[0].id if later else "d_end")
            else:
                self.set_destination("d_end")

    # ------------------------------------------------------------ commands
    def _make_laws(self, state):
        try:
            return LawMonitor(self.world, state=state) if state else LawMonitor(self.world)
        except Exception as e:  # unknown state code: fall back to the generic US rules
            self.world.event("warn", f"No law pack for {state!r}: {e}")
            return LawMonitor(self.world)

    def command(self, msg: dict):
        w = self.world
        cmd = msg.get("cmd")
        if cmd == "state":
            code = msg.get("value")
            code = str(code).upper() if code else None
            self.laws = self._make_laws(code)
            self._law_tolerance()
            w.event("info", f"Traffic laws: {self.laws.ruleset}")
            return
        if cmd == "weather":
            from sim.weather import KINDS, LABEL, Weather, map_bbox
            name = msg.get("value")
            if name in KINDS:
                w.weather = Weather(name, w.seed + int(w.t * 10), map_bbox(w.map))
                w.event("info", f"Weather: {LABEL.get(name, name)}")
            return
        if cmd == "set_destination":
            self.set_destination(msg.get("id"))
        elif cmd == "lane_change":
            d = msg.get("dir")
            if d not in ("left", "right"):
                return
            if self.manual:
                if w.ego.start_lane_change(d, w.map.lanes, 3.0):
                    w.event("info", f"Driver lane change {d}")
                else:
                    w.event("warn", f"No lane to the {d}")
            else:
                nb = w.ego.lane.left if d == "left" else w.ego.lane.right
                if not nb:
                    w.event("warn", f"No lane to the {d}")
                else:
                    self._lc_request = self._lc_new = (d, w.t + 12.0)
                    w.event("info", f"Lane change {d} requested — checking gap")
        elif cmd == "exit":
            self.exit_command(msg.get("action", "take"))
        elif cmd == "profile":
            if msg.get("value") in MODES:
                self.profile = msg["value"]
                self._law_tolerance()
                w.event("info", f"Driving mode: {MODES[self.profile][0]}")
        elif cmd == "speed_offset":
            v = float(msg.get("value", 0.0))
            v = max(-0.2, min(0.2, v))
            self.speed_offset = v
            self._law_tolerance()
        elif cmd == "takeover":
            on = bool(msg.get("on"))
            if on and not self.manual:
                self.interventions += 1
                w.event("warn", "Driver takeover — manual control")
            elif not on and self.manual:
                w.event("info", "Autopilot engaged")
            self.manual = on
            self.throttle = 0.0
        elif cmd == "manual":
            self.throttle = max(-1.0, min(1.0, float(msg.get("throttle", 0.0))))
            self._throttle_at = time.monotonic()
        elif cmd == "tour_lc":
            self.tour_lc = bool(msg.get("on"))
        elif cmd == "tour":
            self.tour = bool(msg.get("on"))
            w.event("info", "Tour mode on: auto destinations" if self.tour else "Tour mode off")
            if self.tour:
                self._next_tour_dest()
        elif cmd == "perception":
            if msg.get("value") in SENSING:
                self.perception = msg["value"]
                w.event("info", "Perception: " + {
                    "cameras": "4 cameras (occlusion, FOV, range)",
                    "degraded": "4 cameras with real-world delay, noise, misses and false alarms",
                    "pixels": "4 camera pictures through the detector (nothing else)",
                    "truth": "ground truth (privileged, for comparison)"}[self.perception])
        elif cmd == "pause":
            self.paused = bool(msg.get("on"))
        elif cmd == "sim_speed":
            self.sim_speed = max(0.25, min(8.0, float(msg.get("value", 1.0))))

    # ------------------------------------------------------------ stepping
    def step(self):
        w = self.world
        ego = w.ego
        if self.manual and self.throttle != 0.0 and time.monotonic() - self._throttle_at > 0.4:
            self.throttle = 0.0  # key released / client stopped sending
        # demo-only: random "driver asked for a lane change" pokes. Off by default — they look like the
        # car changing lanes for no reason (it isn't the brain's choice). Enable with {"cmd":"tour_lc","on":true}.
        if self.tour and self.tour_lc and not self.manual and w.t >= self._next_tour_lc and self.scenario is None:
            self._next_tour_lc = w.t + w.rng.uniform(18.0, 35.0)
            if ego.lane.kind == "drive" and not self._lc_request:
                opts = [d for d, nb in (("left", ego.lane.left), ("right", ego.lane.right))
                        if nb and w.map.lanes[nb].aux is None]
                if opts:
                    self.command({"cmd": "lane_change", "dir": w.rng.choice(opts)})
        if self.driver in ("naive", "lanekeeper") and not self.manual:
            ids = self.rig.update(w) if self.perception != "truth" else None
            w.cues = self.rig.cues if self.perception != "truth" else None
            with w.perceived_view(ids):
                self.plan = self.naive.step(self.route)
        elif w.tick % 2 == 0 or self.plan is None:
            if self.route is None or self.route.cost(ego.lane.id, ego.s) == float("inf"):
                if self.user_dest is not None and self.route is not None:
                    w.event("warn", f"Missed route to {self.user_dest.name} — rerouting")
                    if self._route_for(self.user_dest).cost(ego.lane.id, ego.s) == float("inf"):
                        self.user_dest = None
                if self.user_dest is None:
                    self._pick_roam()
                if self.route is None and self.scenario is None and not self.left_map:
                    self._check_left()
            frame = self.eyes.frame(self.perception)
            out = self.brain.tick({"frame": frame, "dest": self._dest_data(), "profile": self.profile,
                                   "speed_offset": self.speed_offset,
                                   "manual_throttle": self.throttle if self.manual else None,
                                   "lc_request": self._lc_new})
            self._lc_new = None
            bus.act(w, out)
            self.plan = out["plan"]
            self._lc_request = tuple(out["lc_request"]) if out["lc_request"] else None
            self._cond = out["cond"] or self._cond
            if out.get("fallback"):
                self.fallbacks = getattr(self, "fallbacks", 0) + 1  # ticks driven by the minimal-risk stop
            last = w.ego_collisions[-1]["t"] if w.ego_collisions else None
            touching = False
            if last is not None and w.t - last < 30.0:
                # still in contact with what we hit? (bumper / parking sensors would say so)
                from sim.geometry import obb_overlap
                oid = w.ego_collisions[-1]["other_id"]
                ob = w.vehicles.get(oid) or w.actors.get(oid) or w.peds.get(oid)
                if ob is not None and not getattr(ob, "dead", False):
                    touching = obb_overlap((ego.x, ego.y, ego.h, ego.length + 0.4, ego.width + 0.3),
                                           (ob.x, ob.y, ob.h, getattr(ob, "length", 0.6), getattr(ob, "width", 0.6)))
            if last is not None and (w.t - last < 3.0 or touching) and not self.manual:
                # after an impact (felt by the car's own IMU): stop and stay stopped — don't keep
                # creeping into / dragging along what we hit
                ego.a_cmd = -8.0 if ego.v > 0.05 else -1.5
                self.plan = dict(self.plan, reason="Collision — stopped, securing the scene"
                                 + (" (still in contact)" if touching else ""))
            if self.manual and self.plan.get("min_ttc") is not None and self.plan["min_ttc"] < 1.2:
                ego.a_cmd = -8.0
                w.event("warn", "AEB: automatic emergency braking")
        if (self.driver == "oracle" and self.scenario is not None and self.scenario.onset_t is not None) or (
                self.brake_from is not None and w.t >= self.brake_from):
            ego.a_cmd = -8.0
        if self.journal is not None and w.tick % 2 == 0:
            self.journal.on_plan(self)  # the 2nd brain writes down what it's thinking (brain2/journal.py)
        x0, y0 = ego.x, ego.y
        route0 = self.route
        cost0 = route0.cost(ego.lane.id, ego.s) if route0 is not None else None
        w.step(DT)
        if route0 is not None and math.hypot(ego.x - x0, ego.y - y0) < 10:
            self._note_missed_turn(route0, cost0)
        self.distance_m += math.hypot(ego.x - x0, ego.y - y0) if math.hypot(ego.x - x0, ego.y - y0) < 10 else 0.0
        self.laws.step(self.plan)
        if self.scenario is not None:
            prev = self.scenario.status
            self.scenario.observe(w)
            if prev == "running" and self.scenario.status != "running":
                w.event("collision" if self.scenario.status == "collision" else "info",
                        f"Scenario {self.scenario.name}: {self.scenario.note}")
            return
        if w.replay is not None and not ego.in_lane_change and (
                self.route is None or self.route.dest.id != f"d_end_{self._real_lane_k()}"):
            self._pick_roam()  # the brain chose another lane (or a new lap began): the trip end follows
        if self.route is not None and self.route.arrived(ego.lane.id, ego.s):
            self.arrivals += 1
            w.event("info", f"Arrived at {self.route.dest.name}")
            dest_id = self.route.dest.id
            if w.replay is not None:
                w.replay.place_ego(w)  # back to the start of the recorded section, into a real gap
            elif w.map_name == "highway" or (w.map_name == "metro" and dest_id in ("d_exit_7", "d_exit_11", "d_end")):
                self._loop_highway()
            self.user_dest = None
            if self.tour:
                self._next_tour_dest()
            else:
                self._pick_roam()

    def _dest_data(self):
        """Where the driver wants to go, as the brain's navigation needs it (it routes on its own map)."""
        r = self.route
        if r is None:
            return None
        d = r.dest
        return {"id": d.id, "name": d.name, "lane": d.lane, "s": d.s, "x": d.x, "y": d.y}

    @property
    def planner(self):
        """The brain's planner, for tests and offline tools only (in-process brain); None when the brain
        runs as its own program. The session itself only ever talks to it through messages."""
        return getattr(self.brain, "planner", None)

    def close(self):
        self.brain.close()

    def _law_tolerance(self):
        """Tell the law monitor how far over the limit the driver chose to go: only more than that counts as
        speeding by the car (how far it really goes is the brain's decision, and less in bad conditions)."""
        _, share, top = MODES[getattr(self, "profile", "normal")]
        up = max(getattr(self, "speed_offset", 0.0), 0.0)
        self.laws.over = (share + up, min(top + (10.0 if up else 0.0), 10.0) * 0.44704)

    def _note_missed_turn(self, route, cost0):
        """The way to the destination just got much longer in one step: the ego missed its turn — it
        rolled past the last place to get into the lane for it, or into the wrong lane of the junction.
        Logged and counted, so the watcher and the stress reports can count detours."""
        w = self.world
        ego = w.ego
        cost1 = route.cost(ego.lane.id, ego.s)
        if cost0 == float("inf") or cost1 == float("inf") or cost1 - cost0 < 150.0:
            return
        self.missed_turns += 1
        w.event("warn", f"Missed turn — route to {route.dest.name} now {cost1 - cost0:.0f} m longer")

    def _next_tour_dest(self):
        """Tour: alternate city places and highway exits so every trip mixes both."""
        w = self.world
        ego = w.ego
        dests = w.map.destinations
        city = [d for d in dests if not d.id.startswith(("d_exit", "d_end"))]
        hw = [d for d in dests if d.id.startswith(("d_exit", "d_end"))]
        order = []
        for k in range(max(len(city), len(hw))):
            if hw:
                order.append(hw[(self._tour_i + k) % len(hw)])
            if city:
                order.append(city[(self._tour_i * 3 + k) % len(city)])
        if w.map_name.startswith("osm:"):  # a road off the map: the last trip of all, or none
            order.sort(key=lambda d: self._onward(d) == self.leave_ok)
        for d in order:
            r = self._route_for(d)
            if r.cost(ego.lane.id, ego.s) < float("inf") and not r.arrived(ego.lane.id, ego.s):
                self._tour_i += 1
                self.set_destination(d.id)
                return
        self._pick_roam()

    def _loop_highway(self):
        """After the ego leaves the highway, put it back at the start in the first clear spot."""
        w = self.world
        ego = w.ego
        w._rebuild_occ()
        for k in (1, 2, 0):
            lane = w.map.lanes[f"hw:0:{k}"]
            for s0 in (60.0, 120.0, 180.0, 240.0, 300.0):
                if all(abs(so - s0) > 45.0 for so, v in w._occ.get(lane.id, ()) if v is not ego):
                    ego.lane = lane
                    ego.s = s0
                    ego.d = ego.d_dot = 0.0
                    ego.lc_T = 0.0
                    ego.lc_dir = None
                    ego.v = min(ego.v, 22.0)
                    ego.route = []
                    ego.update_pose()
                    w.event("info", "Looping back to the start of the highway")
                    return True
        return False

    # ------------------------------------------------------------ export
    def ego_signal(self):
        """The next traffic signal that governs the ego's path (within 150 m)."""
        w = self.world
        ego = w.ego
        lanes = w.map.lanes
        if ego.lane.signal is not None:  # already inside the intersection
            conn, dist = ego.lane, -(ego.s - ego.length / 2)
        else:
            dist = ego.lane.length - ego.s - ego.length / 2
            conn = None
            route = list(ego.route)
            last = ego.lane
            for i in range(4):
                nid = route[i] if i < len(route) else (
                    self.route.best_successor(last.id) if self.route is not None else None)
                if nid is None:
                    break
                ln = lanes[nid]
                if ln.signal is not None:
                    conn = ln
                    break
                dist += ln.length
                last = ln
                if dist > 150.0:
                    break
        if conn is None or dist > 150.0:
            return None
        sp = w.map.signals[conn.signal]
        return {"id": conn.signal, "color": sp.color(conn.phase, w.t), "arrow": conn.movement == "left",
                "movement": conn.movement, "dist": round(float(dist), 1),
                "time_left": round(sp.time_left(conn.phase, w.t), 1)}

    def map_json(self):
        tag = getattr(self.world.map, "cache_tag", None)  # same tag = same city: pack it once per process
        if tag is not None and tag in _PACKED:
            m = dict(_PACKED[tag])
        else:
            m = self.world.map.to_json()
            if len(m.get("lanes", ())) > 6000:
                m = _compact_map(m)
            if tag is not None:
                _PACKED.clear()  # one city at a time (tens of MB)
                _PACKED[tag] = dict(m)
        m["cameras"] = self.rig.to_json()
        m["weather"] = self.world.weather.to_json()
        return {"type": "map", "map": m}

    def _signals_json(self, stream):
        """Signal states for one frame. A live stream on a big map sends the signals near the ego every
        frame and the rest in turn (each about once a second): the viewer keeps the last colour of a
        signal that is not in a frame. Everything else gets them all."""
        w = self.world
        sigs = w.map.signals
        if not stream or len(sigs) <= 40:
            return {sid: sp.state(w.t) for sid, sp in sigs.items()}
        ex, ey = w.ego.x, w.ego.y
        k = self._sig_turn = (getattr(self, "_sig_turn", -1) + 1) % 20
        return {sid: sp.state(w.t) for i, (sid, sp) in enumerate(sigs.items())
                if i % 20 == k or (sp.x - ex) ** 2 + (sp.y - ey) ** 2 < 450.0 ** 2}

    def state_json(self, stream=False):
        w = self.world
        ego = w.ego
        agents = []
        for o in w.objs:
            if o is ego:
                continue
            flags = set(o.flags)
            if isinstance(o, Actor):
                kind = o.kind
                if kind == "child":
                    kind = "ped"
                    flags.add("child")
                flags.add("unscripted-path")
            else:
                kind = "ped" if not hasattr(o, "lane") else o.kind
            if getattr(o, "crashed_at", -1) >= 0:
                flags.add("crashed")
            bl = getattr(o, "blinker", None)
            if bl:
                flags.add("blink-" + bl)
            if kind == "ped" and getattr(o, "reckless", False) and "jaywalk" in flags:
                flags.add("reckless")
            agents.append([o.id, kind, round(o.x, 2), round(o.y, 2), round(o.h, 3), round(o.v, 2),
                           o.length, o.width, ",".join(sorted(flags)), round(w.z_of(o), 2) if w.elevated else 0])
        plan = self.plan or {}
        route = {"pts": [], "dest": None, "next": None, "eta_s": None, "remaining_m": None}
        if self.route is not None:
            nxt, remaining = self.route.summary(ego.lane.id, ego.s)
            zs = [] if w.elevated else None
            pts = self.route.polyline(ego.lane.id, ego.s, zs=zs)
            route = {
                "pts": pts[:400],
                **({"z": zs[:400]} if zs else {}),
                "dest": self.route.dest.name,
                "roam": self.roam,
                "next": nxt,
                "eta_s": round(remaining / max(ego.v, 7.0), 1),
                "remaining_m": round(remaining, 1),
            }
        cols = w.ego_collisions
        events = w.events
        w.events = []
        return {
            "type": "state",
            "t": round(w.t, 2),
            "paused": self.paused,
            "sim_speed": self.sim_speed,
            "profile": self.profile,
            "speed_offset": self.speed_offset,
            "tour": self.tour,
            "perception": {"mode": self.perception,
                           "visible": sorted(self.rig.visible) if self.perception in ("cameras", "degraded") else None,
                           "tracked": sorted(self.rig.tracked) if self.perception in ("cameras", "degraded") else None,
                           "occluded": self.rig.occluded if self.perception in ("cameras", "degraded") else [],
                           "per_cam": self.rig.per_cam if self.perception in ("cameras", "degraded") else {},
                           **(self.eyes.summary() if self.perception in ("degraded", "pixels") else {})},
            "driver": self.driver,
            "weather": {**{k: v for k, v in w.weather.to_json().items() if k != "patches"},
                        "mu_here": round(float(w.weather.mu_at(ego.x, ego.y)), 2) if w.weather.active else 1.0,
                        "near": [[round(p.x, 1), round(p.y, 1), round(p.r, 1), p.kind] for p in w.weather.patches
                                 if (p.x - ego.x) ** 2 + (p.y - ego.y) ** 2 < 250.0 ** 2][:40],
                        "brain": self._cond},
            "ego_signal": self.ego_signal(),
            "scenario": None if self.scenario is None else self.scenario.live(w, self.driver),
            "ego": {"x": round(ego.x, 3), "y": round(ego.y, 3), "h": round(ego.h, 4), "v": round(ego.v, 3),
                    "z": round(w.z_of(ego), 2) if w.elevated else 0.0,
                    "a": round(ego.a, 3), "l": ego.length, "w": ego.width,
                    "mode": "manual" if self.manual else "auto",
                    # the lamp itself: on through a lane change and while looking for a gap for one
                    "blinker": ego.lc_dir if ego.in_lane_change else (
                        ego.blinker or (self._lc_request[0] if self._lc_request else None)),
                    "lane": ego.lane.id},
            "agents": agents,
            "signals": self._signals_json(stream),
            "plan": {k: plan.get(k) for k in ("path", "candidates", "reason", "predictions", "focus", "watch")},
            "route": route,
            "law": {"ruleset": self.laws.ruleset, "state": self.laws.state,
                    "speed_limit": round(ego.lane.speed_limit, 3),
                    "checks": self.laws.checks},
            "metrics": {"distance_m": round(self.distance_m, 1), "collisions": len(cols),
                        "at_fault": sum(1 for c in cols if c["category"] == "at_fault"),
                        "violations": len(self.laws.violations),
                        "min_ttc": plan.get("min_ttc"), "interventions": self.interventions,
                        "arrivals": self.arrivals, "missed_turns": self.missed_turns},
            "events": events,
        }
