"""Live overseer: watches the running simulation (and what the renderer will draw from it) for anything
that is wrong, repairs what can be repaired on the spot, and logs everything else with a repro.

Checks (every `every` ticks; body checks only within `radius` of the ego — what is on screen):
  overlap        two bodies interpenetrating with neither marked crashed (same grade level)
  npc_collision  two road users other than the ego collided (anywhere on the map), with their lanes
  gridlock       a queue stood > 60 s for no reason the road gives (World._check_gridlock): what blocks it
  jam            a large share of all vehicles standing that long away from any red light
  pop_in         a road user appeared out of nothing inside the ego's view
  pop_out        a road user vanished inside the ego's view (not a wreck being cleared, not driving off the map)
  off_road       a lane-bound vehicle far off its lane while not changing lanes
  bad_s          a vehicle's position along its lane is outside the lane
  speeding       a vehicle far above anything its road allows (a physics / spawn bug, not a fast driver)
  ped_freeway    a pedestrian on a freeway lane (no sidewalks or crosswalks there)
  buried         a body drawn under a road surface (a deck 0.8-3.5 m above it at that spot)
  floating       a body up in the air with no deck under it
  teleport       a body jumped further than it could move
  ped_stuck      a pedestrian standing still off a signal for > 40 s, at a signal for > 1.5 cycles, or
                 waiting for a gap for > 120 s
  odd_stop       the ego standing in the road with nothing in the world to stand for (no red light at its
                 line, nobody ahead, nothing to give way to) for > 8 s — or standing well short of a stop
                 line with nothing in between, or waiting > 25 s beside moving traffic for a gap
  odd_crawl      the ego creeping along an open road for > 20 s with nothing ahead to creep for
  ego_stuck      the ego stopped > 120 s while no red light is holding it
  missed_turn    the ego's route got much longer in one step (it missed its turn; see Session)
  nan            non-finite pose

Self-repair (repair=True): overlapping NPCs -> the newer one is removed; off-road / teleported NPCs ->
removed; stuck pedestrians -> sent back to their last corner, removed after 90 s; the head of a deadlocked
queue -> removed, but only once it is out of the cameras' sight (never a pop-out in view), and always
logged. The ego is never touched. Every issue goes to runs/overseer.jsonl (one JSON line) so it can be
fixed at the source.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from sim.geometry import obb_overlap

LOG = Path(__file__).resolve().parents[1] / "runs" / "overseer.jsonl"

_PREPARED: dict[str, tuple] = {}  # map cache tag -> (drawn surfaces, freeway points); only ever read


class Overseer:
    def __init__(self, session, label="", every=10, radius=250.0, repair=True, log=True, emit=True):
        self.s = session
        self.w = session.world
        self.label = label
        self.every = every
        self.radius = radius
        self.repair = repair
        self.log = log
        self.emit = emit
        self.counts = defaultdict(int)
        self.repairs = defaultdict(int)
        self.issues: list[dict] = []
        self._last_emit = {}
        self._seen = set()
        self._prev = {}
        self._still = defaultdict(float)
        self._waited = defaultdict(float)
        self._ego_still = 0.0
        self._odd = {"none": 0.0, "short": 0.0, "gap": 0.0, "sign": 0.0, "crawl": 0.0}  # s of each so far
        self._odd_said = set()  # which of them this stop has already been reported for
        w = self.w
        self._n_col = getattr(w, "npc_collisions", 0)
        self._n_grid = getattr(w, "gridlock_count", 0)
        self._n_missed = getattr(session, "missed_turns", 0)
        self._all_prev = None  # ids alive at the last check
        self._view_prev = {}  # id -> what was in the ego's view at the last check
        self._removed = set()  # ids this overseer took out itself
        self._grid_pending = {}  # heads of deadlocked queues waiting to be out of sight
        self._jam_t = -1e9
        cyc = [sg.cycle for sg in getattr(w.map, "signals", {}).values() if getattr(sg, "cycle", 0)]
        self._sig_wait = 1.5 * (max(cyc) if cyc else 120.0)
        m = self.w.map
        tag = getattr(m, "cache_tag", None)
        if tag is not None and tag in _PREPARED:  # the same city was already prepared in this process
            m._overseer_drawn, m._overseer_fw = _PREPARED[tag]
        deck = getattr(m, "_overseer_drawn", None)
        if deck is None and getattr(self.w, "elevated", False):
            from eval.render_audit import Drawn
            deck = Drawn(session.map_json()["map"])  # exactly what the browser draws
            m._overseer_drawn = deck
        self.decks = deck
        fw = getattr(m, "_overseer_fw", None)
        if fw is None:
            pts = []
            for ln in m.lanes.values():
                if ln.freeway and ln.kind == "drive":
                    ss = np.arange(0.0, ln.length, 3.0)
                    x, y, _ = ln.poly.at(ss)
                    lv = ln.level if ln.level is not None else 0
                    pts += [(float(a), float(b), ln.width / 2, lv, ln.id, float(q)) for a, b, q in zip(x, y, ss)]
            fw = defaultdict(list)
            for p in pts:
                fw[(int(p[0] // 10), int(p[1] // 10))].append(p)
            m._overseer_fw = fw
        self.fw = fw
        if tag is not None and tag not in _PREPARED:
            _PREPARED.clear()  # one city at a time
            _PREPARED[tag] = (deck, fw)

    # ------------------------------------------------------------------ reporting
    EVERY_TIME = ("ego_stuck", "odd_stop", "odd_crawl", "npc_collision", "gridlock", "jam", "missed_turn", "pop_out")

    def _add(self, kind, obj=None, repaired=None, **kw):
        w = self.w
        key = (kind, getattr(obj, "id", None))
        if key in self._seen and kind not in self.EVERY_TIME:
            return
        self._seen.add(key)
        self.counts[kind] += 1
        rec = {"t": round(w.t, 2), "kind": kind, "label": self.label, "map": w.map.name, "seed": w.seed,
               "weather": getattr(getattr(w, "weather", None), "name", "clear"),
               "ego": {"x": round(w.ego.x, 1), "y": round(w.ego.y, 1), "lane": w.ego.lane.id, "v": round(w.ego.v, 2)}}
        if obj is not None:
            rec["obj"] = {"id": obj.id, "kind": getattr(obj, "kind", "ped"), "x": round(obj.x, 1), "y": round(obj.y, 1),
                          "lane": getattr(getattr(obj, "lane", None), "id", None), "s": round(getattr(obj, "s", 0.0), 1),
                          "v": round(getattr(obj, "v", 0.0), 2)}
        if repaired:
            rec["repaired"] = repaired
            self.repairs[kind] += 1
        rec.update(kw)
        self.issues.append(rec)
        if self.log:
            try:
                LOG.parent.mkdir(parents=True, exist_ok=True)
                with open(LOG, "a") as f:
                    f.write(json.dumps({"wall": time.strftime("%H:%M:%S"), **rec}, default=str) + "\n")
            except OSError:
                pass
        if self.emit and time.time() - self._last_emit.get(kind, 0.0) > 8.0:
            self._last_emit[kind] = time.time()
            what = f"#{obj.id} " if obj is not None else ""
            w.event("warn", f"OVERSEER {kind.replace('_', ' ')}: {what}{kw.get('why', '')}"
                            + (f" → fixed ({repaired})" if repaired else " → logged for a code fix"))

    def _remove(self, o, why):
        if not self.repair or o is self.w.ego:
            return None
        o.dead = True
        self._removed.add(o.id)
        return f"removed {why}"

    # ------------------------------------------------------------------ checks
    def step(self):
        w = self.w
        if w.tick % self.every:
            return
        ego = w.ego
        dt = self.every * 0.05
        R2 = self.radius * self.radius
        near = [o for o in w.objs if (o.x - ego.x) ** 2 + (o.y - ego.y) ** 2 < R2 and not getattr(o, "dead", False)]
        # nan / teleport
        prev = self._prev
        cur = {}
        for o in near:
            if not (math.isfinite(o.x) and math.isfinite(o.y)):
                self._add("nan", o, repaired=self._remove(o, "non-finite pose"), why="non-finite pose")
                continue
            v = getattr(o, "v", 0.0)
            cur[o.id] = (o.x, o.y, v)
            p = prev.get(o.id)
            if p is not None:
                jump = math.hypot(o.x - p[0], o.y - p[1])
                # how far it could have come: at the faster of its speed then and now (a body that has
                # just crashed is at 0 now but was moving a moment ago)
                vmax = max(v, p[2], 2.0) * dt * 1.6 + 2.5
                crashed = getattr(o, "crashed_at", -1.0)
                if jump > vmax and "real" not in getattr(o, "flags", ()) and not (0 <= w.t - crashed <= dt + 0.05):
                    self._seen.discard(("teleport", o.id))  # every jump counts
                    self._add("teleport", o, repaired=None, why=f"jumped {jump:.1f} m in {dt:.1f} s",
                              jump_m=round(jump, 2), ego=o is ego)
        self._prev = cur
        self._check_world()
        self._check_presence(near)
        self._check_overlaps(near)
        self._check_roads(near)
        if self.decks is not None:
            self._check_heights(near)
        self._check_stuck(near, dt)

    def _check_world(self):
        """What the world itself recorded since the last check: crashes between other road users,
        deadlocked queues, the ego missing its turn."""
        w = self.w
        ego = w.ego
        n = getattr(w, "npc_collisions", 0)
        if n > self._n_col:
            for rec in getattr(w, "npc_collision_log", [])[-(n - self._n_col):]:
                self._add("npc_collision", None, why=f"{rec['kinds'][0]} #{rec['ids'][0]} and {rec['kinds'][1]} "
                          f"#{rec['ids'][1]} collided {rec['ego_dist']:.0f} m from the ego", **{k: rec[k] for k in
                                                                                             ("ids", "kinds", "lanes", "v", "x", "y", "ego_dist")})
            self._n_col = n
        n = getattr(w, "gridlock_count", 0)
        if n > self._n_grid:
            for rec in getattr(w, "gridlock", [])[-(n - self._n_grid):]:
                self._add("gridlock", None, why=f"{rec['kind']} #{rec['id']} and {rec['queue'] - 1} behind it standing "
                          f"{rec['stopped_s']:.0f} s on {rec['lane']} ({rec['why']})", cause=rec["why"],
                          **{k: rec[k] for k in rec if k not in ("t", "why", "kind")})
                if self.repair and rec["why"] != "behind_ego":
                    self._grid_pending[rec["id"]] = rec["why"]
            self._n_grid = n
        if self._grid_pending:
            vis = getattr(getattr(self.s, "rig", None), "tracked", ()) if getattr(self.s, "perception", "") == "cameras" else ()
            for vid, why in list(self._grid_pending.items()):
                v = w.vehicles.get(vid)
                if v is None or v.v > 0.5:
                    del self._grid_pending[vid]  # it got going by itself (or is gone)
                elif vid not in vis and math.hypot(v.x - ego.x, v.y - ego.y) > 120.0:
                    del self._grid_pending[vid]
                    self._add("gridlock", v, repaired=self._remove(v, "the head of a deadlocked queue, out of sight"),
                              why=f"cleared the head of a deadlocked queue ({why})", cleared=True)
        stuck, total = getattr(w, "stuck_now", 0), len(w.vehicles)
        if stuck >= max(8, 0.2 * total) and w.t - self._jam_t > 60.0:
            self._jam_t = w.t
            self._add("jam", None, why=f"{stuck} of {total} vehicles standing > 60 s away from any red light",
                      stuck=stuck, vehicles=total)
        n = getattr(self.s, "missed_turns", 0)
        if n > self._n_missed:
            self._add("missed_turn", None, why=f"the ego missed a turn ({n} so far)", missed_turns=n)
            self._n_missed = n

    VIEW_M = 60.0  # this close to the ego counts as in view even if no camera has it this frame

    def _check_presence(self, near):
        """Nothing may appear out of thin air, or vanish, where the ego can see it."""
        w = self.w
        ego = w.ego
        cams = getattr(self.s, "perception", "") == "cameras"
        vis = getattr(getattr(self.s, "rig", None), "visible", ()) if cams else ()
        alive = {o.id for o in w.objs}
        view = {}
        for o in near:
            if o is ego:
                continue
            dist = math.hypot(o.x - ego.x, o.y - ego.y)
            if o.id in vis or dist < self.VIEW_M:
                ln = getattr(o, "lane", None)
                leaving = ln is not None and not ln.successors and ln.length - getattr(o, "s", 0.0) < 25.0
                fl = getattr(o, "flags", ())
                view[o.id] = (getattr(o, "kind", "ped"), round(o.x, 1), round(o.y, 1), round(dist, 1),
                              getattr(o, "crashed_at", -1.0) >= 0, leaving or "scripted" in fl or "real" in fl,
                              getattr(ln, "id", None))
                if self._all_prev is not None and o.id not in self._all_prev and "scripted" not in fl \
                        and "real" not in fl and w.t > 1.0:
                    self._add("pop_in", o, why=f"appeared {dist:.0f} m from the ego"
                              + (" in camera view" if o.id in vis else ""), dist=round(dist, 1))
        if self._all_prev is not None:
            for i, (kind, x, y, dist, crashed, expected, lane) in self._view_prev.items():
                if i in alive or crashed or expected or i in self._removed:
                    continue
                self._add("pop_out", None, why=f"{kind} #{i} vanished {dist:.0f} m from the ego",
                          gone={"id": i, "kind": kind, "x": x, "y": y, "lane": lane}, dist=dist)
        self._all_prev, self._view_prev = alive, view

    def _check_overlaps(self, near):
        w = self.w
        bodies = [o for o in near if getattr(o, "crashed_at", -1) < 0]
        if len(bodies) < 2:
            return
        X = np.array([[o.x, o.y] for o in bodies])
        Rr = np.array([math.hypot(o.length, o.width) / 2 for o in bodies])
        D = np.hypot(X[:, None, 0] - X[None, :, 0], X[:, None, 1] - X[None, :, 1])
        ii, jj = np.nonzero(np.triu(D < Rr[:, None] + Rr[None, :], 1))
        for i, j in zip(ii, jj):
            a, b = bodies[i], bodies[j]
            pa, pb = not hasattr(a, "lane") and hasattr(a, "node"), not hasattr(b, "lane") and hasattr(b, "node")
            if pa and pb:
                continue  # people can stand close together
            if a is w.ego or b is w.ego:
                continue  # the ego's own contacts are the crash auditor's job
            if getattr(w, "_multilevel", False) and w.levels_apart(a, b):
                continue
            fa, fb = getattr(a, "flags", ()), getattr(b, "flags", ())
            if "real" in fa and "real" in fb:
                continue
            if not obb_overlap((a.x, a.y, a.h, a.length - 0.3, a.width - 0.2), (b.x, b.y, b.h, b.length - 0.3, b.width - 0.2)):
                continue
            newer = a if a.id > b.id else b
            if newer is w.ego:
                newer = b if newer is a else a
            why = f"{getattr(a, 'kind', 'ped')} #{a.id} inside {getattr(b, 'kind', 'ped')} #{b.id}"
            self._add("overlap", newer, repaired=self._remove(newer, "the newer of the pair"), why=why,
                      pair=[a.id, b.id], lanes=[getattr(getattr(o, "lane", None), "id", None) for o in (a, b)])

    def _check_roads(self, near):
        w = self.w
        for o in near:
            ln = getattr(o, "lane", None)
            if ln is not None:
                if o is w.ego or getattr(o, "in_lane_change", False) or getattr(o, "crashed_at", -1) >= 0:
                    continue
                if abs(getattr(o, "d", 0.0)) > max(2.5, ln.width * 0.9):
                    self._add("off_road", o, repaired=self._remove(o, "off its lane"),
                              why=f"{abs(o.d):.1f} m off {ln.road}", d=round(o.d, 2))
                if not (-1.0 <= o.s <= ln.length + 1.0):
                    self._add("bad_s", o, why=f"s = {o.s:.1f} on a {ln.length:.1f} m lane", s=round(o.s, 2))
                fl = getattr(o, "flags", ())
                if o.v > 1.6 * ln.speed_limit + 8.0 and "scripted" not in fl and "real" not in fl:
                    self._add("speeding", o, why=f"{o.v:.0f} m/s where the limit is {ln.speed_limit:.0f}",
                              limit=round(ln.speed_limit, 1))
            elif hasattr(o, "node") and getattr(o, "crashed_at", -1) < 0:
                for p in self.fw.get((int(o.x // 10), int(o.y // 10)), ()):
                    if math.hypot(p[0] - o.x, p[1] - o.y) < p[2] - 0.2:
                        if getattr(w, "elevated", False) and abs(w.z_of(o) - w.map.lanes[p[4]].z_at(p[5])) > 3.5:
                            continue  # on a bridge over the freeway
                        self._add("ped_freeway", o, repaired=self._remove(o, "walking on a freeway"),
                                  why=f"on {w.map.lanes[p[4]].road}", fw_lane=p[4])
                        break

    def _ground(self, x, y):
        """Height of the drawn terrain at (x, y) — None on a flat map."""
        T = self.w.map.render.get("terrain") if getattr(self.w.map, "render", None) else None
        if not T:
            return None
        Z = getattr(self, "_terrain_z", None)
        if Z is None:
            Z = self._terrain_z = np.asarray(T["z"], float).reshape(T["ny"], T["nx"])
        fx = min(max((x - T["x0"]) / T["step"], 0.0), T["nx"] - 1.001)
        fy = min(max((y - T["y0"]) / T["step"], 0.0), T["ny"] - 1.001)
        i, j = int(fx), int(fy)
        u, v = fx - i, fy - j
        return float((Z[j, i] * (1 - u) + Z[j, i + 1] * u) * (1 - v) + (Z[j + 1, i] * (1 - u) + Z[j + 1, i + 1] * u) * v)

    def _check_heights(self, near):
        w = self.w
        for o in near:
            if getattr(o, "lane", None) is None and not hasattr(o, "node"):
                continue
            z = w.z_of(o)
            hs = [h for h, _ in self.decks.at(o.x, o.y, kinds=None)]
            above = [h for h in hs if z + 0.8 < h < z + 3.5]
            if above:
                self._add("buried", o, why=f"drawn {above[0] - z:.1f} m under a road surface",
                          z=round(z, 2), deck=round(above[0], 2))
            elif z > 0.8 and not any(abs(h - z) < 1.0 for h in hs):
                g = self._ground(o.x, o.y)
                if g is not None and abs(z - g) < 2.0:
                    continue  # standing on the hillside itself (a path over open ground, no pavement drawn)
                self._add("floating", o, why=f"{z:.1f} m up with no road under it", z=round(z, 2),
                          decks=[round(h, 1) for h in hs], ground=None if g is None else round(g, 1))

    def _check_stuck(self, near, dt):
        w = self.w
        ids = set()
        for o in near:
            if hasattr(o, "node") and getattr(o, "lane", None) is None:
                ids.add(o.id)
                if o.v < 0.05 and getattr(o, "waiting", "") not in ("signal", "gap") and o.crashed_at < 0:
                    self._still[o.id] += dt
                else:
                    self._still[o.id] = 0.0
                # waiting at a signal or for a gap is no excuse for ever
                wt = getattr(o, "waiting", "")
                if o.v < 0.05 and wt in ("signal", "gap") and o.crashed_at < 0:
                    self._waited[o.id] += dt
                    if self._waited[o.id] > (self._sig_wait if wt == "signal" else 120.0):
                        self._add("ped_stuck", o, why=f"waiting for a {wt} {self._waited[o.id]:.0f} s", waiting=wt)
                else:
                    self._waited.pop(o.id, None)
                st = self._still[o.id]
                if st > 40.0:
                    fix = None
                    if self.repair:
                        if st > 90.0:
                            fix = self._remove(o, "stuck 90 s")
                        elif o.waypoints and o.waypoints[0][0] == "go":
                            nx, ny = w.map.ped_nodes.get(o.node, (o.x, o.y))
                            o.waypoints = [("go", nx, ny), ("node", o.node)]
                            o.crosswalk = None
                            fix = "sent back to its corner"
                    self._add("ped_stuck", o, repaired=fix, why=f"standing still {st:.0f} s ({o.waiting or 'no reason'})",
                              waiting=o.waiting)
        for k in [k for k in self._still if k not in ids]:
            del self._still[k]
        for k in [k for k in self._waited if k not in ids]:
            del self._waited[k]
        self._check_ego_pace(near, dt)

    # ------------------------------------------------------------------ the ego's own pace
    ODD_STOP_S = 8.0  # standing this long with nothing to stand for
    SHORT_M = 12.0  # further than this from the stop line, with nothing in between, is not "at the light"
    GAP_WAIT_S = 25.0  # standing beside moving traffic waiting for a gap: a parked car in a live lane
    SIGN_S = 6.0  # a full stop at a sign with nobody to give way to
    CRAWL_S = 20.0  # creeping (under 2 m/s) on an open road
    AHEAD_M = 14.0  # a vehicle this close ahead in our path is a queue we are standing in

    def _stand_reason(self, near):
        """What the *world* shows that a driver could be standing — or creeping — for at this spot, worked
        out from the road and the traffic and never from what the brain says it is doing:
        (kind, detail). kind: "light" (a red or yellow light at our line), "ahead" (someone in our way),
        "giveway" (traffic or people crossing our way), "sign" (a stop / yield line, nobody to give way
        to), "gap" (moving traffic beside us), "short" (a red light, but its line is far ahead and the
        road to it is empty), "after" (a collision a moment ago, or the trip is over), None (nothing)."""
        w, ego = self.w, self.w.ego
        lanes = w.map.lanes
        col = getattr(w, "ego_collisions", None)
        if col and w.t - col[-1]["t"] < 120.0:
            return "after", "a collision"
        route = getattr(self.s, "route", None)
        try:
            if route is not None and route.arrived(ego.lane.id, ego.s):
                return "after", "arrived"
        except Exception:
            pass
        c, sn = math.cos(ego.h), math.sin(ego.h)
        beside = None
        giveway = None
        ln = ego.lane
        to_line = ln.length - ego.s - ego.length / 2
        # at a junction (at its line, or inside it) anything moving across or towards us may be what we
        # are giving way to; out on the road only what is really about to cross our path is
        at_junction = ln.signal is not None or ln.control is not None or ln.kind == "connector" \
            or to_line <= self.SHORT_M
        for o in near:
            if o is ego:
                continue
            dx, dy = o.x - ego.x, o.y - ego.y
            lon, lat = dx * c + dy * sn, -dx * sn + dy * c
            if hasattr(o, "node") and getattr(o, "lane", None) is None:  # somebody on foot
                if -1.0 < lon - ego.length / 2 < 10.0 and abs(lat) < 6.0:
                    # in the road, walking towards our path, or right at it — not somebody who stands on
                    # the pavement waiting for their own light: nobody stops in the road for them
                    in_road = getattr(o, "crosswalk", None) is not None or bool(
                        {"jaywalk", "in_road"} & set(getattr(o, "flags", ())))
                    v_lat = -getattr(o, "vx", 0.0) * sn + getattr(o, "vy", 0.0) * c
                    if in_road or v_lat * lat < -0.3 or abs(lat) < ego.width / 2 + 0.8:
                        return "ahead", f"a person {lon - ego.length / 2:.0f} m ahead"
                continue
            L, W = getattr(o, "length", 1.0), getattr(o, "width", 1.0)
            dh = abs((o.h - ego.h + math.pi) % (2 * math.pi) - math.pi)
            reach = 0.5 * (L * abs(math.cos(dh)) + W * abs(math.sin(dh)))  # its half extent along our way
            wide = 0.5 * (L * abs(math.sin(dh)) + W * abs(math.cos(dh)))  # ... and across it
            gap = lon - ego.length / 2 - reach
            if -1.0 < gap < self.AHEAD_M and abs(lat) < ego.width / 2 + wide + 0.4:
                return "ahead", f"a {getattr(o, 'kind', 'vehicle')} {max(gap, 0.0):.0f} m ahead"
            v = getattr(o, "v", 0.0)
            if v > 0.5 and math.hypot(dx, dy) < 40.0:
                if dh > 0.5 and lon > -3.0:
                    crossing = at_junction
                    if not crossing:
                        # (traffic coming the other way in its own lane crosses nothing of ours)
                        sr = math.sin(o.h - ego.h)
                        if abs(sr) > 0.25 and lat * sr < 0.0:  # heading for the line we would drive along
                            x_at = lon - lat * math.cos(o.h - ego.h) / sr
                            crossing = -2.0 < x_at - ego.length / 2 < 30.0
                    if crossing:
                        giveway = f"a {getattr(o, 'kind', 'vehicle')} crossing or oncoming {math.hypot(dx, dy):.0f} m away"
                elif dh <= 0.5 and abs(lat) < 6.0 and abs(lon) < 30.0:
                    beside = f"traffic passing {abs(lat):.0f} m beside"
        if giveway:
            return "giveway", giveway
        nxt = []
        planner = getattr(self.s, "planner", None)
        if planner is not None and route is not None:
            try:
                nxt = [lanes[i] for i in planner.route_lanes(route, ln, 1)]
            except Exception:
                nxt = []
        if not nxt:
            nxt = [lanes[i] for i in ln.successors]
        if ln.signal is None and ln.control is None:  # (inside a junction there is no line ahead of us)
            lights = [w.signal_color(n) for n in nxt if n.signal is not None]
            if lights and any(cl not in ("G", "FY") for cl in lights):
                return ("light", "a red light") if to_line <= self.SHORT_M else ("short", f"{to_line:.0f} m short of its line")
            if any(n.control in ("stop", "yield") for n in nxt) and to_line <= self.SHORT_M:
                return "sign", "a stop / yield line"
        if beside:
            return "gap", beside
        return None, "nothing ahead, no light, nobody to give way to"

    def _check_ego_pace(self, near, dt):
        """The ego standing or creeping where nothing in the world asks it to. A person watching would
        ask 'why is it stopped in the middle of the road?' — this asks it first."""
        w, ego = self.w, self.w.ego
        said = (self.s.plan or {}).get("reason", "") or ""
        odd = self._odd
        if ego.v >= 2.0:
            for k in odd:
                odd[k] = 0.0
            self._odd_said.clear()
            self._ego_still = 0.0
            return
        kind, detail = self._stand_reason(near)
        if ego.v < 0.1:
            odd["crawl"] = 0.0
            self._ego_still = self._ego_still + dt if kind != "light" else 0.0
            if self._ego_still > 120.0 and int(self._ego_still / dt) % int(60 / dt) == 0:
                self._add("ego_stuck", None, why=f"stopped {self._ego_still:.0f} s ({detail}) — brain: {said[:60]}",
                          reason=said, world=detail)
            which = {None: "none", "short": "short", "gap": "gap", "sign": "sign"}.get(kind)
            for k in ("none", "short", "gap", "sign"):
                odd[k] = odd[k] + dt if k == which else 0.0
            limit = {"none": self.ODD_STOP_S, "short": self.ODD_STOP_S, "gap": self.GAP_WAIT_S,
                     "sign": self.SIGN_S + self.ODD_STOP_S}
            if which and odd[which] > limit[which] and which not in self._odd_said:
                self._odd_said.add(which)
                what = {"none": "with nothing to stand for", "short": "far short of a red light",
                        "gap": "in a live lane waiting for a gap", "sign": "at a sign with nobody to give way to"}[which]
                self._add("odd_stop", None, why=f"standing {odd[which]:.0f} s {what} ({detail}) on {ego.lane.id} "
                          f"— brain: {said[:70]}", cause=which, world=detail, reason=said, lane=ego.lane.id,
                          s=round(ego.s, 1))
        else:
            for k in ("none", "short", "gap", "sign"):
                odd[k] = 0.0
            ln = ego.lane
            # (a red light further off than that is no reason to creep either)
            open_road = (kind in (None, "short") and ln.signal is None and ln.control is None and ln.kind != "connector"
                         and not ego.in_lane_change and ln.length - ego.s > 60.0 and ego.s > 15.0)
            odd["crawl"] = odd["crawl"] + dt if open_road else 0.0
            if odd["crawl"] > self.CRAWL_S and "crawl" not in self._odd_said:
                self._odd_said.add("crawl")
                self._add("odd_crawl", None, why=f"creeping at {ego.v:.1f} m/s for {odd['crawl']:.0f} s on an open road "
                          f"({ego.lane.id}) — brain: {said[:70]}", reason=said, lane=ego.lane.id, s=round(ego.s, 1))

    def summary(self):
        return {"counts": dict(self.counts), "repairs": dict(self.repairs)}
