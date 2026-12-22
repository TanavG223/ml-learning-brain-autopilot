"""The brain's picture of the world, rebuilt from each sensor frame: the map it carries, its own car, the
road users its cameras are tracking, the signal lamps its front camera can read, and the readings of its
own sensors (road-surface cues, ABS, wheel slip).

Everything the planner asks about the road around it — who is ahead in a lane, which turn paths cross
ours, when an oncoming car reaches a left turn's path, how far the road is visible — is answered here,
by the brain's own code, from that picture. The simulator is never asked anything: it is not even
importable from the brain (tests/test_separation.py).
"""
from __future__ import annotations

import math

import numpy as np

from .hdmap import HDMap
from .tracks import ACT_NEUTRAL, PED_NEUTRAL, VEH_NEUTRAL, Actor, EgoCar, Ped, Vehicle


class WorldModel:
    def __init__(self, hdmap: HDMap, multilevel=False, elevated=False):
        self.map = hdmap
        self._multilevel = bool(multilevel)
        self.elevated = bool(elevated)
        self.t = 0.0
        self.ego = None
        self.vehicles, self.peds, self.actors, self.objs, self._occ = {}, {}, {}, [], {}
        self.lamps = {}
        self.cues = None
        self._lat: dict = {}  # vehicle key -> (lane offset, its variance, when, lane): see _steady_offset
        self.ego_abs = False
        self._slip = None
        self.events = []
        self.hist = None
        self.learned = None

    # ------------------------------------------------------------------ one sensor frame
    def update(self, f: dict):
        lanes = self.map.lanes
        self.t = f["t"]
        e = dict(f["ego"])
        e["lane"] = lanes[e["lane"]]
        e["flags"] = set(e.get("flags", ()))
        e["route"] = list(e.get("route", ()))
        ego = self.ego = EgoCar(lanes, **e)
        veh, peds, acts, objs = {}, {}, {}, []
        rows = []
        noise = float((f.get("cues") or {}).get("noise", 0.0))
        for r in f["objects"]:
            c = r["c"]
            if c == "ego":
                o = ego
                veh[r["key"]] = o
            elif c == "veh":
                d = dict(VEH_NEUTRAL)
                d.update(r["o"])
                d["lane"] = lanes[d["lane"]]
                d["flags"] = set(d["flags"])
                d["route"] = []
                o = Vehicle(**d)
                veh[r["key"]] = o
            elif c == "ped":
                d = dict(PED_NEUTRAL)
                d.update(r["o"])
                d["flags"] = set(d["flags"])
                d["waypoints"] = []
                o = Ped(**d)
                peds[r["key"]] = o
            else:
                d = dict(ACT_NEUTRAL)
                d.update(r["o"])
                d["flags"] = set(d["flags"])
                if d.get("lvl_xy") is not None:
                    d["lvl_xy"] = tuple(d["lvl_xy"])
                o = Actor(**d)
                acts[r["key"]] = o
            o._seen = r.get("seen", False)
            row = r["a"]
            if c == "veh" and o is not ego:
                row = self._steady_offset(r["key"], o, row, ego, noise)
            objs.append(o)
            rows.append(row)
        self.vehicles, self.peds, self.actors, self.objs = veh, peds, acts, objs
        occ: dict[str, list] = {}
        for v in veh.values():
            occ.setdefault(v.lane.id, []).append((v.s, v))
        for lst in occ.values():
            lst.sort(key=lambda q: q[0])
        self._occ = occ
        A = np.array(rows, float).reshape(-1, 11)
        (self.A_x, self.A_y, self.A_h, self.A_v, self.A_l, self.A_w, self.A_vx, self.A_vy, self.A_lv, self.A_z,
         ped) = (A[:, k].copy() for k in range(11))
        self.A_ped = ped > 0.5
        self.A_id = np.fromiter((o.id for o in objs), int, len(objs))
        self.lamps = f.get("lamps", {})
        self.cues = f.get("cues")
        self.ego_abs = bool(f.get("ego_abs", False))
        self._slip = f.get("slip")
        self.events = []
        return ego

    def _steady_offset(self, key, o, row, ego, noise: float):
        """In rain, fog or snow one reading of where a far car sits in its lane is worth little: the position
        error grows with distance and lingers for a second or so. Taken at face value it puts a car that is
        holding its lane half a metre into ours, and marks it as a driver who wanders. So the offset is
        filtered, as sure as the measurement is: cars are expected near the middle of their lane, a near or
        clear view is followed at once, a far blurred one only as it keeps saying the same. A jump far beyond
        what the noise explains is believed straight away. Clear air: the measurement is used as it is."""
        sigma = 0.004 * noise * math.hypot(o.x - ego.x, o.y - ego.y)  # the cameras' sideways error here (m)
        st = self._lat.get(key)
        if sigma < 0.12:
            self._lat[key] = (o.d, sigma * sigma, self.t, o.lane.id)
            return row
        z, r, prior = o.d, 4.0 * sigma * sigma, 0.35 ** 2  # (4x: successive errors are not independent)
        if st is None or st[3] != o.lane.id or self.t - st[2] > 1.0:
            d, var = z * prior / (prior + r), prior * r / (prior + r)
        else:
            dt = self.t - st[2]
            d, var = st[0] + o.d_dot * dt, st[1] + 0.04 * dt
            if abs(z - d) > 3.0 * sigma + 0.4:
                d, var = z, r
            else:
                k = var / (var + r)
                d, var = d + k * (z - d), var * (1.0 - k)
        self._lat[key] = (d, var, self.t, o.lane.id)
        _, _, h = o.lane.poly.at(min(max(o.s, 0.0), o.lane.length))
        dx, dy = (d - z) * math.sin(float(h)), -(d - z) * math.cos(float(h))  # (d is + to the right)
        o.d, o.x, o.y = d, o.x + dx, o.y + dy
        return [row[0] + dx, row[1] + dy, *row[2:]]

    def event(self, kind: str, text: str):
        self.events.append((kind, text))

    def slip_measurement(self):
        return self._slip

    # ------------------------------------------------------------------ levels (bridges / decks)
    def elev(self, o):
        ln = getattr(o, "lane", None)
        if ln is None:
            return self._actor_deck(o)[0] if isinstance(o, Actor) else None
        if ln.level is None or not (ln.lvl_s0 <= o.s <= ln.lvl_s1):
            return None
        return ln.level

    def _actor_deck(self, o):
        c = o.lvl_xy
        if c is not None and (o.x - c[0]) ** 2 + (o.y - c[1]) ** 2 < 100.0:
            return o.lvl, o.zc
        ln, s = self.map.nearest_lane(o.x, o.y, kinds=("drive", "connector"))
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

    def deck_z(self, o):
        ln = getattr(o, "lane", None)
        if ln is not None:
            return ln.z_at(o.s) if ln.zk is not None else 0.0
        if hasattr(o, "node"):
            return getattr(o, "z", 0.0)
        return self._actor_deck(o)[1] if isinstance(o, Actor) else None

    # ------------------------------------------------------------------ who is where along the lanes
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

    def path_ahead(self, veh, length: float, route=None, step=2.0, from_front=True):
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

    # ------------------------------------------------------------------ junctions (map geometry + what is seen)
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
                    if c.node is not None and c.kind in ("connector", "bike"):
                        by_node.setdefault(c.node, []).append(c)
            ss = np.arange(0.0, ln.length + 0.25, 0.5)
            P = np.column_stack([np.interp(ss, ln.poly.s, ln.poly.pts[:, 0]), np.interp(ss, ln.poly.s, ln.poly.pts[:, 1])])
            mine = set(ln.predecessors)
            for c in by_node.get(ln.node, ()):
                if c.id == conn_id or (mine & set(c.predecessors)):
                    continue
                if ln.level is not None and c.level is not None and ln.level != c.level:
                    continue
                cs = np.arange(0.0, c.length + 0.25, 0.5)
                Q = np.column_stack([np.interp(cs, c.poly.s, c.poly.pts[:, 0]), np.interp(cs, c.poly.s, c.poly.pts[:, 1])])
                D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
                near = D.min(axis=1) < 2.4
                if near.any():
                    i0 = int(np.argmax(near))
                    i1 = len(near) - 1 - int(np.argmax(near[::-1]))
                    out.append((float(ss[i0]), float(ss[i1]), c.id, float(cs[int(np.argmin(D[i0]))])))
            out.sort()
        cache[conn_id] = out
        return out

    def cross_eta(self, conn, me, know_routes=False, join=None):
        """Seconds until a vehicle that `me` must give way to reaches the part of the junction that the turn
        path `conn` uses (0 = it is there now, inf = nobody coming) — judged only by where the others are
        and how fast they go (nobody's intentions are visible). Right of way comes from the signs
        (Lane.pri); between equals at stop signs, whoever stopped at their line first goes first."""
        lanes = self.map.lanes
        t = self.t
        best = math.inf
        mine = (me.stop_t, me.id) if me.stop_lane == me.lane.id and me.stop_t >= 0 else None
        for s0, s1, cid, sc in self.conflicts(conn.id):
            c = lanes[cid]
            joins = None
            if join is not None and c.pri > conn.pri and not set(c.successors).isdisjoint(conn.successors):
                joins = self._time_to(me, max(join[0] + s0, 0.0), conn)
            for so, v in self._occ.get(cid, ()):
                if v is me or so - v.length / 2 > sc + 2.5:
                    continue
                if (v.v < 0.3 and v.stopped_since >= 0 and t - v.stopped_since > 4.0
                        and sc - so - v.length / 2 > 3.0):
                    continue
                if joins is not None and self._falls_in(v, sc - so, joins, join[1]):
                    continue
                return 0.0
            if c.pri < conn.pri:
                continue
            for pid in c.predecessors:
                p = lanes[pid]
                for so, v in self._occ.get(pid, ()):
                    if v is me:
                        continue
                    d_line = p.length - so - v.length / 2
                    d = d_line + sc
                    if d > 150.0:
                        continue
                    if c.pri == conn.pri:
                        if c.control == "stop" and v.stop_lane == pid and t - v.stop_t < 12.0:
                            if mine is None or (v.stop_t, v.id) < mine:
                                return 0.0
                        continue
                    if v.v < 0.3 and v.stopped_since >= 0 and t - v.stopped_since > 4.0:
                        continue  # standing still for a while: held up, not coming
                    if v.v < 1.0 and d_line > 6.0:
                        continue
                    if joins is not None:
                        if self._falls_in(v, d, joins, join[1]):
                            continue
                        return 0.0
                    best = min(best, d / max(v.v, 1.0))
        return best

    JOIN_BRAKE = 2.0

    def _falls_in(self, v, d, joins, react) -> bool:
        dv = max(v.v - joins[1], 0.0)
        return d - v.length / 2 > v.v * (joins[0] + react) + dv * dv / (2.0 * self.JOIN_BRAKE) + 2.0

    @staticmethod
    def _time_to(veh, dist, conn):
        a = veh.amax * 0.8
        vmax = max(min(conn.speed_limit, 9.0), 4.0)
        v = min(max(veh.v, 0.0), vmax)
        d_acc = (vmax * vmax - v * v) / (2.0 * a)
        if dist <= d_acc:
            v1 = math.sqrt(v * v + 2.0 * a * dist)
            return (v1 - v) / a, v1
        return (vmax - v) / a + (dist - d_acc) / vmax, vmax

    def left_conflicts(self, conn_id):
        """Opposing through/right turn paths a left-turn path crosses (map geometry, cached)."""
        cache = self.__dict__.setdefault("_lc_cache", {})
        if conn_id in cache:
            return cache[conn_id]
        lanes = self.map.lanes
        ln = lanes[conn_id]
        out = []
        if ln.signal is not None and ln.phase and ln.phase.endswith("_left"):
            base = ln.phase[:-5]
            ss = np.arange(0.0, ln.length, 0.5)
            P = np.column_stack([np.interp(ss, ln.poly.s, ln.poly.pts[:, 0]), np.interp(ss, ln.poly.s, ln.poly.pts[:, 1])])
            h0 = math.atan2(*(ln.poly.pts[1] - ln.poly.pts[0])[::-1])
            for c in lanes.values():
                if c.signal != ln.signal or c.phase != base or c.movement == "left" or c.id == ln.id:
                    continue
                hc = math.atan2(*(c.poly.pts[1] - c.poly.pts[0])[::-1])
                if abs((hc - h0 + math.pi) % (2 * math.pi) - math.pi) < 2.0:
                    continue
                cs = np.arange(0.0, c.length, 0.5)
                Q = np.column_stack([np.interp(cs, c.poly.s, c.poly.pts[:, 0]), np.interp(cs, c.poly.s, c.poly.pts[:, 1])])
                D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
                near = D.min(axis=1) < 2.4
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

    def oncoming_eta(self, conn_id, me=None, know_routes=False, seen=None):
        """Smallest time (s) until an oncoming vehicle reaches the conflict zone of this left turn, from
        where they are, how fast they go, and what our own head shows (`seen` = (colour or None, seconds
        it has been watched showing it), as the front camera reads it)."""
        lanes = self.map.lanes
        ln = lanes[conn_id]
        t = self.t
        col, fy_for = "FY", 1e9
        if ln.signal is not None:
            if seen is None:
                raise ValueError("a signal's state is only known from what the camera reads")
            col, fy_for = seen[0] or "FY", seen[1]
        best = math.inf
        for s0, s1, cid, sc in self.left_conflicts(conn_id):
            c = lanes[cid]
            vcap = max(c.speed_limit, 4.0)
            for so, v in self._occ.get(cid, ()):
                if v is me:
                    continue
                if so - v.length / 2 > sc + 3.0:
                    continue
                if v.v < 0.3 and v.stopped_since >= 0 and t - v.stopped_since > 2.0:
                    continue
                d = max(sc - so - v.length / 2, 0.0)
                best = min(best, 0.0 if d < 2.0 else self.arrive_time(d, v.v, vcap))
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
                        if col != "FY" and v.v * v.v / (2 * (3.5 if col == "Y" else 4.5)) < d_line - 1.0:
                            continue
                        if v.v < 0.3 and v.stopped_since >= 0 and min(fy_for, t - v.stopped_since) > 6.0:
                            continue
                        best = min(best, self.arrive_time(d, v.v, vcap))
                    if base + p.length < 150.0:
                        nxt += [(q, base + p.length, pid) for q in p.predecessors]
                front = nxt
                if not front:
                    break
        return best
