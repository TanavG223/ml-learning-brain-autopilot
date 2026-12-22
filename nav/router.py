"""Lane-level routing: cost-to-go to a destination, next actions, maneuver text."""
from __future__ import annotations

import heapq
import math
import os

import numpy as np

from brain.hdmap import Destination, HDMap as RoadMap

LC_COST = 40.0  # metres-equivalent penalty for a lane change
LC_MIN_ROOM = 6.0  # a lane change cannot begin with less dashed line than this left (m)
LC_EASY_ROOM = 80.0  # with this much room or more a lane change costs just LC_COST
EARLY_TOL = 15.0  # slack when judging "the lane beside us is one lane change nearer" (m of route cost)
INF = float("inf")
LEGACY = bool(os.environ.get("FSD_LC_LEGACY"))  # A/B switch: the old "any lane change costs the same" router


def lc_cost(room: float) -> float:
    """Cost of a lane change that has to begin within `room` metres: the less room, the dearer (a
    change squeezed into the last few metres before a junction is the one that gets missed), and
    none at all once the dashed line has run out."""
    if LEGACY:
        return LC_COST
    if room < LC_MIN_ROOM:
        return INF
    return LC_COST * (1.0 + 2.0 * max(0.0, 1.0 - room / LC_EASY_ROOM))


class Route:
    """Cost-to-go field for one destination (reverse Dijkstra over the lane graph)."""

    def __init__(self, m: RoadMap, dest: Destination):
        self.m = m
        self.dest = dest
        self.C: dict[str, float] = {}
        lanes = m.lanes
        # who can lane-change INTO lane q
        into: dict[str, list[str]] = {}
        for ln in lanes.values():
            for nb in (ln.left, ln.right):
                if nb:
                    into.setdefault(nb, []).append(ln.id)
        # the lanes beside the one the destination is in: over to it has to be done before we are there
        # (a stop just round the corner, three lanes over, is not "a turn and two lane changes away")
        self.beside: dict[str, int] = {}
        for side in ("left", "right"):
            q, n = getattr(lanes[dest.lane], side), 1
            while q and q not in self.beside and n < 7:
                self.beside[q] = n
                q, n = getattr(lanes[q], side), n + 1
        C = {dest.lane: dest.s}
        pq = [(dest.s, dest.lane)]
        while pq:
            c, q = heapq.heappop(pq)
            if c > C.get(q, INF):
                continue
            for p in lanes[q].predecessors:
                nc = lanes[p].length + c
                if nc < C.get(p, INF):
                    C[p] = nc
                    heapq.heappush(pq, (nc, p))
            for p in into.get(q, ()):
                nc = self._lc_cost(p, 0.0) + c
                if nc < C.get(p, INF):
                    C[p] = nc
                    heapq.heappush(pq, (nc, p))
        self.C = C

    def _last(self, lane_id: str, s: float) -> float:
        """The last place a lane change from here can begin."""
        ok = self.m.lanes[lane_id].lc_ok_until
        return min(ok, self.dest.s) if lane_id in self.beside and s < self.dest.s else ok

    def _lc_cost(self, lane_id: str, s: float) -> float:
        room = self._last(lane_id, s) - s
        c = lc_cost(self.m.lanes[lane_id].lc_ok_until - s)
        n = self.beside.get(lane_id, 0)
        if n and s < self.dest.s and not LEGACY and c < INF:
            each = room / n
            c = max(c, LC_COST * (1.0 + 2.0 * max(0.0, 1.0 - each / LC_EASY_ROOM)) + 10.0 * max(0.0, 25.0 - each))
        return c

    # -- queries ---------------------------------------------------------
    def follow_cost(self, lane_id: str, s: float) -> float:
        """Cost to destination if we stay in this lane and take its best successor (or arrive in it)."""
        ln = self.m.lanes[lane_id]
        if lane_id == self.dest.lane and s <= self.dest.s + 1.0:
            return self.dest.s - s
        best = INF
        for q in ln.successors:
            best = min(best, ln.length - s + self.C.get(q, INF))
        return best

    def cost(self, lane_id: str, s: float) -> float:
        """Best cost including lane changes available from here (several in a row, one way)."""
        c = self.follow_cost(lane_id, s)
        for d in ("left", "right"):
            c = min(c, self._over(lane_id, s, d))
        return c

    def _over(self, lane_id: str, s: float, d: str, n: int = 0) -> float:
        """Cost of changing lanes towards `d` from here — one lane, or more in a row — and then following
        the lane we end up in. (Comparing with a single change only, a route that needs two looks no
        better one lane over than here: both still need another change.)"""
        ln = self.m.lanes[lane_id]
        nb = ln.left if d == "left" else ln.right
        if not nb or s >= ln.lc_ok_until or n >= 6:
            return INF
        nb_ln = self.m.lanes[nb]
        s2 = s * nb_ln.length / max(ln.length, 1e-6)
        rest = min(self.follow_cost(nb, s2), self._over(nb, s2, d, n + 1))
        return self._lc_cost(lane_id, s) + rest

    def best_successor(self, lane_id: str) -> str | None:
        ln = self.m.lanes[lane_id]
        if not ln.successors:
            return None
        return min(ln.successors, key=lambda q: self.C.get(q, INF))

    def wanted_lane_change(self, lane_id: str, s: float) -> str | None:
        """Direction of a lane change the route needs (or strongly prefers), else None."""
        ln = self.m.lanes[lane_id]
        if s >= ln.lc_ok_until:
            return None
        here = self.follow_cost(lane_id, s)
        best_dir, best = None, here
        for d in ("left", "right"):
            c = self._over(lane_id, s, d)
            if c < best - 1.0:
                best_dir, best = d, c
        return best_dir

    def early_lane_change(self, lane_id: str, s: float) -> str | None:
        """A lane change the route will need further on that can already be made here: the lane
        beside us is one lane change nearer the destination than ours. (Two lanes that both lead
        there cost the same from here, and a lane on the wrong side costs more — so this is never
        true of a change the route does not need.)"""
        ln = self.m.lanes[lane_id]
        if s >= ln.lc_ok_until - LC_MIN_ROOM or LEGACY:
            return None
        here = self.follow_cost(lane_id, s)
        if here == INF:
            return None
        best_dir, best = None, here - LC_COST + EARLY_TOL
        for d, nb in (("left", ln.left), ("right", ln.right)):
            if nb:
                nb_ln = self.m.lanes[nb]
                s2 = s * nb_ln.length / max(ln.length, 1e-6)
                c = self.follow_cost(nb, s2)
                if c < best:
                    best_dir, best = d, c
        return best_dir

    def lane_need(self, lane_id: str, s: float, max_dist: float = 1500.0):
        """The next lane change the route cannot do without: (direction, how many lanes over, metres
        from here to the last place the first of them can begin, lane it falls in) — or None."""
        if LEGACY:
            return None
        lanes = self.m.lanes
        dist = 0.0
        lid, cur = lane_id, s
        for _ in range(80):
            ln = lanes[lid]
            lc = self.wanted_lane_change(lid, cur)
            if lc:
                n, l2, c2 = 0, lid, cur
                while n < 6 and self.wanted_lane_change(l2, c2) == lc:
                    q = lanes[l2]
                    nb = lanes[q.left if lc == "left" else q.right]
                    c2 = c2 * nb.length / max(q.length, 1e-6)
                    l2 = nb.id
                    n += 1
                return lc, n, max(dist + self._last(lid, cur) - cur, 0.0), lid
            dist += ln.length - cur
            if dist > max_dist:
                return None
            nxt = self.best_successor(lid)
            if nxt is None or self.C.get(nxt, INF) == INF:
                return None
            lid, cur = nxt, 0.0
        return None

    def lane_window(self, lane_id: str) -> float:
        """How many metres of this lane a lane change can begin on."""
        return max(self._last(lane_id, 0.0), 0.0)

    def arrived(self, lane_id: str, s: float) -> bool:
        return lane_id == self.dest.lane and s >= self.dest.s - 3.0

    def walk(self, lane_id: str, s: float, max_dist: float = 3000.0):
        """Follow the best actions. Yields (kind, lane_id, s_start, s_end, dist_from_ego_at_start)."""
        dist = 0.0
        lid, cur = lane_id, s
        for _ in range(200):
            ln = self.m.lanes[lid]
            lc = self.wanted_lane_change(lid, cur)
            if lc:
                yield ("lc_" + lc, lid, cur, cur, dist)
                nb = ln.left if lc == "left" else ln.right
                nb_ln = self.m.lanes[nb]
                cur = cur * nb_ln.length / max(ln.length, 1e-6)
                lid = nb
                continue
            if lid == self.dest.lane and cur <= self.dest.s + 1.0:
                yield ("arrive", lid, cur, self.dest.s, dist)
                return
            yield ("follow", lid, cur, ln.length, dist)
            dist += ln.length - cur
            if dist > max_dist:
                return
            nxt = self.best_successor(lid)
            if nxt is None or self.C.get(nxt, INF) == INF:
                return
            lid, cur = nxt, 0.0

    def polyline(self, lane_id: str, s: float, step: float = 6.0, zs: list | None = None):
        """Route centreline points; pass a list as zs to also get each point's rendered height."""
        pts = []
        for kind, lid, s0, s1, _ in self.walk(lane_id, s):
            if kind.startswith("lc_") or s1 <= s0:
                continue
            ss = np.arange(s0, s1, step)
            ss = np.append(ss, s1)
            ln = self.m.lanes[lid]
            x, y, _ = ln.poly.at(ss)
            pts.extend(zip(np.round(x, 2).tolist(), np.round(y, 2).tolist()))
            if zs is not None:
                zs.extend([0.0] * len(ss) if ln.zk is None else [round(ln.z_at(float(q)), 2) for q in ss])
        return pts

    def summary(self, lane_id: str, s: float):
        """Next maneuver text + distance, remaining metres."""
        nxt = None
        remaining = 0.0
        prev_lane = None
        for kind, lid, s0, s1, dist in self.walk(lane_id, s):
            ln = self.m.lanes[lid]
            if nxt is None:
                if kind.startswith("lc_"):
                    direction = kind[3:]
                    target = ln.left if direction == "left" else ln.right
                    tl = self.m.lanes[target]
                    if tl.aux == "off":
                        nxt = {"text": f"Take {tl.exit_name}", "dist": dist}
                    elif ln.aux == "on":
                        nxt = {"text": "Merge left onto highway", "dist": dist}
                    else:
                        nxt = {"text": f"Move to the {direction} lane", "dist": dist}
                elif kind == "follow" and ln.movement in ("left", "right") and prev_lane is not None:
                    nxt = {"text": f"Turn {ln.movement} onto {ln.road}", "dist": dist}
                elif kind == "arrive":
                    nxt = {"text": f"Arrive at {self.dest.name}", "dist": dist + (s1 - s0)}
            if kind == "follow":
                remaining = dist + (s1 - s0)
            elif kind == "arrive":
                remaining = dist + (s1 - s0)
            prev_lane = lid
        if nxt is None and remaining > 0:
            nxt = {"text": f"Continue to {self.dest.name}", "dist": remaining}
        if nxt is not None:
            nxt["dist"] = round(float(nxt["dist"]), 1)
        return nxt, remaining
