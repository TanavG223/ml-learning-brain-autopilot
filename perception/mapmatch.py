"""Which lane something seen is in, on the map the car carries: judged only from where it is, how it points and
which lane it was in a moment ago."""
from __future__ import annotations

import math

import numpy as np

CELL = 10.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Matcher:
    def __init__(self, hdmap):
        self.m = hdmap
        ij = np.floor(hdmap._idx_pts / CELL).astype(int)
        self.grid = {}
        ids = hdmap._lane_ids
        for (i, j), k in zip(ij.tolist(), hdmap._idx_owner.tolist()):
            self.grid.setdefault((i, j), set()).add(ids[k])

    def near(self, x, y):
        i, j = int(math.floor(x / CELL)), int(math.floor(y / CELL))
        out = set()
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                out |= self.grid.get((i + a, j + b), set())
        return out

    def vehicle(self, x, y, h, prev=None, z=None, slack=0.9, turn=1.0):
        """(lane, s, d, lane heading) of the lane a vehicle at this pose appears to drive in, or None when it
        is not driving in any (off the road, across it, or against its direction)."""
        best = None
        for lid in sorted(self.near(x, y)):
            ln = self.m.lanes[lid]
            s, d = ln.poly.project(x, y)
            if not -1.0 <= s <= ln.length + 1.0 or abs(d) > ln.width / 2 + slack:
                continue
            sc = min(max(s, 0.0), ln.length)
            if z is not None and ln.zk is not None and abs(ln.z_at(sc) - z) > 3.0:
                continue
            hl = float(ln.poly.at(sc)[2])
            dh = abs(wrap(h - hl))
            if dh > turn:
                continue
            cost = abs(d) + 2.0 * dh + (0.4 if ln.is_bike else 0.0)
            if prev is not None:
                # what it was in, or leads on from that, unless the picture clearly says otherwise
                cost -= 0.55 if lid == prev else 0.35 if lid in self.m.lanes[prev].successors else 0.0
            if ln.movement not in (None, "straight"):
                cost += 0.25  # paths through a junction start on top of each other: the likeliest one
            if best is None or cost < best[0]:
                best = (cost, ln, float(sc), float(d), hl)
        return None if best is None else best[1:]

    def against(self, x, y, h, z=None):
        """Is something at this pose moving against the lane it is in?"""
        for lid in self.near(x, y):
            ln = self.m.lanes[lid]
            if ln.kind == "connector":
                continue
            s, d = ln.poly.project(x, y)
            if 0 <= s <= ln.length and abs(d) < ln.width / 2 + 0.3 and abs(wrap(h - float(ln.poly.at(s)[2]))) > 2.3:
                return True
        return False

    def person(self, x, y, v):
        """(crosswalk a person here is on, "signal" when standing at the kerb of one)."""
        on, on_d, wait = None, 9.0, ""
        for cw in self.m.crosswalks_near(x, y, 32.0):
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
