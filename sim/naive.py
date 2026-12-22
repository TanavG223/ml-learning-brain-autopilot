"""Baseline drivers used to judge the planner, in hazard scenarios and in whole drives.

* NaiveDriver — an attentive, competent human. Looks all round (mirrors and shoulder checks: it knows who is
  beside and behind), follows with a 1.5 s headway, stops for red and yellow, gets into the lane its route
  needs, overtakes what is slow, swerves into a free lane (or to the edge of its own) when braking alone will
  not do, and moves over from a car drifting into it. What makes it human is time: everything it does about
  something new happens after a perception-reaction delay (default 1.2 s; Green 2000 puts the unexpected-event
  delay at ~1.5 s, the expected one at ~0.75 s). Emergency braking is capped at 8 m/s².
* LaneKeeper — the old baseline: same eyes on its own lane only, no steering at all.
* Oracle (harness/session.py) — our planner until hazard onset, then instant full braking (no delay, no swerve).
  If even this collides, the scenario instance is "not avoidable by braking alone".
"""
from __future__ import annotations

import math
from collections import deque

from .observe import observed_signal
from .world import idm_accel


class LaneKeeper:
    """The old, weaker baseline (follows its lane, brakes, nothing else). Kept so that older reports stay comparable."""

    def __init__(self, world, prt: float = 1.2):
        self.w = world
        self.prt = prt
        self.buf: deque = deque()

    def _route(self, route):
        w, ego = self.w, self.w.ego
        lanes = w.map.lanes
        last = lanes[ego.route[-1]] if ego.route else ego.lane
        while len(ego.route) < 3:
            nxt = route.best_successor(last.id) if route is not None else None
            if nxt is None:
                nxt = last.successors[0] if last.successors else None
            if nxt is None:
                break
            ego.route.append(nxt)
            last = lanes[nxt]

    def step(self, route):
        w, ego = self.w, self.w.ego
        self._route(route)
        v0 = ego.lane.speed_limit
        px, py, ph, ps = w.path_ahead(ego, 120.0)
        gap, lv, _ = w.corridor_obstacle(ego, px, py, ph, ps, margin=0.1, predict=False)
        # human attention is on the lane ahead: ignore things not (yet) in the corridor
        a = idm_accel(ego.v, v0, gap, ego.v - (lv or 0.0) if gap is not None else 0.0, 1.5, 2.5, 2.0, 1.5)
        # signals: stop for red / yellow if comfortably possible
        lanes = w.map.lanes
        dist = ego.lane.length - ego.s - ego.length / 2
        if ego.route:
            conn = lanes[ego.route[0]]
            if conn.signal is not None and 0.0 < dist < 80.0:
                col = observed_signal(w, conn, ego, (w.cues or {}).get("vis"))
                b_req = ego.v * ego.v / (2 * max(dist - 1.0, 0.1))
                if col in ("R", "FY") or (col is None and b_req > 1.2) or (col == "Y" and b_req < 3.5):
                    a = min(a, idm_accel(ego.v, v0, max(dist - 1.0, 0.1), ego.v, 1.5, 2.5, 0.5, 1.0))
        a = max(-8.0, min(2.0, a))
        self.buf.append((w.t, a))
        # perception-reaction delay: act on what we decided `prt` seconds ago (but never accelerate
        # into something newly seen: we only delay the *response*, cruise state carries on)
        cmd = None
        while self.buf and self.buf[0][0] <= w.t - self.prt:
            cmd = self.buf.popleft()[1]
        if cmd is None:
            cmd = ego.a_cmd if len(self.buf) > 1 else a
        ego.a_cmd = cmd
        return {"reason": f"Naive human driver (reaction {self.prt:.1f} s): IDM in lane, no prediction",
                "path": [[round(float(x), 2), round(float(y), 2)] for x, y in zip(px[::4], py[::4])],
                "candidates": [], "predictions": [], "focus": [], "min_ttc": None, "emergency": False}


class NaiveDriver(LaneKeeper):
    SIGNAL_S = 1.5        # indicator on this long before moving over
    REST_S = 7.0          # between two lane changes of its own choosing
    HARD = 5.0            # m/s² of braking beyond which a person looks for a way round instead

    def __init__(self, world, prt: float = 1.2):
        super().__init__(world, prt)
        self.want = None          # (direction, since, why): a lane change being signalled
        self.last_lc = -1e9
        self.slow_since = None
        self.known: dict = {}     # id -> when it was first noticed as trouble (the delay runs from there)
        self.bias, self.bias_until = 0.0, -1.0
        self.swerves = self.changes = 0

    # ------------------------------------------------------------------ looking round
    def _others(self):
        w, ego = self.w, self.w.ego
        return [o for o in w.objs if o is not ego and not getattr(o, "dead", False)
                and (o.x - ego.x) ** 2 + (o.y - ego.y) ** 2 < 90.0 ** 2 and not w.levels_apart(ego, o)]

    @staticmethod
    def _vel(o):
        if hasattr(o, "vx"):
            return o.vx, o.vy
        return o.v * math.cos(o.h), o.v * math.sin(o.h)

    def _free(self, side, others, urgent=False):
        """Is the lane on that side there, meant for us, and empty enough (shoulder check, mirror, ahead)?"""
        w, ego = self.w, self.w.ego
        nb = ego.lane.left if side == "left" else ego.lane.right
        if not nb:
            return False
        ln = w.map.lanes[nb]
        if ln.is_bike or ln.kind not in ("drive", "ramp") or ln.length - ego.s < (15.0 if urgent else 35.0):
            return False
        for o in others:
            s, d = ln.poly.project(o.x, o.y)
            if abs(d) > ln.width / 2 + getattr(o, "width", 0.6) / 2 or not -5 < s < ln.length + 5:
                continue
            gap = abs(s - ego.s) - (ego.length + getattr(o, "length", 0.6)) / 2
            vx, vy = self._vel(o)
            v = vx * math.cos(ego.h) + vy * math.sin(ego.h)
            close = (ego.v - v) if s > ego.s else (v - ego.v)
            if gap < (1.0 if urgent else 4.0) + max(close, 0.0) * (1.2 if urgent else 2.5):
                return False
        return True

    def _side_threat(self, others):
        """Someone beside us coming over: how far to move away (+ right), or None."""
        ego = self.w.ego
        c, s = math.cos(ego.h), math.sin(ego.h)
        worst = None
        for o in others:
            dx, dy = o.x - ego.x, o.y - ego.y
            along, lat = dx * c + dy * s, -dx * s + dy * c          # lat + = on our left
            if abs(along) > (ego.length + getattr(o, "length", 0.6)) / 2 + 2.0:
                continue
            room = abs(lat) - (ego.width + getattr(o, "width", 0.6)) / 2
            vx, vy = self._vel(o)
            come = -math.copysign(1.0, lat) * (-vx * s + vy * c)
            if room > 0 and come > 0.25 and room / come < 1.6 and (worst is None or room / come < worst[0]):
                worst = (room / come, o, 1.0 if lat > 0 else -1.0)
        return worst

    # ------------------------------------------------------------------ steering decisions
    def _go(self, side, dur, why):
        w, ego = self.w, self.w.ego
        if ego.start_lane_change(side, w.map.lanes, dur):
            ego.blinker = side
            self.last_lc, self.want, self.bias = w.t, None, 0.0
            self.changes += 1
            return why
        return None

    def _noticed(self, key):
        """Has this trouble been in view for as long as a person needs to react to it?"""
        t = self.w.t
        first = self.known.setdefault(key, t)
        return t - first >= self.prt

    def step(self, route):
        out = super().step(route)
        w, ego = self.w, self.w.ego
        t, why = w.t, None
        for k in [k for k, q in self.known.items() if t - q > 12.0]:
            del self.known[k]
        if not ego.in_lane_change and self.want is None and t - self.last_lc > 1.0:
            conn = ego.lane if ego.lane.movement else w.map.lanes[ego.route[0]] if ego.route else None
            ego.blinker = conn.movement if conn is not None and conn.movement in ("left", "right") and \
                (conn is ego.lane or ego.lane.length - ego.s < 45.0) else None
        others = self._others()
        px, py, ph, ps = w.path_ahead(ego, 90.0)
        gap, lv, lead = w.corridor_obstacle(ego, px, py, ph, ps, margin=0.05, predict=False)
        close = ego.v - (lv or 0.0) if gap is not None else 0.0
        need = close * close / (2 * max(gap - 0.5, 0.1)) if gap is not None and close > 0.5 else 0.0
        side = self._side_threat(others)
        if ego.in_lane_change or ego.v < 1.5:
            self.want = None
        elif need > self.HARD and lead is not None and self._noticed(("hit", lead.id)):
            why = self._swerve(lead, others)
        elif side is not None and self._noticed(("side", side[1].id)):
            why = self._move_over(side, others)
        elif ego.lane.kind == "drive" and ego.lane.movement is None:
            why = self._choose_lane(route, others, gap, lv)
        if t > self.bias_until:
            self.bias = 0.0
        ego.d_bias = self.bias
        if why:
            out["reason"] = f"Naive human driver (reaction {self.prt:.1f} s): {why}"
        out["emergency"] = need > self.HARD
        return out

    def _swerve(self, lead, others):
        """Braking will not do: round it, on the side with room."""
        w, ego = self.w, self.w.ego
        order = ("left", "right")
        s, d = ego.lane.poly.project(lead.x, lead.y)
        if d < ego.d:
            order = ("right", "left")  # (it is left of our middle: the way out is to the right)
        for q in order:
            if self._free(q, others, urgent=True):
                self.swerves += 1
                return self._go(q, 1.6, f"swerving {q} around {getattr(lead, 'kind', 'a person')}")
        half = getattr(lead, "width", 0.6) / 2 + ego.width / 2 + 0.25
        for sgn in ((1, -1) if order[0] == "right" else (-1, 1)):
            to = d + sgn * half
            if abs(to) <= ego.lane.width / 2 - ego.width / 2 + 0.9:  # the edge of the lane and a little shoulder
                if abs(self.bias) < 0.05:
                    self.swerves += 1
                self.bias, self.bias_until = to, w.t + 1.5
                return "steering round it within the lane"
        return None

    def _move_over(self, side, others):
        w, ego = self.w, self.w.ego
        away = "right" if side[2] > 0 else "left"
        if self._free(away, others, urgent=True):
            self.swerves += 1
            return self._go(away, 2.0, f"moving {away}, away from a car coming over")
        self.bias = side[2] * (ego.lane.width / 2 - ego.width / 2 + 0.3)
        self.bias_until = w.t + 1.5
        return f"keeping {away}, away from a car coming over"

    def _choose_lane(self, route, others, gap, lv):
        """The lane the route needs first; otherwise past somebody slow, when that costs the route nothing."""
        w, ego = self.w, self.w.ego
        t = w.t
        side = why = None
        if route is not None:
            side = route.wanted_lane_change(ego.lane.id, ego.s)
            why = "getting into the lane for the route"
        if side is None:
            slow = gap is not None and gap < 15.0 + 2.0 * ego.v and lv < min(ego.lane.speed_limit, 30.0) - 3.0 and lv > 0.5
            self.slow_since = (self.slow_since or t) if slow else None
            if slow and t - self.slow_since > 2.0 and t - self.last_lc > self.REST_S and ego.lane.length - ego.s > 90.0:
                here = route.cost(ego.lane.id, ego.s) if route is not None else 0.0
                for q, nb in (("left", ego.lane.left), ("right", ego.lane.right)):
                    if nb and self._free(q, others) and (route is None or route.cost(nb, ego.s) < here + 60.0):
                        side, why = q, "overtaking"
                        break
        if side is None:
            self.want = None
            return None
        if self.want is None or self.want[0] != side:
            self.want = (side, t, why)
        ego.blinker = side
        if t - self.want[1] >= self.SIGNAL_S and self._free(side, others):
            return self._go(side, 3.2, why)
        return f"signalling {side}: {why}"
