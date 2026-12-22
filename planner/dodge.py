"""Someone is coming at us in our own lane — head-on, or from behind without slowing — and there is no
other lane to go to.

Stopping dead in their path leaves it to them, and whoever drives on the wrong side is the last person to
leave it to. A good driver sees it early, slows, and moves out of the line they are on while still
rolling — over to the right, onto the edge of the road if it has to be; into the empty half on the left
only if the right is taken. Worked out from where they are heading as seen now; nothing is assumed about
who they are or what they will do beyond carrying on."""
from __future__ import annotations

import math

import numpy as np

from .around import roll_d
from planner.options import Cand, fmt_kind
from planner.predict import DT, TIMES


class Dodge:
    LEAD_S = 7.0     # start making room this long before we would meet
    ROOM = 0.35      # m to leave between the bodies
    EDGE = 1.7       # m past the edge of the lane we may use (gutter, verge) at low speed; less when faster and it comes from behind

    def __init__(self):
        self.oid = None
        self.tgt = 0.0
        self.until = -1.0
        self.steady = {}     # who it is -> holding its line across our lane since

    @staticmethod
    def _beside(w, ego, o, side) -> bool:
        """Is anybody beside us on that side (+1 right), or coming up there before we would be back?"""
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        for q in list(w.vehicles.values()) + list(w.actors.values()):
            if q is ego or q.id == o.id:
                continue
            dx, dy = q.x - ego.x, q.y - ego.y
            lon, lat = dx * ch + dy * sh, dx * sh - dy * ch
            if not 1.2 < side * lat < ego.lane.width + 2.0 or math.cos(q.h - ego.h) < 0.3 and q.v > 0.5:
                continue
            reach = (ego.length + getattr(q, "length", 4.5)) / 2
            if -reach - 2.0 - 2.5 * max(q.v - ego.v, 0.0) < lon < reach + 1.0 + 2.0 * max(ego.v - q.v, 0.0):
                return True
        return False

    def step(self, pl, opt, ego, prof, hyps, packed, ww):
        """(candidate, reason, focus) or None. `ww`: the agent coming at us in our lane, or None (whoever
        it is that will not stop: a wrong-way driver ahead, or a follower that has not braked)."""
        w, t = pl.world, pl.world.t
        o = ww
        if o is None and self.oid is not None and t < self.until:
            o = next((q for q in list(w.vehicles.values()) + list(w.actors.values()) if q.id == self.oid), None)
        if o is None or ego.in_lane_change or getattr(o, "crashed_at", -1.0) >= 0 or o.v < 0.3:
            self.oid = None
            return None
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        lon = (o.x - ego.x) * ch + (o.y - ego.y) * sh
        rear = math.cos(o.h - ego.h) > 0.0
        if (lon > (ego.length + o.length) / 2 or o.v < ego.v) if rear else lon < -(ego.length + o.length) / 2:
            self.oid = None                  # gone by (or, behind us, no longer catching up)
            return None
        gap = max(math.hypot(o.x - ego.x, o.y - ego.y) - (ego.length + o.length) / 2, 0.1)
        close = o.v - ego.v if rear else o.v + ego.v
        if gap / max(close, 0.5) > self.LEAD_S and self.oid != o.id:
            return None
        # everyone where the predictions put them; for this one, simply carrying on as it goes
        rows = [i for i, h in enumerate(hyps) if h.obj.id != o.id or h.label in ("road", "cv", "lane")]
        if not rows:
            return None
        sub = [hyps[i] for i in rows]
        pk = tuple(np.asarray(a)[rows] for a in packed)

        # which line is it on, across our lane? (where it is now, carried on along the way it goes)
        j = int(np.argmin((opt.px - o.x) ** 2 + (opt.py - o.y) ** 2))
        c_, s_ = math.cos(opt.ph[j]), math.sin(opt.ph[j])
        lat = (o.x - opt.px[j]) * s_ - (o.y - opt.py[j]) * c_
        vx, vy = (o.vx, o.vy) if hasattr(o, "vx") else (o.v * math.cos(o.h), o.v * math.sin(o.h))
        meet = gap / max(close, 0.5)
        if not rear and self.oid != o.id and abs(vx * s_ - vy * c_) > max(0.45 * o.v, 1.0):
            return None                      # it is sweeping across our way (a left turn), not coming down it:
                                             # to the side is where it is going — slow down for it instead
        if abs(vx * s_ - vy * c_) > 0.3 or o.id not in self.steady:
            self.steady = {o.id: t}
        lat += float(np.clip((vx * s_ - vy * c_) * min(meet, 1.0), -1.5, 1.5))
        apart = (o.width + ego.width) / 2 + self.ROOM
        half = ego.lane.width / 2 - ego.width / 2
        # (or it is over in another lane altogether and we keep to ours, a little off its middle or not)
        clear_of_it = abs(ego.d) < 0.3 or (abs(lat) >= apart and abs(ego.d) <= half + 0.05)
        if abs(ego.d - lat) >= apart and clear_of_it and self.oid != o.id:
            return None                      # it goes by as it is
        # To the right. Whoever is on our side of the road belongs on our left: the moment they notice, that is
        # where they go back to — meeting them there is the one thing that must not happen (battery,
        # head_on_crossover: drifted over the line, came back, and we had moved left). Left only round
        # someone who has held their line in our lane for a good while, with no room on the right.
        sides = []
        held = t - self.steady[o.id] > 2.0
        for side in ((self.tgt > 0) * 2.0 - 1.0,) if self.oid == o.id and self.tgt else (1.0, -1.0) if held or rear else (1.0,):
            tgt = side * max(side * lat + apart, 0.0)
            # (at speed the verge is a risk of its own: not for a bump from behind. A head-on is worse than any verge)
            edge = min(max(self.EDGE - 0.15 * max(ego.v - 4.0, 0.0), 0.3), self.EDGE) if rear else self.EDGE
            far = half + edge if side > 0 else ego.lane.width + 0.4
            if self._beside(w, ego, o, side):
                far = half                       # someone is there (or about to be): our own lane is all we have
            sides.append(side * min(abs(tgt), far))
        best = None
        for tgt in sides:
            # (never braking in front of someone who runs into us from behind)
            for a in (1.5, 0.0, -1.0) if rear else (1.5, 0.0, -1.0, -2.5, -5.0, -8.0):
                a = max(a, -prof.get("brake_max", 8.0))
                c = Cand(f"Make room {'right' if tgt > 0 else 'left'} · {a:+.1f} m/s²", opt, "const", a)
                pl._rollout(c, ego, prof, max(4.0 if a > 0 and not rear else ego.v, ego.v + 3.0 if a > 0 and rear else 0.1))
                if rear and opt.stop_s is not None and c.s.max() > opt.stop_s + 0.3:
                    continue                 # (out of its way, not out into the junction)
                dn, yaw = roll_d(ego.d, lambda s, g=tgt: g, c.s, c.v, DT)
                x, y = np.interp(c.s, opt.ps, opt.px), np.interp(c.s, opt.ps, opt.py)
                h = np.interp(c.s, opt.ps, opt.ph)
                c.x, c.y, c.h = x + dn * np.sin(h), y - dn * np.cos(h), h - yaw
                r = pl._real_room([c], sub, pk, ego)[id(c)]
                k = min(int(np.searchsorted(TIMES, meet)), len(dn) - 1)
                sc = 6.0 * min(r, self.ROOM) - 1.5 * abs(tgt - dn[k])   # out of its line by the time we meet
                sc -= 2.0 if tgt < 0 and not rear else 0.8 if tgt < -half - 0.1 else 0.0
                sc -= 0.1 * float(np.mean(c.v)) + 0.02 * abs(a)
                if best is None or sc > best[0]:
                    best = (sc, c, tgt, r)
        if best is None:
            return None
        _, c, tgt, r = best
        stay = Cand("stay", opt, "const", -8.0)
        pl._rollout(stay, ego, prof, ego.v)
        stay.x, stay.y = np.interp(stay.s, opt.ps, opt.px), np.interp(stay.s, opt.ps, opt.py)
        stay.h = np.interp(stay.s, opt.ps, opt.ph)
        stay.x, stay.y = stay.x + ego.d * np.sin(stay.h), stay.y - ego.d * np.cos(stay.h)
        if r < 0.15 and (r < 0.0 or rear) and pl._real_room([stay], sub, pk, ego)[id(stay)] > r - 0.1:
            return None                      # moving would not get us clear: stand, do not add to it
        self.oid, self.tgt, self.until = o.id, tgt, t + 1.5
        c.nudge, c.ok, c.why, c.score = tgt, True, "", 0.0
        how = "is running up on us and not slowing" if rear else "is coming at us in our lane"
        return c, f"{fmt_kind(o).capitalize()} #{o.id} {how} — moving {'right' if tgt > 0 else 'left'} out of its way", [o.id]
