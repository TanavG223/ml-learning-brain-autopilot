"""Going round something that stands in our lane when the only room is on the other side of the road.

A dead truck on a two-lane road, a bus that does not move off, a row of double-parked vans: with no second
lane our way, waiting behind it is waiting for ever. What a good driver does: watch it for a moment to be
sure it is not just queueing, hang back far enough to be able to steer round it, edge out to the centre
line to see past it, and go when the other side is clear for as long as the whole thing takes — then get
back in at once.

Everything here is worked out from what the brain sees and the map: the bodies in view and how fast they
move, how much of the other lane is in view (a car we cannot see is assumed to be there, coming at the
speed the road allows), and how long we need. No scenario is recognised by name."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from brain.sight import _occluders, points_visible, upstream_points
from planner.options import Cand, fmt_kind
from planner.predict import DT, K

SLOPE_SMALL, SLOPE_BIG = 0.25, 0.4  # sideways per metre forward: an in-lane nudge / a deliberate swing out


def slope(d, tgt) -> float:
    return SLOPE_BIG if max(abs(d), abs(tgt)) > 1.0 else SLOPE_SMALL


def roll_d(d0, tgt_of_s, s_arr, v_arr, DT):
    """Our offset across the lane and heading off it over the horizon while steering toward the target for
    where we are along the road, with our own car's limits (the same as an in-lane nudge)."""
    sub = 4
    h = DT / sub
    d = float(d0)
    out_d, out_y = np.empty(len(v_arr)), np.empty(len(v_arr))
    for k in range(len(v_arr)):
        v = max(float(v_arr[k]), 0.0)
        tgt = tgt_of_s(float(s_arr[k]))
        rate = min(2.2, slope(d, tgt) * v)
        step = 0.0
        for _ in range(sub):
            err = tgt - d
            step = max(-rate * h, min(rate * h, err * min(1.0, h / 0.15)))
            d += step
        out_d[k] = d
        out_y[k] = math.atan2(step / h, max(v, 1.0))
    return out_d, out_y


def bend_speed(P):
    """How fast the road's own bends let anybody drive at each of these points along it (m/s)."""
    if len(P) < 3:
        return np.full(len(P), 60.0)
    d = np.diff(P, axis=0)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    ds = np.maximum(np.hypot(d[:, 0], d[:, 1]), 0.5)
    k = np.zeros(len(P))
    k[1:-1] = np.abs(np.diff(h)) / (0.5 * (ds[1:] + ds[:-1]))
    return np.sqrt(4.0 / np.maximum(k, 1e-3))


def on_foot(o) -> bool:
    return getattr(o, "kind", "") in ("ped", "child")


class GoAround:
    WATCH_S = 3.0     # a lone standing vehicle with a free road ahead of it: sure enough after this
    MOVED_S = 8.0     # ... if we have seen it drive a moment ago (it may be about to go on)
    V_EDGE = 3.0      # past it on the right, with a wheel on the edge of the road
    QUEUE_S = 15.0    # a row of them that has not moved an inch
    LINE_S = 75.0     # ... when it reaches up to a junction: longer than any light stays red
    KEEP_BACK = 9.0   # room to leave in front of us, to be able to swing out
    CLEAR = 0.55      # room to leave beside it
    PERSON_S = 6.0    # someone on foot who just stands there in the road: this long, with us stopped for them
    CLEAR_P, V_PERSON = 1.0, 2.2   # ... and then round them at a walk, well clear
    V_PASS = 7.0      # past a standing body: slow enough for a door or someone stepping out
    V_BLIND = 4.0     # ... and when we cannot see as far as we would like
    MARGIN_S = 1.5    # the other side has to stay free this much longer than we need

    def __init__(self):
        self.since: dict[int, float] = {}
        self.stood: dict = {}               # where each was when we began counting
        self.moved: dict[int, float] = {}   # when we last saw it moving
        self.t_look = -1.0
        self.mem: dict = {}                 # what we are going round, where we last saw it
        self.ids: tuple = ()
        self.what = ""
        self.phase = None          # None | "look" | "go"
        self.tgt = 0.0
        self.why = ""
        self.t_seen_clear = None
        self.v_top = self.V_PASS
        self.sure = False          # watched it for long enough
        self.hold_back = False     # stop well short of it, to be able to steer out (EgoPlanner reads this)

    def reset(self):
        self.phase, self.ids, self.tgt, self.t_seen_clear = None, (), 0.0, None
        self.mem = {}

    # ---------------------------------------------------------------- what is in the way
    @staticmethod
    def _extent(o, px, py, ph, ps):
        """(s of its near end, s of its far end, its left edge, its right edge) along / across our path."""
        j = int(np.argmin((px - o.x) ** 2 + (py - o.y) ** 2))
        c, s = math.cos(ph[j]), math.sin(ph[j])
        dx, dy = o.x - px[j], o.y - py[j]
        lon, lat = float(ps[j]) + dx * c + dy * s, dx * s - dy * c  # lat: + right
        rel = o.h - ph[j]
        hl = abs(math.cos(rel)) * o.length / 2 + abs(math.sin(rel)) * o.width / 2
        hw = abs(math.sin(rel)) * o.length / 2 + abs(math.cos(rel)) * o.width / 2
        return lon - hl, lon + hl, lat - hw, lat + hw

    def _standing(self, w, ego, opt, t):
        """The standing vehicles / debris in our lane ahead, nearest first, as one obstruction: the first
        within 45 m and any others close behind each other. None if it is (or may be) a queue for something."""
        half = ego.lane.width / 2
        rows = []
        for o in list(w.vehicles.values()) + list(w.actors.values()):
            if o is ego or getattr(o, "kind", "") not in ("car", "truck", "bus", "debris", "moto"):
                continue
            if abs(o.x - ego.x) > 90 or abs(o.y - ego.y) > 90:
                continue
            a, b, l, r = self._extent(o, opt.px, opt.py, opt.ph, opt.ps)
            if b < ego.length / 2 or a > 90.0 or r < -half + 0.35 or l > half - 0.35:
                continue
            rows.append((a, b, l, r, o))
        for p in list(w.peds.values()) + [q for q in w.actors.values() if on_foot(q)]:
            if getattr(p, "crosswalk", None) is None and abs(p.x - ego.x) < 25 and abs(p.y - ego.y) < 25:
                a, b, l, r = self._extent(p, opt.px, opt.py, opt.ph, opt.ps)
                if b > ego.length / 2 and a < 20.0 and r > -half - 0.3 and l < half + 0.3:
                    rows.append((a, b, l, r, p))
        rows.sort(key=lambda q: q[0])
        if t - self.t_look > 0.6:
            self.since.clear()
            self.stood.clear()       # we have not been watching: start counting afresh
        self.t_look = t
        for q in rows:
            if q[4].v < 0.3:
                self.since.setdefault(q[4].id, t)
                x, y = self.stood.setdefault(q[4].id, (q[4].x, q[4].y))
                if math.hypot(q[4].x - x, q[4].y - y) > 0.8:  # it creeps on now and then: it is driving, slowly
                    self.moved[q[4].id], self.since[q[4].id] = t, t
                    self.stood[q[4].id] = (q[4].x, q[4].y)
            elif q[4].v > 0.8:
                self.moved[q[4].id] = t
        for i in list(self.since):
            o = next((q[4] for q in rows if q[4].id == i), None)
            if o is None or o.v > 0.5:
                del self.since[i]
                self.stood.pop(i, None)
        if not rows or rows[0][4].id not in self.since or rows[0][0] - ego.length / 2 > 45.0:
            return None
        got = [rows[0]]
        for q in rows[1:]:
            if q[0] - got[-1][1] > 14.0:
                if q[4].v < 3.0 and q[0] - got[-1][1] < 30.0:
                    return None  # someone else slow just ahead of it: no room to get back in
                break
            if q[4].id not in self.since:
                return None      # it is moving up: a queue that is getting somewhere
            got.append(q)
        if got[-1][1] - got[0][0] > 32.0:
            return None
        # cars one behind the other up to the line of a junction are waiting for it, however long that takes
        to_line = ego.lane.length - ego.s - got[-1][1]
        lit = any({"hazard", "crashed"} & set(getattr(q[4], "flags", ())) or getattr(q[4], "kind", "") == "debris" for q in got)
        waiting = bool(ego.lane.successors) and not lit and (
            to_line < 10.0 and len(got) > 1 or 0.0 < to_line < 30.0 and self._hidden_ahead(w, ego, got[-1][1], to_line))
        line = self.LINE_S if waiting else self.QUEUE_S
        self.sure = all(t - self.since[q[4].id] >= (self.PERSON_S if on_foot(q[4]) else line if len(got) > 1 or waiting else self.MOVED_S if
                        t - self.moved.get(q[4].id, -99.0) < 60.0 else self.WATCH_S) for q in got)
        return got

    @staticmethod
    def _hidden_ahead(w, ego, end, to_line):
        """Is there road between the last of them and the junction that we cannot see (it hides whoever it may
        itself be waiting behind)?"""
        ln = ego.lane
        s = ego.s + end + np.arange(3.5, max(to_line, 3.6), 4.0)
        s = s[s < ln.length]
        if not len(s):
            return False
        x, y, _ = ln.poly.at(s)
        return not points_visible(w, ego, np.column_stack([x, y])).all()

    @staticmethod
    def _on_foot(w, got, opt, ids=()):
        """Someone on foot in front of or beside it on the roadway: that may be what it stands for."""
        a, b = got[0][0], got[-1][1]
        for p in w.peds.values():
            if p.id in ids:
                continue
            j = int(np.argmin((opt.px - p.x) ** 2 + (opt.py - p.y) ** 2))
            c, s = math.cos(opt.ph[j]), math.sin(opt.ph[j])
            lon = float(opt.ps[j]) + (p.x - opt.px[j]) * c + (p.y - opt.py[j]) * s
            lat = (p.x - opt.px[j]) * s - (p.y - opt.py[j]) * c
            if a - 3.0 < lon < b + 14.0 and (abs(lat) < 6.0 and (p.v > 0.3 or abs(lat) < 2.2)
                                             or p.crosswalk is not None and abs(lat) < 9.0):
                return True
        return False

    @staticmethod
    def _other_side(w, ego, opt, s_at):
        """The oncoming lane right beside ours at s_at along our path: (lane, arc length there, offset of
        its centre from ours). None where there is a median, a second lane our way, or nothing."""
        j = int(np.argmin(np.abs(opt.ps - s_at)))
        h = opt.ph[j]
        for off in (ego.lane.width, ego.lane.width + 0.8):
            x, y = opt.px[j] - off * math.sin(h), opt.py[j] + off * math.cos(h)
            ln, _ = w.map.nearest_lane(x, y, kinds=("drive",))
            if ln is None or ln.freeway:
                continue
            s, d = ln.poly.project(x, y)[:2]
            if abs(d) > 0.9:
                continue
            _, _, hl = ln.poly.at(s)
            if math.cos(float(hl) - h) > -0.8:
                return None  # that lane goes our way: a lane change is the answer, not this
            return ln, float(s), off + float(d)
        return None

    # ---------------------------------------------------------------- is the other side free
    def _clear(self, w, ego, opt, lane, s_ref, at_ref, s_end, t_need, cond, waited):
        """None if nothing can reach the stretch we use before we are back, else what may.
        `at_ref`: distance along our path of the point `s_ref` on the oncoming lane."""
        reach, vis_m = 260.0, cond.vis
        # nobody sees further than the weather lets them: whoever comes will be going no faster than about
        # what lets them stop within that
        b = 0.75 * cond.brake_max
        v_seen = -b + math.sqrt(b * b + 2.0 * b * 1.1 * vis_m)
        occ = _occluders(w, ego)
        # upstream of the oncoming lane = further along our road
        for D, P, V, ids in upstream_points(w, lane.id, s_ref, reach):
            at = at_ref + D
            on = at > ego.length / 2 + 3.0
            if not on.any():
                continue
            seen = points_visible(w, ego, P, vis_m, occluders=occ)
            lost = np.nonzero(on & ~seen)[0]
            if len(lost):
                k = int(lost[0])
                # as fast as the road allows — and as its bends do: whoever turns in here has to slow down for it
                v = np.minimum(np.minimum(1.05 * V, v_seen), bend_speed(P))[:k + 1]
                d_ = at[:k + 1]
                # nobody in sight up to there. A car that comes into view right then must either not get
                # to us in time, or have all the room it needs to see us and slow down gently
                late = float(np.sum(np.diff(d_, prepend=min(s_end, d_[0])) / v * (d_ > s_end))) if k else 0.0
                lack = late < t_need + self.MARGIN_S and not (d_ >= s_end + 1.5 * v + v * v / 6.0).any()
                if lack and waited > 12.0:
                    # it will never look better from here (fog, a bend), and standing in the road is no safe
                    # place either: enough if both of us could still stop, whenever a car comes into view
                    # (which is why we then go round at little more than a crawl)
                    ve, bf = self.V_BLIND, cond.brake_max
                    # the longer nothing changes, the less the worst case (the fastest car there could be,
                    # coming into view that very second) weighs against staying stuck here
                    k_ = 1.0 - 0.5 * min(max(waited - 15.0, 0.0) / 30.0, 1.0)
                    lack = not (d_ - ego.length / 2 >= k_ * (v + v * v / (2.0 * bf)) + 0.5 * ve + ve * ve / (2.0 * bf)).any()
                    self.v_top = min(self.v_top, ve)
                if lack:
                    return "can't see far enough past it yet"
            ids = set(ids)
            for o in list(w.vehicles.values()) + list(w.actors.values()):
                if o is ego or getattr(o, "kind", "") in ("ped", "child"):
                    continue
                j = int(np.argmin((P[:, 0] - o.x) ** 2 + (P[:, 1] - o.y) ** 2))
                if (P[j, 0] - o.x) ** 2 + (P[j, 1] - o.y) ** 2 > 2.9 ** 2:
                    continue
                if o.id in self.ids:
                    continue
                a = float(at[j]) - getattr(o, "length", 4.5) / 2
                if at[j] < -ego.length:
                    continue
                v = o.v
                if v < 0.5:
                    if a < s_end + 4.0:
                        return f"#{o.id} is standing on the other side"
                    # may pull away while we are out there
                    if a - s_end < 0.5 * 1.8 * t_need ** 2:
                        return f"#{o.id} may pull away toward us"
                    continue
                v = max(v, min(v + 2.0, 1.1 * float(V[j])))
                if a - v * (t_need + self.MARGIN_S) < s_end:
                    return f"oncoming #{o.id}"
        return None

    # ---------------------------------------------------------------- one planning step
    def step(self, pl, opt, ego, prof, hyps, packed, calm):
        """Returns (candidate, reason, focus ids, blinker) when this decides what the car does now, else
        None. `calm`: nothing else is going on (no emergency) — needed to start, not to finish."""
        w, t = pl.world, pl.world.t
        self.hold_back = False
        if ego.lane.kind != "drive" or ego.lane.freeway or ego.in_lane_change:
            if self.phase != "go":
                self.reset()
                return None
        got = None
        if self.phase == "go":
            # finish what we started: the same bodies, wherever they are now
            half_free = (ego.lane.width - ego.width) / 2
            # (something small right beside or behind the car drops out of the cameras' view: it is still there)
            rows = []
            for o in list(w.vehicles.values()) + list(w.actors.values()) + list(w.peds.values()):
                if o.id in self.ids:
                    self.mem[o.id] = SimpleNamespace(id=o.id, x=o.x, y=o.y, h=o.h, length=o.length, width=o.width,
                                                     v=o.v, kind=getattr(o, "kind", "car"))
            for o in self.mem.values():
                if o.id in self.ids:
                    ch, sh = math.cos(ego.h), math.sin(ego.h)
                    lon = (o.x - ego.x) * ch + (o.y - ego.y) * sh
                    if lon > 0:
                        a, b, l, r = self._extent(o, opt.px, opt.py, opt.ph, opt.ps)
                    else:
                        a, b, l, r = lon - o.length / 2, lon + o.length / 2, 0.0, 0.0
                    if b + ego.length / 2 + 0.8 > 0:
                        rows.append((a, b, l, r, o))
            rows.sort(key=lambda q: q[0])
            got = rows
            if not rows and abs(ego.d) < half_free:
                self.reset()
                return None
        else:
            got = self._standing(w, ego, opt, t)
            if got is None or self._on_foot(w, got, opt, {q[4].id for q in got}) or ego.lane.left:
                self.reset()
                return None
            if not self.sure:
                # not sure yet — but do not drive right up to a lone one: that leaves no room to steer out
                self.reset()
                self.hold_back = len(got) == 1 and (getattr(got[0][4], "kind", "") == "debris" or (
                    not ego.lane.right and ego.lane.length - ego.s - got[0][1] > 12.0))
                return None
            if ego.lane.right and w.map.lanes[ego.lane.right].kind == "drive" and t - self.since[got[0][4].id] < 20.0:
                self.reset()
                return None  # there is a lane our way to use first
        L2 = ego.length / 2
        if got:
            s0, s1 = got[0][0], got[-1][1]
            if self.phase != "go":
                left = min(q[2] for q in got)
                foot = any(on_foot(q[4]) for q in got)
                room_ = self.CLEAR_P if foot else self.CLEAR
                self.tgt = min(left - ego.width / 2 - room_, 0.0)
        else:
            s0 = s1 = -L2 - 1.0
        far = s1 + L2 + 1.0                       # our tail is past it
        spare = (ego.lane.width - ego.width) / 2
        own_side = False
        if self.phase != "go":
            # narrow, or far enough over: past it without leaving our side of the road at all
            right = max(q[3] for q in got) + ego.width / 2 + room_
            if self.tgt >= -spare - 0.1:
                own_side, self.v_top = True, 5.0
            elif right <= spare + 0.9 and abs(right - ego.d) < abs(self.tgt - ego.d):
                own_side, self.v_top, self.tgt = True, self.V_EDGE, max(right, 0.0)
            if foot:
                self.v_top = self.V_PERSON
        if self.phase != "go" and own_side:
            thing = False
            self.ids, self.what = tuple(q[4].id for q in got), fmt_kind(got[0][4])
            self.hold_back = True
            gap = s0 - L2
            if gap > 14.0 or ego.v > self.v_top + 1.0 or not calm or abs(self.tgt) < 0.3:
                return None
        elif self.phase != "go":
            # back in our lane before the end of this road: a junction is no place to be on the wrong side
            # (unless what lies there is no vehicle: it will not be gone when the light changes)
            room = ego.lane.length - ego.s
            back = far + abs(self.tgt) / SLOPE_BIG
            thing = all(getattr(q[4], "kind", "") == "debris" for q in got)
            at_ref = max(s0, 6.0)
            if thing and at_ref > room - 1.0:
                at_ref = max(room - 1.0, 0.0)
            os_ = self._other_side(w, ego, opt, at_ref)
            if os_ is None or (back + 2.0 > room and not (thing and (opt.stop_s is None or opt.stop_why not in ("red light", "yellow light")))) or self.tgt > -0.3:
                self.reset()
                return None
            lane, s_ref, off = os_
            if self.tgt < -(off + lane.width / 2 - ego.width / 2 - 0.2):
                self.reset()
                return None                       # it takes up more than the road has
            self.ids, self.what = tuple(q[4].id for q in got), fmt_kind(got[0][4])
            self.hold_back = True
            gap = s0 - L2
            in_lane = -max(0.0, (ego.lane.width - ego.width) / 2 - 0.05)
            # how long until we are back on our side
            v, s, tn = ego.v, 0.0, 0.0
            while s < back and tn < 25.0:
                v = min(v + 1.6 * 0.1, self.V_PERSON if foot else self.V_PASS)
                s += v * 0.1
                tn += 0.1
            if gap > 22.0 or ego.v > 6.0:
                return None                       # still coming up to it: the normal slowing-down is right
            self.v_top = self.V_PERSON if foot else self.V_PASS
            why = self._clear(w, ego, opt, lane, s_ref, at_ref, back, tn, pl.cond,
                              t - self.since[got[0][4].id])
            if why is None:
                self.t_seen_clear = self.t_seen_clear or t
            else:
                self.t_seen_clear = None
            sees = why is None and t - self.t_seen_clear >= 0.3
            if not (sees and calm):
                self.phase = "look"
                self.why = why or "making sure"
                if why is None or why.startswith("can't see"):
                    # edge out to the centre line to see past it — inside our own lane, at walking pace
                    if abs(ego.d - in_lane) > 0.15 and gap > 5.3 and calm:
                        c = self._cand(Cand, opt, ego, pl, prof, 0.6, 1.4, lambda s: in_lane, DT, K,
                                       "Edge out to see past it", stop=gap - 5.0)
                        if self._room(pl, c, hyps, packed, ego) > 0.3:
                            c.nudge = in_lane
                            return c, f"Edging out to see past {fmt_kind(got[0][4])} #{self.ids[0]} (it isn't moving)", \
                                list(self.ids), "left"
                if ego.v < 0.5 and gap < 22.0:
                    c = self._cand(Cand, opt, ego, pl, prof, -1.5, 0.0, lambda s: ego.d, DT, K, "Wait to go round")
                    c.nudge = in_lane if ego.d < -0.2 else ego.d
                    return c, f"Waiting to go round {fmt_kind(got[0][4])} #{self.ids[0]} — {self.why}", \
                        list(self.ids), "left"
                return None

        # ---- out and round
        tgt = self.tgt
        half_free = spare
        o = next((q[4] for q in got), None)
        off_again = self.phase == "go" and any(q[4].v > 0.8 and not on_foot(q[4]) for q in got) and s1 > -L2
        if off_again:
            # it has driven on: nothing to go round any more. Back in behind it as soon as our nose is clear
            clear_at = 0.0 if s0 > L2 + 1.0 else 1e9

            def where(s):
                return 0.0 if s >= clear_at else tgt
        else:
            def where(s):
                return tgt if s < far else 0.0

        def try_(where, accs):
            best = None
            for a in accs:
                a = max(a, -prof.get("brake_max", 8.0))
                c = self._cand(Cand, opt, ego, pl, prof, a, self.v_top, where, DT, K, f"Go round · {a:+.1f} m/s²",
                               stop=None if opt.stop_s is None or ego.v > 0.5 and opt.stop_s < 0.3 else max(opt.stop_s, 0.0))
                r = self._room(pl, c, hyps, packed, ego)
                if self.phase != "go":
                    return (r, c) if r > 0.25 and (
                        opt.stop_s is None or opt.stop_s > far or thing and opt.stop_s > 0.8) else None
                if r > 0.25:
                    return r, c
                # (fastest first.) With no room to spare anywhere, the slower way wins as soon as it keeps us any
                # further off: a few centimetres given away every tick end in contact
                if best is None or r > best[0] + 0.005:
                    best = (r, c)
            return best

        if off_again:
            best = try_(where, (0.8, 0.0, -1.5, -3.0, -6.0) if s0 > L2 + 4.0 else (-1.5, -3.0, -6.0))
            if best[0] <= 0.25:
                # too late to drop back in behind it: past it then, it is only just setting off
                vo = max(q[4].v for q in got)
                far2 = far + vo * max(far, 0.0) / max(max(ego.v, 4.0) - vo, 1.0)

                def where_on(s):
                    return tgt if s < far2 else 0.0
                on = try_(where_on, (1.6, 0.8, 0.0, -1.5, -3.0))
                if on[0] > best[0]:
                    best, where, off_again = on, where_on, False
        else:
            best = try_(where, (1.6, 0.8, 0.0, -1.5, -3.0, -6.0))
        if best is None:
            self.phase = "look"
            return None
        if self.phase != "go":
            w.event("info", f"Going round {self.what} #{self.ids[0]}")
        self.phase = "go"
        c = best[1]
        c.nudge = where(0.1 * ego.v)
        if o is None or s1 < -L2:
            txt = "Past it — moving back into our lane"
        elif off_again:
            txt = f"{self.what.capitalize()} #{o.id} is driving on — back in behind it"
        elif abs(tgt) <= half_free + 0.95:
            txt = f"Going round {self.what} #{o.id} — it isn't moving and there is room beside it"
        else:
            txt = f"Going round {self.what} #{o.id} — it isn't moving and the other side is clear"
        if best[0] < 0.25:
            txt = "Holding up while going round — someone is in the way"
        out, back_ = ("left", "right") if tgt < 0 else ("right", "left")
        sig = out if abs(ego.d) < abs(tgt) - 0.4 and s0 > 0 else (back_ if far < 1.0 and abs(ego.d) > half_free else None)
        return c, txt, list(self.ids), sig

    @staticmethod
    def _room(pl, c, hyps, packed, ego):
        return pl._real_room([c], hyps, packed, ego)[id(c)] if len(hyps) else 9.0

    @staticmethod
    def _cand(Cand, opt, ego, pl, prof, a, vtop, where, DT, K, name, stop=None):
        c = Cand(name, opt, "const", a)
        pl._rollout(c, ego, prof, vtop if ego.v <= vtop else ego.v)
        if ego.v > vtop + 0.3 and a > -0.8:
            c.a_target = c.target0 = -0.8
        elif ego.v >= vtop - 0.05 and a > 0:
            c.a_target = c.target0 = 0.0
        if stop is not None:       # only this far
            c.v = np.where(c.s < stop, c.v, 0.0)
            c.s = np.minimum(c.s, stop)
        dn, yaw = roll_d(ego.d, where, c.s, c.v, DT)
        x, y = np.interp(c.s, opt.ps, opt.px), np.interp(c.s, opt.ps, opt.py)
        h = np.interp(c.s, opt.ps, opt.ph)
        c.x, c.y, c.h = x + dn * np.sin(h), y - dn * np.cos(h), h - yaw
        c.ok, c.why, c.score = True, "", 0.0
        return c
