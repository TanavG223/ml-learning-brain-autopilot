"""Whose turn it is: signals, stop signs, left turns, people at and on the road. Gives stop points and times; judges nobody's safety."""
from __future__ import annotations

import math

import numpy as np

from brain.sight import YELLOW_MIN_S, observed_signal, walk_inferred
from brain.tracks import Vehicle
from planner.junction import travel_times
from planner.options import Option


class RightOfWay:
    """Part of EgoPlanner (planner/ego.py)."""

    KERB_WAIT_S = 2.0  # s a person standing beside our path at a crossing holds us before we pass slowly
    # ---- people ------------------------------------------------------------------------------------
    PED_ACC = 3.0     # how hard a person can start off towards the road (m/s²) ...
    PED_VMAX = 3.5    # ... up to a run (m/s)
    PED_TURN_S = 0.5  # someone not heading for the road first has to turn / start
    REACT_S = 0.3     # our own delay before the brakes bite (one plan + actuator)

    def _left_wait(self, conn, at, ego: Vehicle):
        """Permissive left turn: distance along our path at which to wait (just short of the oncoming
        lanes), or None if the gap in oncoming traffic is big enough to turn now / we're already across.
        `at` = path distance to the start of the connector (negative once we're on it)."""
        w = self.world
        confs = w.left_conflicts(conn.id)
        if not confs:
            return None
        z0 = at + min(c[0] for c in confs)  # path distance to the conflict zone
        z1 = at + max(c[1] for c in confs)
        if z0 < ego.length / 2 - 1.0:
            # nose already in the oncoming lanes: never stop there, clear them
            return None
        # time to get through the whole conflict zone from here (accelerating ~2 m/s², cap 9 m/s)
        d = z1 + ego.length / 2 + 1.5
        v, t, x = max(ego.v, 0.0), 0.0, 0.0
        while x < d and t < 15.0:
            v = min(v + 2.0 * 0.1, 9.0)
            x += v * 0.1
            t += 0.1
        if w.oncoming_eta(conn.id, ego, seen=self._light(conn) if conn.signal is not None else None) > t + 2.5:
            return None
        return max(z0 - ego.length / 2 - 1.0, 0.0)

    def _sign_wait(self, conn, at, dist, ego: Vehicle):
        """A junction without signals where our turn path `conn` has to give way (stop sign, yield sign, or
        a left across oncoming traffic): why we must hold at the line, or None when it is our turn.
        `at` = path distance to the start of the turn path, `dist` = front bumper to the line."""
        w = self.world
        if conn.control == "stop":
            # the law: a full stop at the line, every time. Remember having made it for this turn path.
            # (a stop is the wheels at rest — creeping up behind a queue at walking pace is not one: taking
            # 0.2 m/s for it, the car rolled a stop sign at 0.17 m/s and drove on)
            if ego.v < 0.05 and dist < 4.0:
                self._sign_stopped = (conn.id, w.t)
            done = getattr(self, "_sign_stopped", None)
            if done is None or done[0] != conn.id:
                return "stop sign"
        confs = w.conflicts(conn.id)
        if not confs:
            return None
        if at + min(c[0] for c in confs) < ego.length / 2 - 1.0:
            return None  # nose already in the shared space: never stop there, clear it
        # time to get through all of it from here (accelerating ~2 m/s², cap 9 m/s)
        d = at + max(c[1] for c in confs) + ego.length / 2 + 1.5
        v, t, x = max(ego.v, 0.0), 0.0, 0.0
        while x < d and t < 15.0:
            v = min(v + 2.0 * 0.1, 9.0)
            x += v * 0.1
            t += 0.1
        # judged from where the others are and how fast they move (their intentions are not known)
        if w.cross_eta(conn, ego, know_routes=False) > t + 2.0:
            return None
        if conn.control == "stop":
            return "cross traffic (stop sign)"
        return "oncoming traffic (left turn)" if conn.pri == 1 else "traffic on the main road (yield)"

    def _light(self, conn):
        """(colour, seconds we have watched it show that) of the head for the turn path `conn`, as our
        front camera reads it; (None, 0) when it cannot. Its timing is never looked up: how long a colour
        has been on is what we have seen of it. A reading holds for a moment when the head drops out."""
        if conn.signal is None:
            return "G", 1e9
        t = self.world.t
        key = (conn.signal, conn.phase)
        m = self._lamps.get(key)
        if m is None or m[3] != t:
            col = observed_signal(self.world, conn, self.world.ego, self.cond.vis)
            if col is not None:
                watched = m is not None and t - m[3] < 0.5
                if not watched:
                    m = self._lamps[key] = [col, t, False, t]
                elif m[0] != col:
                    m[0], m[1], m[2] = col, t, True
                m[3] = t
                if len(self._lamps) > 60:
                    self._lamps = {k: v for k, v in self._lamps.items() if t - v[3] < 5.0}
        if m is None or t - m[3] > 1.0:
            return None, 0.0
        return m[0], t - m[1]

    def _yellow_left(self, conn) -> float:
        """Seconds of yellow we can still count on: the legal minimum from the moment we saw it come on.
        It was already yellow when it came into view: none."""
        col, seen = self._light(conn)
        m = self._lamps.get((conn.signal, conn.phase))
        return max(YELLOW_MIN_S - seen, 0.0) if col == "Y" and m is not None and m[2] else 0.0

    def _own_signal(self, route, ego: Vehicle):
        """Our next signalled movement and what its head shows us: what it implies for everyone else at
        that junction (cross traffic, people at the crossings) is all we know about their lights."""
        for ln in [ego.lane, *(self.world.map.lanes[i] for i in self.route_lanes(route, ego.lane))]:
            if ln.signal is not None:
                return ln, self._light(ln)[0]
        return None

    def _amber_go(self, conn, dist, ego: Vehicle) -> bool:
        """Yellow-light dilemma: we *could* stop, but someone is tailgating us and stopping hard
        would invite a rear-end crash. If we can legally clear the junction before red (entering on
        yellow is legal in the US), go instead of braking."""
        w = self.world
        v = ego.v
        if v < 4.0 or dist <= 0.0:
            return False
        b_req = v * v / (2.0 * dist)
        if b_req < 1.8:
            return False  # gentle stop: a follower can handle that
        fol = w.lane_follower(ego.lane.id, ego.s, ego, max_dist=60.0)
        if fol is None or fol[1].v < 3.0:
            return False
        gap = ego.s - fol[0] - (ego.length + fol[1].length) / 2
        headway = gap / max(fol[1].v, 0.1)
        # a follower within ~2.5 s has to react to our brake lights *and* brake as hard as we do:
        # distracted drivers don't (rear-ends are the most common crash type at signals)
        if headway > 2.5:
            return False
        t_left = self._yellow_left(conn)
        t_enter = dist / v
        return t_enter < t_left - 0.3  # we will be past the stop line while it is still yellow

    def _right_hook(self, bounds, lanes, ego: Vehicle):
        """(stop distance, bike) if a right turn ahead would cut across a cyclist coming up on our right."""
        dist = None
        for lid, at in bounds[1:]:
            if getattr(lanes[lid], "movement", None) == "right":
                dist = at - ego.length / 2 - 0.6
                break
            if at > 40.0:
                return None
        if dist is None or dist > 40.0:
            return None
        if dist < -1.0 and ego.v > 2.0:
            return None  # already turning at speed: committed (the safety layer still guards us)
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        w = self.world
        for o in list(w.vehicles.values()) + list(w.actors.values()):
            if o is ego or getattr(o, "kind", "") not in ("bike", "moto", "scooter"):
                continue
            dx, dy = o.x - ego.x, o.y - ego.y
            lon = dx * ch + dy * sh
            lat = -dx * sh + dy * ch
            if not (-35.0 < lon < max(dist, 0.0) + 6.0 and -5.5 < lat < -0.6):
                continue
            vx, vy = getattr(o, "vx", None), getattr(o, "vy", None)
            if vx is None:
                vx, vy = o.v * math.cos(o.h), o.v * math.sin(o.h)
            v_along = vx * ch + vy * sh
            if v_along < 1.0:
                continue
            t_bike = (max(dist, 0.0) + 3.0 - lon) / v_along
            t_clear = (max(dist, 0.0) + ego.length + 6.0) / max(ego.v, 1.5)
            if t_bike < t_clear + 1.5:
                return max(dist, 0.0), o
        return None

    @classmethod
    def _reach_time(cls, gap, v0):
        """Soonest a person `gap` m from the side of our path, moving towards it at v0, can be in it."""
        a, vm = cls.PED_ACC, cls.PED_VMAX
        v0 = min(max(v0, 0.0), vm)
        d_acc = (vm * vm - v0 * v0) / (2 * a)
        if gap <= d_acc:
            return (-v0 + math.sqrt(v0 * v0 + 2 * a * gap)) / a
        return (vm - v0) / a + (gap - d_acc) / vm

    def _people(self):
        w = self.world
        out = list(w.peds.values())
        out += [a for a in w.actors.values() if getattr(a, "kind", "") in ("ped", "child")]
        return out

    def _ped_envelope(self, opt: Option, ego, prof):
        """Speed limit along opt.ps (99 = none) that keeps us able to deal with anyone near the path who
        is *not* in it and not predicted into it — the person on the kerb who might step out.

        For each one: t_reach = the soonest they could be in our path (from how far off they are and how
        they are moving). There is a highest speed v_s at which we are always either still able to stop
        short of them (firm braking after our reaction time) or already past before they could arrive.
        Up to the point where passing first is certain we hold v_s (approached at comfortable braking);
        from that point on nothing holds us back. Far-off people give v_s above the speed limit: no effect.
        Time-to-conflict and stopping distance decide, never a blanket 'pedestrian nearby' crawl."""
        people = self._people()
        if not people or len(opt.ps) < 3:
            return None
        px, py, ps, ph = opt.px, opt.py, opt.ps, opt.ph
        front = ego.length / 2
        b = min(6.0, 0.75 * prof.get("brake_max", 8.0))
        a_c = 0.8 * prof["comfort"]
        v_top = float(opt.plim.max()) + 1.0
        cap = None
        own = getattr(self, "_own_sig", None)
        for p in people:
            dx, dy = p.x - ego.x, p.y - ego.y
            if dx * dx + dy * dy > 75.0 ** 2:
                continue
            d2 = (px - p.x) ** 2 + (py - p.y) ** 2
            j = int(np.argmin(d2))
            sp = float(ps[j])
            if sp < front + 0.5 or j >= len(ps) - 1:
                continue  # beside / behind us, or beyond the end of the path
            gap = math.sqrt(float(d2[j])) - ego.width / 2 - 0.5 * float(getattr(p, "width", 0.6))
            if gap < 0.4:
                continue  # in our path (or at its edge): a leader / a hard prediction, not a 'might'
            hh = float(ph[j])
            y = -(p.x - px[j]) * math.sin(hh) + (p.y - py[j]) * math.cos(hh)
            vy = -p.vx * math.sin(hh) + p.vy * math.cos(hh)
            v_tow = -vy if y > 0 else vy
            delay = 0.0 if (v_tow > 0.3 or self._poised(p, own)) else self.PED_TURN_S
            t_reach = delay + self._reach_time(gap, v_tow)
            tau = t_reach - self.REACT_S
            if tau <= 0.05:
                vs = 1.5
            else:
                disc = b * b * tau * tau - 2.0 * b * 0.5
                vs = max(b * tau + (math.sqrt(disc) if disc > 0 else 0.0), 1.5)
            if vs >= v_top:
                continue
            s_c = sp - front - vs * t_reach  # where our centre is when passing first becomes certain
            if s_c <= 0.0:
                continue  # already that close: we are past before they could get here
            if cap is None:
                cap = np.full(len(ps), 99.0)
            pre = ps <= s_c
            cap[pre] = np.minimum(cap[pre], np.sqrt(vs * vs + 2.0 * a_c * (s_c - ps[pre])))
        return cap

    def _poised(self, p, own):
        """Standing at the end of a crossing they may use right now (no signal there, or their WALK is on
        as far as our own light tells us): they can step off without first having to turn or look.
        (Not one they have stood at, open, for a whole gap offer: see _not_crossing_here.)"""
        if getattr(p, "v", 0.0) > 0.4:
            return False
        m = self.world.map
        if not m.crosswalks:
            return False
        for cw in m.crosswalks_near(p.x, p.y, 30.0):
            for (ax, ay), (bx, by) in ((cw.a, cw.b), (cw.b, cw.a)):
                if (p.x - ax) ** 2 + (p.y - ay) ** 2 < 2.5 ** 2:
                    wk = walk_inferred(cw, own[0], own[1]) if own else (None if cw.signal is not None else "WALK")
                    if wk != "DW" and not self._declined(p.id, math.atan2(by - ay, bx - ax)):
                        return True
        return False

    def _is_settled(self, hp, t) -> bool:
        """The 'stays where it is' hypothesis of a person we have watched stand still for a whole gap offer
        — off the roadway. Someone standing *in* the road (a jaywalker who has stopped in our lane) is
        never settled: whatever they do next happens in front of us, and we keep our full distance. (The
        first version of this rule did not ask, and drove round two people standing in the lane, at
        2 m/s and 0.3 m, into one of them — hazard battery, jaywalker_group, seed 102.)"""
        return (hp.kind == "ped" and hp.label == "cv" and getattr(hp.obj, "v", 0.0) < 0.3
                and self.agents.still_for(hp.obj.id, t) > self.GAP_OFFER_S
                and not self._in_roadway(hp.obj))

    def _in_roadway(self, o) -> bool:
        """Is this person standing on the road itself (on a lane, or on a path through a junction), as the
        map shows it — not on the pavement beside it?"""
        m = self.world.map
        for kinds, pad in ((("drive", "ramp"), 0.3), (("connector",), 0.0)):
            ln, _ = m.nearest_lane(o.x, o.y, kinds=kinds)
            if ln is not None and abs(ln.poly.project(o.x, o.y)[1]) < ln.width / 2 + pad:
                return True
        return False

    def _settled(self, hyps, packed, t):
        """`packed` with no growth in the bubble round people we have watched stand still for a whole gap
        offer (their 'stays where it is' hypothesis only; anything predicted to move keeps its own)."""
        rows = [i for i, hp in enumerate(hyps) if self._is_settled(hp, t)]
        if not rows:
            return packed
        HX, HY, M, R, m0_, m1_, ex_ = packed
        m1_ = m1_.copy()
        m1_[rows] = 0.0
        return HX, HY, M, R, m0_, m1_, ex_

    def _declined(self, pid, direction) -> bool:
        """Has this person stood at the crossing that leads off in `direction`, free to use it, for
        longer than a gap offer?"""
        t = self.world.t
        for d, t0, _ in self._open_since.get(pid, ()):
            if abs((d - direction + math.pi) % (2 * math.pi) - math.pi) < 0.05:
                return t - t0 > self.GAP_OFFER_S
        return False

    def _not_crossing_here(self, hyps, t):
        """Someone standing at the end of a crossing that is open to them may step off: the predictor
        says so, and we slow for it. But standing there is evidence too. A person who has had the
        crossing free for a whole gap offer and has not moved is not about to use it — they are waiting
        for the other light, or for a friend. "You go — no? then I go" used to start counting only once
        we had stopped for them: four people at a corner waiting for the cross street's light held us at a
        green light for nine seconds, in full view the whole way down the block. The count starts when
        the evidence does: from the first frame we see them standing at an open crossing. It is kept per
        crossing — when the lights change and the *other* crossing opens to them, that is a new offer —
        and it ends the moment they move. Only what the cameras and our own light show is used."""
        seen, still = {}, set()
        for h in hyps:
            if h.kind == "ped" and getattr(h.obj, "v", 0.0) < 0.3:
                still.add(h.obj.id)
                if h.label == "cross":
                    seen.setdefault(h.obj.id, []).append(float(h.h[0]))
        new = {}
        for pid, was in self._open_since.items():
            if pid in still:  # (a frame without the prediction — we were going to be past first — is not a reset)
                keep = [e for e in was if t - e[2] <= 1.0]
                if keep:
                    new[pid] = keep
        for pid, dirs in seen.items():
            rows = new.setdefault(pid, [])
            for d in dirs:
                for e in rows:
                    if abs((e[0] - d + math.pi) % (2 * math.pi) - math.pi) < 0.05:
                        e[2] = t
                        break
                else:
                    rows.append([d, t, t])
        self._open_since = new
        if not new:
            return hyps
        return [h for h in hyps if not (h.label == "cross" and h.kind == "ped" and self._declined(h.obj.id, float(h.h[0])))]

    def _ped_binding(self, keep: Option, ego):
        """Is someone beside the road holding our speed down right now (within the next ~40 m)?"""
        if keep.ped_cap is None:
            return False
        m = keep.ps <= 40.0
        return bool((keep.ped_cap[m] < self._v_des - 0.5).any())

    def _go_times(self, opt: Option, ego, prof):
        """(distance, time) along this path if we pull away / keep going as briskly as this drive allows."""
        if opt.go is None:
            opt.go = travel_times(ego.v, max(prof["amax"], 0.5), opt.ps, opt.vcap, max(self._v_des, 2.0),
                                  lag=0.3 if ego.v < 0.5 else 0.0)
        return opt.go
