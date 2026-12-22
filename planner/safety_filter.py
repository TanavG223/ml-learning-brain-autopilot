"""The hard rules every candidate has to pass, whatever it would score: signals and stop lines, bends, room to stop, and a
collision check against every way each road user may go (safety/checks.py does the geometry)."""
from __future__ import annotations

import math

import numpy as np

from brain.hdmap import is_hw
from brain.tracks import Actor, Ped, Vehicle
from nav.router import LEGACY as LC_LEGACY
from planner.options import EASE_BEND, Option, fmt_kind
from planner.predict import TIMES, K, pack, predict, rear_threat
from safety.checks import body_gap, collision_check_oriented, rss_min_gap

PASS_GAP = 0.3  # m of daylight between bodies that a pass needs, at the least


class SafetyFilter:
    """Part of EgoPlanner (planner/ego.py)."""

    def _filter(self, p):
        """Turns down every candidate that breaks a hard rule or comes too close to where anybody may be. What is left is safe."""
        back_urg, blocker, cands, ego, manual_throttle = p.back_urg, p.blocker, p.cands, p.ego, p.manual_throttle
        opts, prof, route, t, w, wanted = p.opts, p.prof, p.route, p.t, p.w, p.wanted
        o0 = opts[0]
        d0 = float(o0.d_of_t[0]) if len(o0.d_of_t) else 0.0  # where we really are across the lane (+right)
        hyps_all = predict(w, ego, model=self.agents, own=self._own_sig, vis_m=self.cond.vis,
                           path=(o0.px + d0 * np.sin(o0.ph), o0.py - d0 * np.cos(o0.ph), o0.ps))
        self._update_erratic(hyps_all)
        hyps_all = self._not_crossing_here(hyps_all, t)
        # Data-driven (learned) vehicle modes are *soft*: they shape the cost (slow down / keep
        # distance when real-traffic data says a manoeuvre is plausible) but cannot on their own veto
        # every option and trigger emergency braking — that caused phantom stops next to parked
        # trucks. Rule/kinematic hypotheses stay hard constraints; pedestrians' learned modes stay hard.
        ch0, sh0 = math.cos(ego.h), math.sin(ego.h)

        def is_soft(h):
            if h.label == "signal":
                # a car signalling into our lane from beside / behind us has to wait for a gap (our
                # lane is occupied by us) — a caution, not a certainty. One signalling *ahead* of us
                # is about to pull in front: make room for it (hard).
                o = h.obj
                along = (o.x - ego.x) * ch0 + (o.y - ego.y) * sh0
                return along < (ego.length + getattr(o, "length", 4.5)) / 2 + 2.0
            return (h.label == "learned" and h.kind != "ped") or h.label in ("wander", "brakecheck")
        # "you go — no? then I go": someone we've been stopped for (a car nosing in, a person at the
        # kerb) has stayed still for a while after we gave them the gap. Stop waiting on what they
        # *might* do; plan on what they ARE doing (standing still) and creep past at a speed we can stop
        # from. The moment they actually move, every hypothesis comes back (they're no longer still).
        # (already stuck longer than one gap offer: the next still body gets a short one, not another 4 s)
        stuck = self._stall_since is not None and t - self._stall_since > self.GAP_OFFER_S
        expired = {oid for oid, t0 in self._waiting_on.items()
                   if t - t0 > self.GAP_OFFER_S or (stuck and t - t0 > 1.5)}
        expired = {h.obj.id for h in hyps_all if h.obj.id in expired and getattr(h.obj, "v", 0.0) < 0.3}
        self._gap_expired = expired
        if expired:
            hyps_all = [h for h in hyps_all if h.obj.id not in expired or h.label in ("cv", "lane")]
        soft = [h for h in hyps_all if is_soft(h)]
        hyps = [h for h in hyps_all if not is_soft(h)]
        packed = pack(hyps)
        # someone we have watched stand still for a whole gap offer: their body is where it is. The
        # bubble that grows with time is for people whose next move we know nothing about; four people
        # waiting at a corner have shown theirs. (Whether we could still stop if one stepped off after
        # all is what the envelope is for — _ped_envelope — and the moment one moves this no longer applies.)
        packed = self._settled(hyps, packed, t)
        if self.cond.margin_extra > 0.0 and len(hyps):
            # blurrier measurements (rain / fog / snow): everyone gets a little more room
            # — in proportion to how far away they are (camera position error grows with range; a box
            # 3 m off the bumper is measured almost exactly even in fog)
            dist_h = np.array([math.hypot(h.obj.x - ego.x, h.obj.y - ego.y) for h in hyps])
            packed = (packed[0], packed[1], packed[2], packed[3],
                      packed[4] + self.cond.margin_extra * np.clip(dist_h / 30.0, 0.15, 1.0),
                      packed[5], packed[6])
        m0_base = packed[4].copy()  # margins before the adaptive padding (used to rank emergency escapes)
        if self.agents.tracks or self.erratic:
            # adapt: a wider safety margin around agents that have shown themselves unpredictable /
            # dangerous. One extra margin (not stacked), capped: the circle model already over-states
            # a car's width, and a bigger bubble would make a normal pass one lane over look like a
            # collision (phantom emergencies are dangerous too).
            m0 = packed[4]
            for i, hp in enumerate(hyps):
                if hp.obj.v <= 0.5:
                    continue
                extra = 0.4 * self.agents.risk(hp.obj.id)
                if self.erratic.get(hp.obj.id, -1.0) > t:
                    extra = max(extra, 0.5)
                m0[i] += min(extra, 0.5)
        if expired:
            # someone standing still after we offered them the gap: their body is where it is — no
            # growing 'might drift' bubble (we pass at crawl speed, see the creep cap above)
            rows = [i for i, hp in enumerate(hyps) if hp.obj.id in expired]
            if rows:
                HX, HY, M, R, m0_, m1_, ex_ = packed
                m0_, m1_ = m0_.copy(), m1_.copy()
                m0_[rows] = 0.0
                m1_[rows] = 0.0
                packed = (HX, HY, M, R, m0_, m1_, ex_)
        EX = np.stack([c.x for c in cands])
        EY = np.stack([c.y for c in cands])
        EH = np.stack([c.h for c in cands])
        keep_mask = np.array([c.opt.lat == "keep" for c in cands])
        # Agents that are *behind* us (rear / side-rear): a predicted hit more than 2 s out is the
        # follower's job to avoid (they see us, we are not cutting them off) — it must not veto
        # stopping for a red light or trigger an emergency swerve. Imminent (< 2 s) rear/side threats
        # stay hard; later ones become a soft cost.
        chh, shh = math.cos(ego.h), math.sin(ego.h)
        rear = np.array([not isinstance(h.obj, Ped) and h.kind not in ("ped", "child")
                         and (h.obj.x - ego.x) * chh + (h.obj.y - ego.y) * shh < -ego.length / 2
                         # mid lane change we are cutting INTO the target lane: only a car directly
                         # behind our body is 'our follower' — traffic coming up the lane we're entering
                         # is our problem, not theirs
                         and (not ego.in_lane_change
                              or abs(-(h.obj.x - ego.x) * shh + (h.obj.y - ego.y) * chh) < 1.2)
                         for h in hyps], bool)
        # pedestrians behind our rear bumper: we only drive forward, so staying in lane can never hit them
        # (one walking into our back is on them) — without this, a person standing at the rear of a
        # stopped car looks like an 'imminent hit' for every option and freezes us in place
        ped_rear = [i for i, h in enumerate(hyps)
                    if (isinstance(h.obj, Ped) or h.kind in ("ped", "child"))
                    and (h.obj.x - ego.x) * chh + (h.obj.y - ego.y) * shh < -ego.length / 2 + 0.2]
        if ped_rear:
            HX, HY, M, R, m0_, m1_, ex_ = packed
            ex_ = ex_.copy()
            ex_[ped_rear] = True
            packed = (HX, HY, M, R, m0_, m1_, ex_)
        rear_late = None
        self._rear_threat = None
        packed_lc = packed  # for lane changes: someone coming up the lane we move into is OUR problem
        if rear.any():
            HX, HY, M, R, m0_, m1_, ex_ = packed
            late = np.where(TIMES >= 2.0)[0]
            rows = np.where(rear)[0]
            Mr = np.zeros_like(M)
            Mr[np.ix_(rows, late)] = M[np.ix_(rows, late)]
            M0 = M
            M = M.copy()
            M[np.ix_(rows, late)] = False
            packed = (HX, HY, M, R, m0_, m1_, ex_)
            rear_late = (HX, HY, Mr, R, m0_, m1_, ex_)
            # cutting in front of traffic in another lane is never 'the follower's job'
            same = np.array([abs(-(h.obj.x - ego.x) * shh + (h.obj.y - ego.y) * chh) < 1.6 for h in hyps], bool)
            rows_same = np.where(rear & same)[0]
            Ml = M0.copy()
            Ml[np.ix_(rows_same, late)] = False
            packed_lc = (HX, HY, Ml, R, m0_, m1_, ex_)
        first_k, hyp_idx = collision_check_oriented(EX, EY, EH, ego.length, ego.width, packed, keep_mask)
        # Somebody abreast in a lane of their own and holding it: driving past them is ordinary. The circles above
        # make a truck half a metre wider on each side than it is, and on top of that came the extra room for bad
        # weather or a driver we doubt: together a normal pass became a crash about to happen (flat-out braking in
        # the rain for oncoming cars that never left their lane). So while we stay in our lane they are judged
        # body to body, where they really are. The moment they start across they are no longer holding their lane
        # and get all of it; moving toward them (a lane change) keeps all of it too.
        passing = [i for i, h in enumerate(hyps) if self._holds_own_lane(h, o0)]
        if passing and keep_mask.any():
            ki = np.where(keep_mask)[0]
            HX, HY, M, R, m0_, m1_, ex_ = packed
            M = M.copy()
            M[passing] = False
            fk_p, hi_p = collision_check_oriented(EX[ki], EY[ki], EH[ki], ego.length, ego.width,
                                                  (HX, HY, M, R, m0_, m1_, ex_), keep_mask[ki])
            fk_p, hi_p = np.array(fk_p), np.array(hi_p)
            hs = [hyps[i] for i in passing]
            gap = body_gap(EX[ki][:, None, :], EY[ki][:, None, :], EH[ki][:, None, :], ego.length, ego.width,
                           np.stack([h.x for h in hs])[None], np.stack([h.y for h in hs])[None],
                           np.stack([h.h for h in hs])[None],
                           np.array([h.obj.length for h in hs])[None, :, None],
                           np.array([h.obj.width for h in hs])[None, :, None])  # (cands, them, times)
            close = (gap < PASS_GAP) & np.stack([h.valid for h in hs])[None]
            close &= ~ex_[passing][None, :, None]  # those behind us keep their own distance, as above
            for n in range(len(ki)):
                if close[n].any():
                    k = int(close[n].any(axis=0).argmax())
                    if k < fk_p[n]:
                        fk_p[n], hi_p[n] = k, passing[int(close[n][:, k].argmax())]
            first_k, hyp_idx = np.array(first_k).copy(), np.array(hyp_idx).copy()
            first_k[ki], hyp_idx[ki] = fk_p, hi_p
        if packed_lc is not packed and (~keep_mask).any():
            lci = np.where(~keep_mask)[0]
            fk2, hi2 = collision_check_oriented(EX[lci], EY[lci], EH[lci], ego.length, ego.width, packed_lc,
                                                keep_mask[lci])
            first_k = np.array(first_k).copy()
            hyp_idx = np.array(hyp_idx).copy()
            first_k[lci] = fk2
            hyp_idx[lci] = hi2
        # comfort buffer: same check with a padded ego (≈1.5 m front/back, 0.3 m each side)
        # (stopped vehicles are left out: driving past a parked car/truck one lane over is normal —
        # we handle those with a pass-slowly speed cap below instead of a 'don't move' penalty)
        # (and so are people we have watched stand still for a whole gap offer: walking pace past someone
        # waiting at the corner is normal too. A 'keep 2.3 m away' cost made standing still score better
        # than turning right past four people at a kerb — on a green light, until impatience outweighed it.
        # What we owe them is being able to stop if they move: the speed envelope, _ped_envelope.)
        moving = [h for h in hyps if ((isinstance(h.obj, Ped) or h.kind in ("ped", "child")) and not self._is_settled(h, t))
                  or h.obj.v >= 0.5]
        buf_k, _ = collision_check_oriented(EX, EY, EH, ego.length + 3.0, ego.width + 0.6, pack(moving), keep_mask)
        buf_pen = {id(c): 2.0 * (1.0 - buf_k[i] / K) for i, c in enumerate(cands)}
        if rear_late is not None:
            rk, rki = collision_check_oriented(EX, EY, EH, ego.length, ego.width, rear_late, keep_mask)
            for i, c in enumerate(cands):
                if rk[i] < K:
                    # a follower we can see is closing too fast and not braking will not sort it out
                    # for us: get out of its way early (mirror + gap checks still apply)
                    o_r = hyps[rki[i]].obj
                    al = (o_r.x - ego.x) * chh + (o_r.y - ego.y) * shh
                    lt = -(o_r.x - ego.x) * shh + (o_r.y - ego.y) * chh
                    w_r = 3.0
                    if abs(lt) < 1.6 and rear_threat(o_r, ego, al):  # a follower in *our* lane
                        w_r = 9.0
                        self._rear_threat = o_r
                    buf_pen[id(c)] += w_r * (1.0 - rk[i] / K)
        if soft:
            soft_k, soft_i = collision_check_oriented(EX, EY, EH, ego.length, ego.width, pack(soft), keep_mask)
            for i, c in enumerate(cands):
                if soft_k[i] < K:
                    buf_pen[id(c)] += 6.0 * soft[soft_i[i]].prob * (1.0 - soft_k[i] / K)
        # discretionary-LC gate only when the keep lane is calm: anything coming at us in our path or
        # a pedestrian near it means a lane change may be the escape, never "settling in".
        beast_ahead = None
        ch0, sh0 = math.cos(ego.h), math.sin(ego.h)
        reach = ego.v * ego.v / 6.0 + 2.0 * ego.v + 20.0
        for hp in hyps:
            ob = hp.obj
            if "animal" not in getattr(ob, "flags", ()) or ob.v < 0.5:
                continue
            al = (ob.x - ego.x) * ch0 + (ob.y - ego.y) * sh0
            lt = -(ob.x - ego.x) * sh0 + (ob.y - ego.y) * ch0
            if 0.0 < al < reach and abs(lt) < 12.0:
                beast_ahead = ob
                break
        ped_near = self._ped_binding(opts[0], ego)
        lc_calm = self._wrong_way_in_path(opts[0], ego) is None and not ped_near
        lo = opts[0].lead_obj
        if lc_calm and lo is not None and opts[0].lead_gap is not None and opts[0].lead_gap < 30.0 and lo.v < 2.0:
            lc_calm = False  # crawling/stopped car right ahead: getting around it isn't lane-hopping
        for i, c in enumerate(cands):
            if not lc_calm:
                break
            if c.opt.lat == "keep" and first_k[i] < K:
                ob = hyps[hyp_idx[i]].obj
                vx, vy = getattr(ob, "vx", 0.0), getattr(ob, "vy", 0.0)
                vh = math.atan2(vy, vx) if (vx or vy) else ob.h
                if (getattr(ob, "kind", "") in ("ped", "child", "bike", "animal", "debris") or ob.v < 0.5
                        or math.cos(vh - ego.h) < 0.5):
                    lc_calm = False  # our lane holds a hazard, not just a slower car
        risky_ids = set()
        for i, c in enumerate(cands):
            if first_k[i] < K:
                hp = hyps[hyp_idx[i]]
                c.ok = False
                note = f" ({hp.risk_note})" if hp.risk_note else ""
                c.why = f"collision risk with {fmt_kind(hp.obj)} #{hp.obj.id} in {TIMES[first_k[i]]:.1f}s{note}"
                c.focus.append(hp.obj.id)
                risky_ids.add(hp.obj.id)
            if manual_throttle is not None:
                continue
            o = c.opt
            if c.ok and o.stop_s is not None and c.s.max() > o.stop_s + 0.3:
                c.ok = False
                c.why = {"red light": "would run the red light", "yellow light": "would enter on yellow (can stop)",
                         "intersection exit blocked": "would block the intersection",
                         "lane ends": "lane ends"}.get(o.stop_why, "must yield: " + o.stop_why)
                if o.stop_obj is not None:
                    c.focus.append(o.stop_obj.id)
            if c.ok:
                kap = np.interp(c.s, o.ps, o.kap)
                lat = c.v * c.v * kap
                over = lat > prof["lat"] + 0.5
                if over.any():
                    # already in the bend a bit quicker than we like (a real motorway link, comma2k19: people
                    # take it at 3.1 m/s², every option was turned down and we braked flat out for nothing):
                    # nobody can take back the speed we have now. Losing it smoothly is all there is to do —
                    # as long as the tyres are nowhere near their limit.
                    easing = np.maximum(c.v[0] - EASE_BEND * TIMES, 0.0) + 0.3
                    over &= (lat > 1.7 * prof["lat"]) | (c.v > easing)
                if over.any():
                    c.ok = False
                    c.why = f"too fast for curve ({lat.max():.1f} m/s² lateral)"
            if c.ok:
                # can we still stop for the leader / stop line after this manoeuvre?
                v_end, s_end = c.v[-1], c.s[-1]
                gaps = []
                if o.lead_gap is not None:
                    gaps.append((o.lead_gap + float(o.lead_disp(TIMES[-1])) - s_end, o.lead_obj))
                if o.stop_s is not None:
                    gaps.append((o.stop_s - s_end + 0.5, None))
                for g, obj in gaps:
                    # leave room at standstill to steer around whatever we stopped behind
                    # (≈ 6 m on the highway, 3 m in town); stop lines keep the old 2 m
                    margin = 2.0 if obj is None else (6.0 if is_hw(ego.lane) else 4.0)
                    if obj is not None:
                        # it cannot stop on the spot either. Half of the way it would need braking flat out counts:
                        # not all of it, because it may run into something itself. (Counting none of it made us
                        # brake for any gap under 2.6 s on real motorways: control/shadow.py.)
                        vl = o.lead_v_at(TIMES[-1])
                        g += 0.5 * vl * vl / (2 * 8.5)
                    need = v_end * v_end / (2 * max(g - margin, 0.1)) if v_end > 0.1 else 0.0
                    if (obj is not None and g < margin and o.lead_gap is not None
                            and g < o.lead_gap - 0.3 and o.lead_v_at(TIMES[-1]) < 0.5):
                        # would end up (stopped or still crawling in) too close behind a stopped car to
                        # steer around it later — a crawl is no excuse to eat the standstill gap
                        need = 99.0
                    if need > 6.0:
                        c.ok = False
                        what = f"{fmt_kind(obj)} #{obj.id}" if obj is not None else o.stop_why
                        c.why = f"could not stop in time for {what} afterwards"
                        if obj is not None:
                            c.focus.append(obj.id)
                        break
            if o.lat == "abort":
                continue  # back where we came from: only the collision check below decides
            if (c.ok and o.lat != "keep" and o.lat != wanted and o.lead_obj is not None and o.lead_gap is not None
                    and o.lead_gap < 45.0 and o.lead_obj.id in self._recent_problem_ids(t)):
                c.ok = False
                c.why = f"would pull in behind erratic {fmt_kind(o.lead_obj)} #{o.lead_obj.id} again"
            if (c.ok and o.lat != "keep" and self.passing is not None and o.lead_obj is not None
                    and o.lead_obj.id == self.passing[0] and o.lead_obj.v < 0.5):
                c.ok = False
                c.why = f"would merge back behind stalled {fmt_kind(o.lead_obj)} #{o.lead_obj.id}"
            if (c.ok and o.lat not in ("keep", "abort") and o.lat != wanted and not (self.lc_request and self.lc_request[0] == o.lat) and blocker is None
                    and self._problem is None and lc_calm):
                # discretionary lane change (just 'faster'): no ping-pong. Not right after another one,
                # and not out of the lane the route needs soon (we'd only have to come straight back).
                if t - getattr(self, "_last_lc_t", -99.0) < prof["settle"]:
                    c.ok = False
                    c.why = "just changed lanes — settling in first"
                elif route is not None:
                    stay = route.cost(ego.lane.id, ego.s)
                    go = route.follow_cost(o.lane.id, o.s0)
                    if (go > stay + 1.0 and ego.lane.lc_ok_until - ego.s < 300.0) or back_urg.get(o.lat, 0.0) > 0.3:
                        c.ok = False
                        c.why = "staying in this lane for the route ahead"
            if (c.ok and o.lat not in ("keep", "abort") and o.lat != wanted
                    and (blocker is None or getattr(blocker[0], "v", 0.0) > 2.0)
                    and back_urg.get(o.lat, 0.0) > 0.6 and not (self.lc_request and self.lc_request[0] == o.lat)):
                # no lane change we merely like (an erratic driver to get away from, keeping right) takes us
                # into a lane that splits off before we could get back (designed city, merge in the rain,
                # 9305: away from a car that braked hard, then 'keep right', into an exit-only lane 100 m
                # before the split — carried off the route; it counted the braking car, still at 12 m/s, as
                # 'blocking'). Only something standing in our lane or the driver's own request moves us over
                # there; a slow one we follow. Dropping back keeps us on the route.
                c.ok = False
                c.why = "not passing it into a lane that leaves the route"
            if c.ok and o.lat not in ("keep", "abort") and beast_ahead is not None:
                # a moving animal ahead: brake in our lane, don't start sideways — its next jump is anyone's
                # guess, and the lane we'd pick looks clear only until it bolts into it (CISS 28260: a
                # 'faster lane' change the moment the deer showed, then it went left too). One standing
                # still in the road we can go round like anything else.
                c.ok = False
                c.why = f"animal #{beast_ahead.id} ahead — braking in lane, not swerving"
                c.focus.append(beast_ahead.id)
            if c.ok and o.lat != "keep":
                why = self._lc_gap_check(o, ego)
                if why:
                    c.ok = False
                    c.why = why
        p.EH, p.EX, p.EY, p.buf_pen, p.first_k, p.hyp_idx, p.hyps = EH, EX, EY, buf_pen, first_k, hyp_idx, hyps
        p.keep_mask, p.m0_base, p.packed, p.packed_lc, p.risky_ids = keep_mask, m0_base, packed, packed_lc, risky_ids

    @staticmethod
    def _holds_own_lane(h, keep: "Option") -> bool:
        """A vehicle that is beside our path (not in it), pointing along it or straight against it, and not
        moving sideways: it is in a lane of its own and keeping to it."""
        o = h.obj
        if h.label not in ("lane", "cv") or not isinstance(o, Vehicle) or isinstance(o, Actor):
            return False
        if abs(o.d_dot) >= 0.25 or abs(o.d) > 0.8:
            return False
        j = int(np.argmin((keep.px - o.x) ** 2 + (keep.py - o.y) ** 2))
        ph = float(keep.ph[j])
        # sideways off our path, not merely far from it: whoever follows us is behind its start, not beside it
        beside = abs(-(o.x - keep.px[j]) * math.sin(ph) + (o.y - keep.py[j]) * math.cos(ph))
        return beside > 2.4 and abs(math.cos(o.h - ph)) > 0.94

    def _odd_oncoming(self, ego: Vehicle):
        """Somebody coming the other way, not far off, whom we have seen wander or drive against the rules:
        nothing to brake hard for while they are in their lane, but a reason to ease off and be ready."""
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        for v in self.world.vehicles.values():
            if v is ego or v.v < 2.0 or math.cos(v.h - ego.h) > -0.9:
                continue
            dx, dy = v.x - ego.x, v.y - ego.y
            if not (0.0 < dx * ch + dy * sh < 80.0 and abs(-dx * sh + dy * ch) < 8.0):
                continue
            tr = self.agents.tracks.get(v.id)
            if self.erratic.get(v.id, -1.0) > self.world.t or (tr and (tr.excursions > 0.5 or tr.weave > 0.6)):
                return v
        return None

    def _blocked_lead(self, keep: "Option", ego: Vehicle):
        """A stopped vehicle in our lane that is *not* just queueing (light, traffic jam, crosswalk,
        pedestrian in front of it): a stalled/double-parked/broken-down car or truck. Returns
        (vehicle, gap) once we have watched it sit still for a moment, else None."""
        w = self.world
        t = w.t
        obj, gap = keep.lead_obj, keep.lead_gap
        hw = is_hw(ego.lane)
        # highway: a stopped car in a live lane is a hazard to get away from early (move over at
        # speed, long before we would have to stop behind it); city: only once we're close
        # highway: also a lead crawling far below the limit with open road ahead of it (slowing to a
        # stop in a live lane / broken down) — following it down to a crawl invites a rear-end
        crawl = 2.0
        if hw and obj is not None and getattr(obj, "lane", None) is not None \
                and ego.v > 0.6 * float(ego.lane.speed_limit):
            # only while we're still at speed (move over early); once we've slowed, pulling out at a
            # crawl into 60 mph traffic is worse than waiting — back to the stopped-car rule
            crawl = max(2.0, 0.45 * float(obj.lane.speed_limit))
        # a lane vehicle, or a free-moving one (a wreck spun across the lane, a car stopped at an angle)
        # — both are a stopped car in our way; only lane vehicles can be 'queueing'
        lane_veh = isinstance(obj, Vehicle) and not obj.is_ego and obj.lane.kind in ("drive", "ramp")
        free_veh = isinstance(obj, Actor) and obj.v < 0.5
        # (debris lying in the lane is the same problem: it is never going to move)
        ok = ((lane_veh and getattr(obj, "kind", "") in ("car", "truck", "bus")
               or free_veh and getattr(obj, "kind", "") in ("car", "truck", "bus", "debris"))
              and gap is not None and gap < (220.0 if hw else 45.0) and obj.v < (crawl if hw else 0.5)
              and ego.lane.kind in ("drive", "ramp"))
        if ok and lane_veh:
            # queued behind someone else (a jam, not a lone slow car)?
            ld = w.lane_leader(obj.lane.id, obj.s, obj, max_dist=60.0 if hw else 25.0)
            if ld is not None and ld[0] - obj.s - (obj.length + ld[1].length) / 2 < (40.0 if hw else 12.0) \
                    and ld[1].v < max(3.0, obj.v + 3.0):
                ok = False
        if ok and lane_veh and not hw:
            # waiting at the end of its lane for a light / junction / crosswalk?
            dist_end = obj.lane.length - obj.s - obj.length / 2
            if dist_end < 18.0:
                ok = False
        if ok:
            # somebody on foot in front of it (multiple-threat: never pass a car stopped for a pedestrian)
            ch, sh = math.cos(obj.h), math.sin(obj.h)
            fx = obj.x + ch * obj.length / 2
            fy = obj.y + sh * obj.length / 2
            for p in w.peds.values():
                lon = (p.x - fx) * ch + (p.y - fy) * sh
                lat = -(p.x - fx) * sh + (p.y - fy) * ch
                if not (-3.0 < lon < 20.0 and abs(lat) < 7.0):
                    continue
                if p.crosswalk is not None or p.waiting:
                    ok = False
                    break
                ln, _ = w.map.nearest_lane(p.x, p.y)
                if ln is not None and abs(ln.poly.project(p.x, p.y)[1]) < ln.width / 2 + 0.5:
                    ok = False  # someone on foot on the roadway in front of it
                    break
        if not ok:
            self.blocked_since.clear()
            self.blocked_wait = 0.0
            return None
        since = self.blocked_since.setdefault(obj.id, t)
        for k in [k for k in self.blocked_since if k != obj.id]:
            del self.blocked_since[k]
        self.blocked_wait = t - since
        if hw:
            self.blocked_wait += 3.0  # act at once on the highway
            return obj, gap
        return (obj, gap) if self.blocked_wait >= 1.5 else None

    def _problem_lead(self, keep: "Option", ego: Vehicle, v_des: float):
        """The car ahead in our lane, if it has shown it is worth getting away from: hard braking with
        nothing in front of it (brake-checking, distracted, lost driver) or dawdling far below the
        flow. Returns (vehicle, gap, score) or None. History is kept per vehicle id."""
        w = self.world
        t = w.t
        for d in (self.lead_brakes, self.lead_slow_since):
            for k in [k for k, v in d.items() if (v[-1] if isinstance(v, list) and v else v) < t - 90.0]:
                del d[k]
        obj, gap = keep.lead_obj, keep.lead_gap
        if not (isinstance(obj, (Vehicle, Actor)) and getattr(obj, "kind", "") in ("car", "truck", "bus", "moto")
                and gap is not None and gap < 90.0) or getattr(obj, "is_ego", False):
            return None
        # what is in front of *it*? braking for a queue / light ahead of it is normal, not erratic
        free_ahead = True
        if isinstance(obj, Vehicle):
            ld = w.lane_leader(obj.lane.id, obj.s, obj, max_dist=40.0)
            if ld is not None and ld[0] - obj.s < 30.0:
                free_ahead = False
            dist_end = obj.lane.length - obj.s
            if dist_end < 50.0:
                # its route is not observable, but the map is: any non-green signal / stop control on
                # the ways out of its lane is a normal reason to brake
                for sid in obj.lane.successors:
                    conn = w.map.lanes[sid]
                    if conn.signal is not None and self._light(conn)[0] != "G":
                        free_ahead = False
                        break
        if free_ahead and getattr(obj, "a", 0.0) < -2.5 and obj.v > 1.0:
            hist = self.lead_brakes.setdefault(obj.id, [])
            if not hist or t - hist[-1] > 3.0:
                hist.append(t)
        n_brk = len([x for x in self.lead_brakes.get(obj.id, []) if t - x < 60.0])
        slow = free_ahead and obj.v < min(0.7 * v_des, v_des - 4.0) and ego.v < v_des - 3.0
        if slow:
            self.lead_slow_since.setdefault(obj.id, t)
        else:
            self.lead_slow_since.pop(obj.id, None)
        slow_for = t - self.lead_slow_since.get(obj.id, t)
        # plus whatever else the behaviour model has learned about this driver (weaving, drifting out
        # of its lane, erratic speed) — the same response, generalised
        score = n_brk + (1.0 if slow_for > 8.0 else 0.0) + 2.5 * self.agents.risk(obj.id)
        return (obj, gap, score) if score >= 1.0 else None

    def _recent_problem_ids(self, t):
        return {k for k, v in self.lead_brakes.items() if any(t - x < 60.0 for x in v)}

    def _update_erratic(self, hyps):
        """Flag agents that drive against the lane direction or slide sideways outside a lane change."""
        w = self.world
        t = w.t
        for k in [k for k, u in self.erratic.items() if u < t]:
            del self.erratic[k]
        seen = set()
        for hp in hyps:
            o = hp.obj
            if o.id in seen or isinstance(o, Ped) or o.v < 2.0:
                continue
            seen.add(o.id)
            if isinstance(o, Actor):
                ln, _ = w.map.nearest_lane(o.x, o.y)
                if ln is None:
                    continue
                _, _, lh = ln.poly.at(ln.poly.project(o.x, o.y)[0])
                vh = math.atan2(o.vy, o.vx) if (o.vx or o.vy) else o.h
                rel = (vh - float(lh) + math.pi) % (2 * math.pi) - math.pi
                lat_v = abs(math.sin(rel)) * o.v
                if abs(rel) > 2.3 or lat_v > 0.6:
                    self.erratic[o.id] = t + 20.0
                    o.flags.add("erratic")

    def _gap_need(self, v_rear, v_front, behind: bool, press: float = 0.0) -> float:
        """Bumper-to-bumper room a lane change needs to the car that would then be behind us
        (behind=True) or ahead of us. Unhurried, it is the full following distance: the rear car
        stops in time even if the front one brakes as hard as the road allows and it only brakes
        moderately. The more the route presses (0..1), the nearer to what drivers accept to make
        their exit: the rear car's reaction time, plus what it takes to shed its extra speed — both
        cars are braking on the same road. Never less than that; the predicted-path check still
        has the last word."""
        mu = self.cond.mu_safe
        b_max = 8.0 if LC_LEGACY else max(8.0 * min(mu, 1.0), 2.0)  # nobody out-brakes the road's grip
        if behind:
            full = max(rss_min_gap(v_rear, v_front, rho=0.6, b_min=4.0 * mu, b_max=b_max), 3.0)
            # (at the last chance, with the signal on and the other in plain sight behind us going no faster,
            # two thirds of a second is what a good driver takes: 4 m at 6 m/s, and it lets us in)
            t_gap = 1.0 - (0.35 * max(2.0 * press - 1.0, 0.0) if v_rear <= v_front + 1.0 else 0.0)
            b = min(3.0, 6.0 * mu)
        else:
            full = max(rss_min_gap(v_rear, v_front, rho=0.4, b_min=5.0 * mu, b_max=b_max), 2.0)
            t_gap, b = 0.8, min(4.0, 7.0 * mu)
        if press <= 0.0:
            return full
        wet = 1.0 + 0.5 * (1.0 - min(mu, 1.0))
        tight = v_rear * t_gap * wet + max(v_rear * v_rear - v_front * v_front, 0.0) / (2.0 * b) + 2.0
        return full + (min(tight, full) - full) * min(press, 1.0)

    def _lc_gap_check(self, o: Option, ego: Vehicle):
        w = self.world
        press = self._lc_press if o.lat == self._lane_want[0] else self._prof["press0"]
        if ego.v < 3.0 and self._keep_gap is not None:
            # pulling out from (nearly) stopped: steering needs rolling distance before we are clear
            # (≈4.5 m of rolling clears a stopped car's corner at full lock; we stop ~6 m back on the
            # highway, so asking for more than that would make the move-over impossible from where we wait)
            room = 5.5 if is_hw(ego.lane) else 4.0
            if self._keep_gap < room:
                return f"not enough room to pull out ({self._keep_gap:.0f} m < {room:.0f} m)"
        lead = w.lane_leader(o.lane.id, o.s0, ego)
        fol = w.lane_follower(o.lane.id, o.s0, ego)
        if lead:
            g = lead[0] - o.s0 - (lead[1].length + ego.length) / 2
            need = self._gap_need(ego.v, lead[1].v, False, press)
            if g < need:
                return f"gap ahead too small ({g:.0f} m < {need:.0f} m) to {fmt_kind(lead[1])} #{lead[1].id}"
        if fol:
            f = fol[1]
            g = o.s0 - fol[0] - (f.length + ego.length) / 2
            need = self._gap_need(f.v, ego.v, True, press)
            if getattr(self, "_slow_hw_lc", False):
                # pulling out slowly on a highway: ≥ 4 s of clear lane at the speed that lane moves
                # (a crawl-speed lane change takes several seconds). Its speed is what we can see of
                # it: in a jam the cars ahead in it crawl like we do; with nothing ahead of the car
                # behind, assume it is getting back up to speed.
                v_lane = max(f.v, lead[1].v) if lead else max(f.v, 0.7 * float(o.lane.speed_limit))
                if LC_LEGACY:
                    v_lane = max(f.v, 0.7 * float(o.lane.speed_limit))
                if v_lane > ego.v + 3.0:
                    need = max(need, 4.0 * v_lane)
            if g < need:
                return f"gap behind too small ({g:.0f} m < {need:.0f} m) to {fmt_kind(f)} #{f.id}"
        # free-path agents (not on the lane graph) that are physically in the target lane
        for ac in w.actors.values():
            if ac.dead or abs(ac.x - ego.x) > 80 or abs(ac.y - ego.y) > 80:
                continue
            s_a, lat = o.lane.poly.project(ac.x, ac.y)
            if abs(lat) > o.lane.width / 2 + ac.width / 2 + 0.3:
                continue
            g = s_a - o.s0
            spd = ac.vx * math.cos(ego.h) + ac.vy * math.sin(ego.h)
            if g >= 0:
                gap = g - (ac.length + ego.length) / 2
                need = self._gap_need(ego.v, max(spd, 0.0), False, press)
                if gap < need:
                    return f"gap ahead too small to {fmt_kind(ac)} #{ac.id}"
            else:
                gap = -g - (ac.length + ego.length) / 2
                need = self._gap_need(max(spd, 0.0), ego.v, True, press)
                if gap < need:
                    return f"gap behind too small to {fmt_kind(ac)} #{ac.id}"
        return ""

    def _close_mover(self, ego):
        """A moving vehicle / bike whose body is within ~1 m of our front or ~0.35 m of our sides."""
        from brain.geometry import obb_overlap
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        # inflated ego box, shifted forward so the extra length is all at the front
        bx, by = ego.x + 0.5 * ch, ego.y + 0.5 * sh
        box = (bx, by, ego.h, ego.length + 1.0, ego.width + 0.7)
        for o in list(self.world.vehicles.values()) + list(self.world.actors.values()):
            if o is ego or getattr(o, "is_ego", False) or o.v < 0.5:
                continue
            if getattr(o, "kind", "") in ("ped", "child", "debris"):
                continue
            along = (o.x - ego.x) * ch + (o.y - ego.y) * sh
            if along < -(ego.length + getattr(o, "length", 4.5)) / 2:
                continue  # wholly behind us: our creeping forward does not close on it
            if obb_overlap(box, (o.x, o.y, o.h, o.length, o.width)):
                return o
        return None

    def _min_ttc(self, cands, first_k):
        ks = [first_k[i] for i, c in enumerate(cands[:len(first_k)]) if c.kind == "const" and c.opt.lat == "keep" and abs(c.a_target) < 1e-6]
        if ks and ks[0] < K:
            return float(TIMES[ks[0]])
        return None

    @staticmethod
    def _real_room(cs, hyps, packed, ego: Vehicle) -> dict:
        """For each of these keep-lane options: the least room it ever leaves between our body and any
        body it could meet (m; negative: they overlap). The bodies themselves where the prediction puts
        them — a person a little larger than their footprint — with none of the padding the safety layer
        adds, looked at twice per prediction step. Counts the same predictions the safety layer counts
        (not a follower's, not one that is late and behind us)."""
        on = packed[2].any(axis=2) & ~packed[6][:, None]  # (H, K)
        on2 = on[:, 1:] & on[:, :-1]
        HXc = np.stack([h.x for h in hyps])
        HYc = np.stack([h.y for h in hyps])
        HHc = np.stack([h.h for h in hyps])
        person = np.array([isinstance(h.obj, Ped) or h.kind in ("ped", "child") for h in hyps])
        HL = (np.array([h.obj.length for h in hyps]) + 0.6 * person)[:, None]
        HW = (np.array([h.obj.width for h in hyps]) + 0.6 * person)[:, None]

        def mid(a):
            return 0.5 * (a[..., 1:] + a[..., :-1])

        def mid_h(a):  # half-way between two headings, whichever way round the circle they are written
            return np.arctan2(np.sin(a[..., 1:]) + np.sin(a[..., :-1]), np.cos(a[..., 1:]) + np.cos(a[..., :-1]))

        out = {}
        for c in cs:
            g = body_gap(c.x[None, :], c.y[None, :], c.h[None, :], ego.length, ego.width, HXc, HYc, HHc, HL, HW)
            g2 = body_gap(mid(c.x)[None, :], mid(c.y)[None, :], mid_h(c.h)[None, :], ego.length, ego.width,
                          mid(HXc), mid(HYc), mid_h(HHc), HL, HW)
            out[id(c)] = min(float(g[on].min()) if on.any() else 9.0, float(g2[on2].min()) if on2.any() else 9.0)
        return out
