"""Choosing among what passed the safety filter, and saying why."""
from __future__ import annotations

import numpy as np

from brain.hdmap import is_hw
from brain.tracks import Ped
from planner import options
from planner.options import MPH, Cand, fmt_kind
from planner.predict import TIMES, K


class Scoring:
    """Part of EgoPlanner (planner/ego.py)."""

    def _score(self, p):
        """Among what is safe: progress, comfort, room, the route. Scores are written on the candidates."""
        back_urg, blocker, buf_pen, cands, ego, forced = p.back_urg, p.blocker, p.buf_pen, p.cands, p.ego, p.forced
        lane_need, lane_urg, manual_throttle, opts, prof = p.lane_need, p.lane_urg, p.manual_throttle, p.opts, p.prof
        route, run, static_side, t, v_des, w, wanted = p.route, p.run, p.static_side, p.t, p.v_des, p.w, p.wanted
        ww = self._wrong_way_in_path(opts[0], ego)
        squeeze = self._tailgater(ego)  # someone glued to our bumper and still closing
        req = self.lc_request[0] if self.lc_request else None
        best_cost = min((o.route_cost for o in opts), default=0.0)
        ww_lanes = set()
        if ww is not None:
            # which of our candidate lanes is it actually in (it may be past the next junction, on
            # the continuation of that lane)?
            for o_ in opts:
                if o_.lane.id not in ww_lanes and self._in_lane_ahead(o_.lane, ww[0].x, ww[0].y):
                    ww_lanes.add(o_.lane.id)
            # only something actually in one of OUR lanes counts (not oncoming traffic next to us)
            ww = (ww[0], ww[1], next(iter(ww_lanes))) if ww_lanes else None
        ww_escape = ww is not None and any(o_.lat != "keep" and o_.lane.id not in ww_lanes for o_ in opts)
        if ww is not None and ww_lanes:
            # never move INTO the lane of a car coming at us head-on — no route preference (a turn
            # coming up, keep-right) is worth that. Re-join the route after it has passed.
            for c in cands:
                if c.ok and c.opt.lat != "keep" and c.opt.lane.id in ww_lanes:
                    c.ok = False
                    c.why = f"{fmt_kind(ww[0])} #{ww[0].id} is coming the wrong way in that lane"
        for c in cands:
            if not c.ok:
                continue
            o = c.opt
            sc = -prof["pace"] * float(np.mean(np.maximum(v_des - c.v, 0.0)))  # speed tracking / progress
            a_first = c.a_target if c.kind == "const" else float(c.a[0])
            sc -= 0.12 * a_first * a_first
            sc -= 0.15 * abs(c.a[0] - self.prev_a_cmd)
            if c.a.min() < -prof["comfort"]:
                sc -= 1.5 + 0.5 * (-prof["comfort"] - c.a.min())
            # (how much the driver wants to get on never buys down what keeps people safe: these weigh as much
            # more as progress does)
            safe = max(0.6, 4.0 * prof["pace"])
            if o.ped_cap is not None:
                # faster than we could stop from if someone beside the road stepped out
                sc -= safe * float(np.maximum(c.v - np.interp(c.s, o.ps, o.ped_cap), 0.0).max())
            if o.sig_cap is not None:
                sc -= safe * float(np.maximum(c.v - np.interp(c.s, o.ps, o.sig_cap), 0.0).mean())
            # a tailgater closing on our bumper: a brief nudge (< 2 mph) over the limit to open the gap beats
            # being rear-ended; moving over to let them by is better still
            over = np.maximum(c.v - np.interp(c.s, o.ps, o.plim) - max(0.85 if squeeze else 0.4, run), 0.0)
            if self._closer is not None:
                # someone is running up on us and not slowing: the sooner we match their speed the less it
                # takes, and every bit of braking we don't need is a bit they have to do
                sc -= 0.8 * self._closer[2] * float(np.mean(np.maximum(self._closer[1] - c.v, 0.0)))
            if squeeze and o.lat != "keep":
                sc += 1.5
            sc -= max(1.0, 6.5 * prof["pace"]) * float(over.max())
            if self._v_vis < v_des + 0.5 and self._v_vis < float(ego.lane.speed_limit):
                # faster than we can stop within what we can see (fog bank, white-out): get down to it
                # now — firmly, not at a comfortable crawl
                sc -= 2.0 * safe * float(np.mean(np.maximum(c.v - max(self._v_vis, 3.0) - run, 0.0)))
            if ww is not None:
                # a wrong-way driver is coming down our road. Get out of its lane if we can; if we
                # stay in it, bleed speed *now* (shrinks closing speed and crash energy) instead of
                # waiting for the TTC to get short.
                if o.lane.id in ww_lanes or (not ww_lanes and o.lane.id == ww[2]):
                    if ww_escape:
                        # slow to a crawl but keep rolling: a car at 0 m/s cannot steer out of the way
                        sc -= 0.8 * float(np.maximum(c.v - 4.0, 0.0).mean()) + 0.1 * float(c.v.mean())
                    else:
                        # nowhere to go (single lane / every other lane blocked): stop as early as
                        # possible — every metre we don't drive is room for it to stop or swerve
                        # (while there is still time: get slow, not stopped — see planner/dodge.py)
                        meet = ww[1] / max(ww[0].v + ego.v, 1.0)
                        press = float(np.clip((9.0 - meet) / 4.0, 0.0, 1.0))
                        sc -= (0.6 + 3.4 * press) * float(np.maximum(c.v - 5.0 * (1.0 - press), 0.0).mean())
                else:
                    sc += 3.0 if o.lat != "keep" else 0.0
                    sc -= 0.1 * float(c.v.mean())
            for lon, cap, lon1 in static_side:
                # pass a stopped bus/truck/car slowly: a door, a passenger or a kid can come out in front
                k = int(np.searchsorted(c.s, max(lon, 0.0)))
                k1 = int(np.searchsorted(c.s, max(lon1, 0.0), side="right"))
                if k < K and k1 > k:
                    ex = np.maximum(c.v[k:k1] - cap, 0.0)  # mean, not max: slowing down inside the zone counts
                    sc -= 2.0 * float(ex.max()) * (k > 0) + 4.0 * float(ex.mean())
            if options.DEBUG_SCORES is not None:
                options.DEBUG_SCORES.append((c.name, round(sc, 3), o.ped_cap is not None, round(float(over.max()), 2),
                                     round(float(c.v.max()), 2), round(buf_pen[id(c)], 3)))
            if c.kind == "follow":
                sc += 0.15
            if o.lead_gap is not None and c.v[-1] > 1.0:
                hw = (o.lead_gap + float(o.lead_disp(TIMES[-1])) - c.s[-1]) / c.v[-1]
                T_req = self._follow_T(o, prof)
                if hw < T_req:
                    sc -= 0.8 * (T_req - hw)
            if o.lat == "abort":
                sc -= 1.5  # finishing what we started is preferred unless it's getting dangerous
            elif o.lat != "keep":
                sc += prof["lc_bias"] if o.lat != wanted else -0.5
                if o.lat == wanted:
                    if forced:
                        urg = max(lane_urg, float(np.clip(1.0 - (ego.lane.lc_ok_until - ego.s) / 150.0, 0.0, 1.0)))
                        sc += 1.5 + 3.0 * urg
                    else:
                        # not needed yet, but it will be: a slight pull while it is far off (take an
                        # easy gap if one is there), a strong one as the time to find one runs out
                        sc += 0.6 + 3.9 * lane_urg
                elif route is not None:
                    sc -= max(0.0, (o.route_cost - best_cost)) / 40.0
                    # even to get round a slow car: not away from the side a turn or exit is coming
                    # up on, when there would be little time to get back
                    sc -= 4.0 * back_urg.get(o.lat, 0.0)
                if req == o.lat:
                    sc += 4.0
                if self.keep_right and is_hw(w.ego.lane) and o.lat == "right" and wanted is None:
                    sc += 0.35  # keep right except to pass
                if blocker is not None:
                    # our lane is blocked by a stopped vehicle that is not just queueing: go around it
                    # (after checking mirrors — the gap check above still has to pass)
                    sc += 2.0 + min(0.5 * self.blocked_wait, 8.0)
                pb = self._problem
                pb_lane = getattr(pb[0], "lane", None) if pb is not None else None
                if pb is not None and o.lane.id != (pb_lane.id if pb_lane is not None else ego.lane.id):
                    # the car ahead keeps brake-checking / dawdling: don't sit behind it waiting for
                    # the next one — overtake (mirror + gap checks above still have to pass)
                    sc += 1.0 + 1.0 * min(pb[2], 3.0)
            else:
                if wanted and route is not None:
                    urg = lane_urg
                    if forced:
                        urg = max(urg, float(np.clip(1.0 - (ego.lane.lc_ok_until - ego.s) / 150.0, 0.0, 1.0)))
                    sc -= 0.5 * urg
            c.score = round(sc, 3)

        # the route's lane change has no gap to go into: make one (signal is set below; here, speed)
        self._gap_seek = None
        if (wanted and lane_urg > 0.3 and manual_throttle is None and not ego.in_lane_change
                and ego.lane.kind == "drive" and not any(c.ok and c.opt.lat == wanted for c in cands)):
            self._gap_seek = self._seek_gap(cands, wanted, lane_urg, lane_need, ego)

        # progress urge: stopped in a live lane with no hard reason to be (every option that moves has
        # passed the hard safety checks) — the longer we sit there, the more a gentle move-off wins
        # over the soft 'it's a bit close' costs. Sitting still is not automatically safe: traffic
        # behind us doesn't expect a car stopped for nothing.
        stall_s = (t - self._stall_since) if self._stall_since is not None else 0.0
        urge = min(0.6 * max(stall_s - 2.0, 0.0), 4.0)
        for c in cands:
            if c.ok and c.score is not None:
                c.score = round(c.score - buf_pen[id(c)], 3)
                if urge > 0 and c.opt.lat == "keep" and float(c.v[min(10, K - 1)]) > 0.5:
                    c.score = round(c.score + urge, 3)
        p.req, p.ww, p.ww_lanes = req, ww, ww_lanes

    def _lane_end_text(self, ego):
        """Is there a lane beside this one to merge into, or is this simply where the road stops?"""
        lanes = self.world.map.lanes
        for side in ("left", "right"):
            q = getattr(ego.lane, side)
            while q is not None:
                if lanes[q].successors:
                    return "Lane ends — waiting for a gap to merge"
                q = getattr(lanes[q], side)
        return "The road ends here — stopping"

    def _explain(self, chosen: Cand, cands, emergency, v_limit, route, wanted, req):
        ego = self.world.ego
        focus = list(chosen.focus)
        sb = getattr(self, "_standing_by", None)
        if sb is not None and not emergency:
            o = chosen.opt
            if o.stop_s is not None and o.stop_s < 3.0 and o.stop_why:
                return f"Stopped at {o.stop_why}", focus + [sb.id]
            return f"Holding still — {fmt_kind(sb)} #{sb.id} passing close by", focus + [sb.id]
        if emergency:
            worst = next((c for c in cands if not c.ok and c.focus), None)
            why = worst.why if worst else "no safe trajectory"
            if worst:
                focus += worst.focus
            if chosen.name.startswith("EVASIVE nudge"):
                side = "RIGHT" if (chosen.nudge or 0) > 0 else "LEFT"
                return f"EMERGENCY — edging {side} in lane, away from it — {why}", focus
            if chosen.name.startswith("EVASIVE round it"):
                side = "RIGHT" if chosen.nudge > ego.d else "LEFT"
                return f"EMERGENCY — steering {side} round it, braking alone won't do — {why}", focus
            if chosen.name.startswith("EVASIVE finish"):
                return f"EMERGENCY — completing lane change fast — {why}", focus
            if chosen.name.startswith("EVASIVE"):
                return f"EMERGENCY SWERVE {chosen.opt.lat.upper()} — {why}", focus
            a0 = chosen.a_target if chosen.kind == "const" else float(chosen.a[0])
            if a0 > 0.2:
                # the threat is behind / closing on us: braking would make it worse, so get away
                return f"EMERGENCY — accelerating away — {why}", focus
            if a0 > -0.5:
                return f"EMERGENCY — holding speed — {why}", focus
            return f"EMERGENCY BRAKING — {why}", focus
        o = chosen.opt
        if o.lat == "abort":
            bad = [c for c in cands if c.opt.lat == "keep" and not c.ok]
            why = bad[0].why if bad else "the lane is no longer clear"
            focus += bad[0].focus if bad else []
            return f"Aborting lane change — {why}", focus
        if o.lat != "keep":
            if req == o.lat:
                cause = "you asked for it"
            elif o.lat == wanted:
                nxt = route.summary(ego.lane.id, ego.s)[0] if route else None
                cause = f"preparing to {nxt['text'].lower()}" if nxt else "following route"
            elif getattr(self, "_rear_threat", None) is not None:
                rt = self._rear_threat
                cause = f"getting out of the way of {fmt_kind(rt)} #{rt.id} — closing fast from behind, not slowing"
            elif self._problem is not None:
                pb = self._problem[0]
                n = len([x for x in self.lead_brakes.get(pb.id, []) if self.world.t - x < 60.0])
                tr = self.agents.get(pb.id)
                if n:
                    why = f"it braked hard for no reason {n}×"
                elif tr is not None and tr.excursions >= 0.5:
                    why = "it keeps drifting out of its lane"
                elif tr is not None and tr.weave > 0.4:
                    why = "it is weaving"
                else:
                    why = "it is driving well below the flow"
                cause = f"overtaking {fmt_kind(pb)} #{pb.id} — {why}"
            elif o.lead_obj is not None or chosen.opt.lead_gap is None:
                lead = self.world.lane_leader(ego.lane.id, ego.s, ego)
                cause = f"passing slower {fmt_kind(lead[1])} #{lead[1].id}" if lead else "faster lane"
                if is_hw(self.world.ego.lane) and o.lat == "right":
                    cause = "keep right except to pass"
            else:
                cause = "faster lane"
            return f"Changing lanes {o.lat}: {cause}", focus
        a0 = chosen.a[0] if chosen.kind == "follow" else chosen.a_target
        better = [c for c in cands if c.opt.lat == "keep" and c.kind == "const" and c.a_target > a0 + 1e-6 and not c.ok]
        if a0 < -0.3 or (ego.v < 0.5 and a0 <= 0.05):
            if o.stop_s is not None and o.stop_s < 60:
                if o.stop_why == "red light":
                    if ego.v < 0.3 and o.stop_s < 1.5:
                        return "Stopped at red light", focus
                    return f"Stopping for red light ({o.stop_s:.0f} m)", focus
                if o.stop_why == "yellow light":
                    return f"Yellow light — stopping ({o.stop_s:.0f} m)", focus
                if o.stop_why == "intersection exit blocked":
                    return "Waiting: intersection exit is blocked (don't block the box)", focus
                if o.stop_why == "lane ends":
                    return self._lane_end_text(ego), focus
                if o.stop_obj is not None:
                    focus.append(o.stop_obj.id)
                    return f"Yielding to {o.stop_why}", focus
            if (ego.v < 0.5 and o.lead_obj is not None and o.lead_gap is not None and o.lead_gap < 12.0
                    and not isinstance(o.lead_obj, Ped)):
                focus.append(o.lead_obj.id)
                return f"Stopped behind {fmt_kind(o.lead_obj)} #{o.lead_obj.id} ({o.lead_gap:.0f} m)", focus
            if better:
                b = min(better, key=lambda c: c.a_target)
                focus += b.focus
                return f"Slowing: {b.why}", focus
            if o.lead_obj is not None and o.lead_gap is not None and o.lead_gap < 50:
                focus.append(o.lead_obj.id)
                return f"Following {fmt_kind(o.lead_obj)} #{o.lead_obj.id} ({o.lead_gap:.0f} m)", focus
            if ego.v < 0.5:
                return "Stopped — waiting for a clear, safe path", focus
            for lon0, cap, lon1, nid in getattr(self, "_nosing", ()):
                if lon0 < 40 and ego.v > cap - 0.5:
                    focus.append(nid)
                    if nid in getattr(self, "_gap_expired", ()):
                        return f"Creeping past #{nid} — it isn't taking the gap I left", focus
                    return f"Slowing: car #{nid} is nosing into our lane", focus
            for lon0, cap, lon1 in getattr(self, "_static_side", ()):
                if lon0 < 40 and ego.v > cap - 0.5:
                    return "Passing a stopped vehicle slowly — someone could step out in front", focus
            return "Slowing for road geometry", focus
        if o.lead_obj is not None and o.lead_gap is not None and o.lead_gap < max(30.0, ego.v * 3):
            focus.append(o.lead_obj.id)
            hw = o.lead_gap / max(ego.v, 0.5)
            return f"Following {fmt_kind(o.lead_obj)} #{o.lead_obj.id} ({o.lead_gap:.0f} m, {hw:.1f} s)", focus
        if wanted:
            return f"Waiting for a gap to move {wanted}", focus
        if req:
            return f"Lane change {req} requested — waiting for a safe gap", focus
        if ego.v < 1.0:
            if o.stop_s is not None and o.stop_s < 3.0 and o.stop_why in ("red light", "yellow light"):
                return f"Stopped at {o.stop_why}", focus
            if getattr(chosen, "target0", 1.0) < 0.25:  # standstill brake hold: we're not actually moving off
                if o.stop_why == "lane ends":
                    return self._lane_end_text(ego), focus
                return "Stopped — waiting for a clear, safe path", focus
            if o.stop_s is not None and o.stop_s < 3.0 and o.stop_why:
                # (only edging up to the point where we wait — a stop sign, a gap in oncoming traffic — and holding;
                # the words change, not how long we have been standing there: the stall clock keeps running)
                self._edge_hold_t = self.world.t
                if o.stop_obj is not None:
                    focus.append(o.stop_obj.id)
                return f"Waiting: {o.stop_why}", focus
            return "Pulling away", focus
        if self._closer is not None and a0 > -0.3 and ego.v < self._closer[1] + 0.5:
            f_ = self._closer[0]
            return f"Keeping ahead of {fmt_kind(f_)} #{f_.id} — closing from behind, not slowing", focus + [f_.id]
        cs = self.cond.summary()
        why = []
        if getattr(self, "_v_vis", 99.0) < v_limit - 0.5:
            why.append(f"can see ~{cs['vis']:.0f} m")
        if cs["mu_safe"] < 0.8:
            why.append(f"grip ≈ {cs['mu_safe']:.2f}")
        if why:
            return f"Cruising at {ego.v / MPH:.0f} mph (limit {v_limit / MPH:.0f}) — {', '.join(why)}", focus
        return f"Cruising at {ego.v / MPH:.0f} mph (limit {v_limit / MPH:.0f})", focus
