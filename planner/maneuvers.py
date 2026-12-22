"""What is more than picking a speed and a lane: getting out of trouble, edging aside, squeezing past, dealing with people
who come at us from ahead or behind."""
from __future__ import annotations

import math

import numpy as np

from brain.geometry import smoothstep5
from brain.hdmap import is_hw
from brain.tracks import Ped, Vehicle
from planner import options
from planner.around import roll_d
from planner.dodge import Dodge
from planner.options import Cand, Option, fmt_kind
from planner.predict import DT, TIMES, K, rear_threat
from safety.checks import collision_check_oriented, ego_circles


def _clearance(c, ego, packed, kmax):
    """Worst signed circle clearance (m, <0 = overlap depth) of a candidate over its first kmax steps."""
    HX, HY, M, R, m0, m1, _ = packed
    if HX.shape[0] == 0:
        return 9.0
    ecx, ecy, er = ego_circles(c.x[None, :kmax], c.y[None, :kmax], c.h[None, :kmax], ego.length, ego.width)
    dx = ecx[0, None, :, :, None] - HX[:, :kmax, None, :]  # (H, k, 4, NC)
    dy = ecy[0, None, :, :, None] - HY[:, :kmax, None, :]
    gap = np.sqrt(dx * dx + dy * dy) - (er + R[:, None, None, None])
    gap = np.where(M[:, :kmax, None, :], gap, 9.0)
    return float(min(gap.min(), 9.0))


class Maneuvers:
    """Part of EgoPlanner (planner/ego.py)."""

    _keep_gap = None
    _emerg_commit = -1.0
    _clear_commit = -1.0  # until when we stay with 'drive out of its way' (see the emergency choice)
    GAP_OFFER_S = 4.0  # s we stay stopped for someone who might move before we go anyway (slowly)
    NUDGE_D = 0.8   # m off the lane centre (car stays inside a 3.5 m lane)
    NUDGE_T = 0.6   # s to get there
    ROOM_SIDE = 1.2   # m we like to leave between us and someone on foot or on a bike we go by
    WARY = 2.2        # ... and a car going the wrong way beside us: it may yet swing over

    def _least_bad(self, p):
        """Nothing passed: the way out that hurts least — brake, hold, get away from behind, or swerve."""
        EH, EX, EY, cands, ego, first_k, horizon_len = p.EH, p.EX, p.EY, p.cands, p.ego, p.first_k, p.horizon_len
        hyp_idx, hyps, keep_mask, m0_base, manual_throttle = p.hyp_idx, p.hyps, p.keep_mask, p.m0_base, p.manual_throttle
        packed, packed_lc, prof, route, t, v_des, w = p.packed, p.packed_lc, p.prof, p.route, p.t, p.v_des, p.w
        evasive_T = None
        keep = [c for c in cands if c.opt.lat == "keep" and c.kind == "const"] or cands
        # a candidate rejected only because it is physically impossible (curve grip) is no escape
        keep = [c for c in keep if not (c.why or "").startswith("too fast for curve")] or keep
        ki = {id(c): first_k[i] for i, c in enumerate(cands)}
        hi = {id(c): hyp_idx[i] for i, c in enumerate(cands)}

        def from_behind(o, lim):
            # a *following* threat: behind us and travelling our way. Cross traffic coming from a
            # rear quarter (side street, merge) is not — its path crosses ahead, so stay put.
            if (o.x - ego.x) * math.cos(ego.h) + (o.y - ego.y) * math.sin(ego.h) >= lim:
                return False
            vx, vy = getattr(o, "vx", 0.0), getattr(o, "vy", 0.0)
            oh = math.atan2(vy, vx) if vx * vx + vy * vy > 1.0 else o.h
            return abs((oh - ego.h + math.pi) % (2 * math.pi) - math.pi) < 0.5

        def threat_behind(c):
            j = hi[id(c)]
            if j < 0 or ki[id(c)] * DT > 2.0:
                return False
            o = hyps[j].obj
            if isinstance(o, Ped) or getattr(o, "kind", "") in ("ped", "child") or (
                    getattr(o, "kind", "") == "bike" and not from_behind(o, -ego.length / 2)):
                return False   # (a bike coming up behind us is one all the same: never brake in front of it)
            lat_o = -(o.x - ego.x) * math.sin(ego.h) + (o.y - ego.y) * math.cos(ego.h)
            if abs(lat_o) > 1.6 and o.v > ego.v + 1.0:
                # a faster car merging in from a rear quarter. If it will be level with us or past
                # us by the time the paths meet, easing off lets it in *ahead* of us — better than
                # racing it (and whatever is ahead) for the gap. If it will still be behind us by
                # then, it is coming into our lane behind us too fast: braking only takes away the
                # room it needs to slow down (held-out turn-prep #7: stopped dead in front of a car
                # pulling in 25 m back at 16 m/s, and was bumped) — that is a threat from behind.
                lon_o = (o.x - ego.x) * math.cos(ego.h) + (o.y - ego.y) * math.sin(ego.h)
                if lon_o + (o.v - ego.v) * ki[id(c)] * DT > 0.0:
                    return False
            return from_behind(o, -0.5)

        # hard rules still apply in an emergency: never pick a candidate that runs a red light /
        # crosswalk / stop line if one that respects it exists
        def respects_stop(c):
            o = c.opt
            return o.stop_s is None or c.s.max() <= o.stop_s + 0.3
        legal = [c for c in keep if respects_stop(c)]
        keep = legal or keep
        # threat ahead → brake hardest among equally-late collisions; threat from behind/side-rear
        # → braking makes it worse, prefer holding/adding speed
        def eff_k(c):
            # a hit from *behind* is the follower's to avoid (they may still brake); never trade
            # it for driving into something ahead — count rear hits as ~1 s later than they are
            j = hi[id(c)]
            k = ki[id(c)]
            if j >= 0 and k < K:
                o = hyps[j].obj
                if from_behind(o, -ego.length / 2):
                    k += 5
            return k
        # separately: when would each candidate hit something *ahead* of us?
        HX_, HY_, M_, R_, m0f, m1f, exf = packed
        behind_rows = np.array([from_behind(h.obj, -ego.length / 2) for h in hyps], bool)
        Mf = M_.copy()
        Mf[behind_rows] = False
        kidx = [i for i, c in enumerate(cands) if any(c is k for k in keep)]
        fk_front, _ = collision_check_oriented(EX[kidx], EY[kidx], EH[kidx], ego.length, ego.width,
                                               (HX_, HY_, Mf, R_, m0f, m1f, exf), keep_mask[kidx])
        front_k = {}
        for n, i in enumerate(kidx):
            kf = int(fk_front[n])
            # already stopped when the (worst-case) path of the other reaches us: lowest energy,
            # and a stopped car can't drive into anyone — beats running ahead into its lane-path
            if kf < K and float(cands[i].v[kf]) < 0.5:
                kf += 5
            front_k[id(cands[i])] = kf
        chosen = max(keep, key=lambda c: (front_k.get(id(c), K), eff_k(c),
                                          c.a_target if threat_behind(c) else -c.a_target))
        # commitment: once we are emergency-braking for something ahead/beside, don't flip to
        # "accelerate through" on the next plan because the stop now looks a little late —
        # flip-flopping lands us stopped *in* the conflict zone. (Rear threats may still escape.)
        brakers = [c for c in keep if c.a_target <= -3.0]
        if (t < self._emerg_commit and chosen.a_target > 0 and brakers
                and not any(threat_behind(c) for c in keep)):
            chosen = min(brakers, key=lambda c: c.a_target)
        # A stop that still ends in contact is no refuge. Every option was turned down on the safety
        # layer's padded bodies; on the bodies themselves, as predicted, the one we are about to take
        # is still hit (stopping where something is coming at us) — while another way of staying in
        # our lane touches nothing at all. Take the one that leaves the most room, and stay with it:
        # changing our mind half-way is what leaves us standing in the other's path.
        if manual_throttle is None and len(hyps) and (t < self._clear_commit or t >= self._emerg_commit):
            room = self._real_room(keep, hyps, packed, ego)
            if t < self._clear_commit:
                best_ = max(keep, key=lambda c: room[id(c)])
                if room[id(best_)] >= 0.0 or not threat_behind(best_):
                    chosen = best_
                    self._clear_commit = t + 0.5 if room[id(chosen)] < 2.0 else -1.0
                # (none of them is clear any more of someone running into us from behind: then not the one
                # that is hit a hair less deep by braking in front of them — the choice above stands)
            elif room[id(chosen)] < 0.0:
                free = [c for c in keep if room[id(c)] >= 0.0]
                if free:
                    chosen = max(free, key=lambda c: (round(min(room[id(c)], 2.0), 1), front_k.get(id(c), K),
                                                      eff_k(c), -abs(c.a_target)))
                    self._clear_commit = t + 1.0
        # someone on foot, on a bike, or an animal in front of us: braking takes energy out of every way
        # they might go; holding or adding speed only pays if we guessed their next step right — and
        # an erratic one's next step changes with every look. A real deer on the interstate (CISS
        # 28260, 28 m/s, 53 m): flipping between 'brake', 'hold', 'accelerate past' tick by tick, we
        # hit it at 10 m/s; braking flat out from the first sight stops short.
        jv = hi[id(chosen)]
        if jv >= 0 and chosen.a_target > -3.0 and not threat_behind(chosen):
            ov = hyps[jv].obj
            ahead = (ov.x - ego.x) * math.cos(ego.h) + (ov.y - ego.y) * math.sin(ego.h) > ego.length / 2
            vru = isinstance(ov, Ped) or getattr(ov, "kind", "") in ("ped", "child", "bike", "animal") \
                or "animal" in getattr(ov, "flags", ())
            if ahead and vru and brakers:
                chosen = min(brakers, key=lambda c: c.a_target)
        if chosen.a_target <= -3.0 and not threat_behind(chosen) and t >= self._clear_commit:
            self._emerg_commit = t + 1.0
        if options.DEBUG_SCORES is not None:
            options.DEBUG_SCORES.append(("EMERG", [(c.name, front_k.get(id(c), K), eff_k(c), threat_behind(c))
                                           for c in keep]))
        emergency = True
        jj0 = hi[id(chosen)]
        if ego.v < 0.3 and manual_throttle is None and jj0 >= 0 and float(chosen.v.max()) < 0.3:
            # Standing still, and what every option "hits" — staying put included — is somebody on
            # foot or on a bike whose predicted path brushes our stationary body (walking round the
            # bonnet, cutting the corner past our door). There is nothing to brake and nothing to
            # flee: a standing car cannot stop any harder. Not an emergency — hold still until they
            # are past, exactly as for anyone else we wait for.
            ob0 = hyps[jj0].obj
            if isinstance(ob0, Ped) or getattr(ob0, "kind", "") in ("ped", "child", "bike"):
                emergency = False
                self._standing_by = ob0
        if emergency and manual_throttle is None:
            jj = hi[id(chosen)]
            kf = True
            if jj >= 0:
                ob = hyps[jj].obj
                kf = (ob.x - ego.x) * math.cos(ego.h) + (ob.y - ego.y) * math.sin(ego.h) > ego.length / 2
            # rank escapes with the real body sizes (the adaptive comfort padding can make every
            # option look like a hit at 0.2 s, which hides the one that actually gets away)
            pk_ev = (packed_lc[0], packed_lc[1], packed_lc[2], packed_lc[3], m0_base, packed_lc[5], packed_lc[6])
            ci = next(i for i, c in enumerate(cands) if c is chosen) if any(c is chosen for c in cands) else None
            keep_k_raw = ki[id(chosen)]
            if ci is not None:
                kr, _ = collision_check_oriented(EX[ci:ci + 1], EY[ci:ci + 1], EH[ci:ci + 1], ego.length,
                                                 ego.width, pk_ev, keep_mask[ci:ci + 1])
                keep_k_raw = int(kr[0])
            # an animal in front of us: brake straight unless a way out misses everything — its next
            # jump is anyone's guess, and a swerve that only buys time is what puts a car into the
            # deer's path (CISS 28260: we swerved left as the deer went left, and lost the room to
            # stop). A clear one still counts: a herd coming from one side (deer_group 104).
            beast = jj >= 0 and kf and "animal" in getattr(hyps[jj].obj, "flags", ())
            ev = self._evasive(ego, route, prof, v_des, horizon_len, pk_ev, keep_k_raw, kf, hyps,
                               hyps[jj].obj.id if jj >= 0 else None, clear_only=beast)
            if ev is not None:
                chosen, evasive_T = ev
                if getattr(chosen, "nudge", None) is not None:
                    self._nudge = (chosen.nudge, w.t + 1.5)
        for i, c in enumerate(cands):
            if (emergency and first_k[i] < K and hyp_idx[i] >= 0 and c.opt.lat == "keep"
                    and c.kind == "const"):
                hp = hyps[hyp_idx[i]]
                # flag what an agent *did* (it is in our lane / path right now), not what our own
                # safety margins predict it might do — that would feed back into ever-wider margins
                lat_now = (-(hp.obj.x - ego.x) * math.sin(ego.h) + (hp.obj.y - ego.y) * math.cos(ego.h))
                if hp.obj.v > 1.0 and abs(lat_now) < 1.4:
                    self.erratic[hp.obj.id] = t + 20.0
        p.chosen, p.emergency, p.evasive_T = chosen, emergency, evasive_T

    def _manoeuvre(self, p):
        """What takes more than one plan: squeezing past, going round something, making room for somebody coming at us. Then the words for it."""
        cands, chosen, ego, emergency, evasive_T = p.cands, p.chosen, p.ego, p.emergency, p.evasive_T
        horizon_len, hyp_idx, hyps, manual_throttle, opts = p.horizon_len, p.hyp_idx, p.hyps, p.manual_throttle, p.opts
        packed, prof, req, route, t, v_limit, w = p.packed, p.prof, p.req, p.route, p.t, p.v_limit, p.w
        wanted, ww, ww_lanes = p.wanted, p.ww, p.ww_lanes

        # standoff: we already gave a stopped car / person the gap and they still haven't moved, and
        # holding our line can't get past them. Squeeze by at walking pace, edged inside our own lane —
        # only if that creep is clear of every prediction (so gridlock in the box resolves like people do)
        squeezing = getattr(self, "_squeeze_until", -1.0) > t  # committed: don't stop-start through it
        # (standing right beside it, the padded bodies already touch: an "emergency" that braking has long
        # settled, and no reason to stay there for ever)
        parked = False
        if emergency and evasive_T is None and ego.v < 0.3 and self._gap_expired and manual_throttle is None:
            i_ = next((i for i, c in enumerate(cands) if c is chosen), None)
            parked = i_ is not None and hyp_idx[i_] >= 0 and hyps[hyp_idx[i_]].obj.id in self._gap_expired
        if ((not emergency or parked) and manual_throttle is None and evasive_T is None and self._gap_expired
                and chosen.opt.lat == "keep"
                and getattr(opts[0].lead_obj, "kind", "") != "debris"  # (not up to a thing on the road: planner/around.py)
                and (squeezing or (self._stall_since is not None and t - self._stall_since > self.GAP_OFFER_S + 1.0
                                   and chosen.target0 < 0.25))):
            sq = self._squeeze(ego, route, prof, horizon_len, packed, hyps)
            if sq is not None:
                chosen = sq
                emergency = False
                self._nudge = (sq.nudge, t + 2.0)
                self._squeeze_until = t + 1.0
                cands.append(sq)
        # something stands in our lane and the only way past is over the other side of the road
        around = None
        if manual_throttle is None:
            around = self.around.step(self, opts[0], ego, prof, hyps, packed, not emergency and evasive_T is None)
        if manual_throttle is None and around is None:
            coming = None
            if ww is not None and ww_lanes and chosen.opt.lat == "keep":
                coming = ww[0]  # (a lane change out of its way, when one is possible, was chosen above)
            elif self._closer is not None and chosen.opt.lat == "keep" and float(chosen.v[-1]) < self._closer[1] - 2.0:
                # behind us, will not stop in time as things look, and we cannot simply drive on ahead of it
                f_ = self._closer[0]
                lon_ = (f_.x - ego.x) * math.cos(ego.h) + (f_.y - ego.y) * math.sin(ego.h)
                left_ = (-lon_ - (f_.length + ego.length) / 2) / max(f_.v - ego.v, 0.1)  # s until it is here
                # (coming up fast on a car that is braking is what everybody behind us does at every red light:
                # what counts is whether it could still stop without a real effort, having done nothing yet)
                room_ = -lon_ - (f_.length + ego.length) / 2 - 0.5 * (f_.v - ego.v)
                hard_ = (f_.v - ego.v) ** 2 / (2.0 * max(room_, 0.5)) > 2.5 and getattr(f_, "a", 0.0) > -0.3
                if rear_threat(f_, ego, lon_) or (left_ < 3.3 and hard_ and t - self._closing_since.get(f_.id, t) > 1.5):
                    coming = f_
            dodge = self.dodge.step(self, opts[0], ego, prof, hyps, packed, coming)
            if dodge is not None:
                around = (*dodge, None)
        if around is not None:
            chosen = around[0]
            cands.append(chosen)
            emergency, evasive_T, self._standing_by = False, None, None
            self._nudge = (chosen.nudge, t + 0.5)
        reason, focus = self._explain(chosen, cands, emergency, v_limit, route, wanted, req)
        if around is not None:
            reason, focus = around[1], list(around[2])
        if chosen.name.startswith("Squeeze past"):
            ids = sorted(self._gap_expired)
            reason = f"Squeezing past {'#' + str(ids[0]) if ids else 'it'} slowly — it isn't moving"
        # track who we're stopped for (only reasons that are about what someone *might* do)
        # (holding still for a body that every option 'hits' is one of them when that body is itself standing
        # still: the offer runs out for it as for anyone else, or two parties stand there waiting on each other)
        waiting = ego.v < 0.5 and reason.startswith(("Slowing: collision risk", "EMERGENCY BRAKING",
                                                      "Stopped — waiting", "Slowing: could not stop",
                                                      "Stopped behind", "Holding still"))
        # (and standing with nothing to wait at and nobody ahead is a stall whatever words came out for it:
        # the reason shown is only why the *faster* options were turned down)
        open_road = chosen.opt.stop_s is None and (chosen.opt.lead_gap is None or chosen.opt.lead_gap > 15.0)
        stalled = ego.v < 0.5 and (waiting or open_road
                                   or reason.startswith(("Pulling away", "Slowing for road", "Cruising"))
                                   or getattr(self, "_edge_hold_t", None) == t)
        if stalled and self._stall_since is None:
            self._stall_since = t
        elif not stalled and ego.v > 1.5:
            self._stall_since = None
        objs = {o.id: o for o in list(w.vehicles.values()) + list(w.peds.values()) + list(w.actors.values())}
        for fid in (focus if waiting else []):
            o = objs.get(fid)
            if o is not None and getattr(o, "v", 0.0) < 0.3:
                self._waiting_on.setdefault(fid, t)
        for oid in list(self._waiting_on):
            o = objs.get(oid)
            if o is None or getattr(o, "v", 0.0) > 0.5 or (not waiting and ego.v > 3.0):
                del self._waiting_on[oid]
        if evasive_T is not None:
            cands.append(chosen)
        rv = self._ready
        if rv is not None and not emergency and reason.startswith(("Cruising", "Following", "Slowing for road")):
            reason = f"Easing off — {fmt_kind(rv)} #{rv.id} coming the other way has been wandering; ready if it comes across"
            focus = [*focus, rv.id]
        p.around, p.chosen, p.emergency, p.evasive_T, p.focus, p.reason = around, chosen, emergency, evasive_T, focus, reason

    def _wrong_way_in_path(self, keep: "Option", ego: Vehicle):
        """Nearest observed agent driving *against* our path within 250 m and closing on us. Uses only
        observed motion (no scenario flags): it must be near our path and heading opposite to it."""
        w = self.world
        cands = []
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        for o in list(w.vehicles.values()) + list(w.actors.values()):
            if o is ego or o.v < 0.3 or getattr(o, "kind", "") in ("ped", "child", "debris", "animal", "bike"):
                continue
            dx, dy = o.x - ego.x, o.y - ego.y
            d2 = dx * dx + dy * dy
            if o.v < 2.0 and d2 > 40.0 ** 2:
                continue  # slow movers toward us (a car backing up) only matter up close
            if d2 > 250.0 ** 2 or dx * ch + dy * sh < 0:
                continue
            vx, vy = getattr(o, "vx", 0.0), getattr(o, "vy", 0.0)
            vh = math.atan2(vy, vx) if (vx or vy) else o.h
            if math.cos(vh - ego.h) > 0.3:
                continue
            cands.append((o, vh, math.sqrt(d2)))
        if not cands:
            return None
        px, py, ph, _ = w.path_ahead(ego, 260.0, step=2.0)
        if len(px) < 2:
            return None
        best = None
        for o, vh, d in cands:
            dd = (px - o.x) ** 2 + (py - o.y) ** 2
            j = int(np.argmin(dd))
            if dd[j] > 5.5 ** 2 or math.cos(vh - ph[j]) > -0.6:
                continue
            if best is None or d < best[1]:
                best = (o, d)
        if best is not None:
            ln, _ = w.map.nearest_lane(best[0].x, best[0].y)
            best = (best[0], best[1], ln.id if ln is not None else None)
        return best

    def _closing_follower(self, ego: Vehicle):
        """Someone behind us in our lane who keeps closing and is not slowing down for us: (vehicle, its
        speed, how pressing 0..1), or None. Drivers normally lift off well before they are close; one who
        has not by now may not have seen us. Judged only from the gap, the speeds and what it has (not)
        done about it so far — early, while a little more speed on a free road still settles it."""
        t = self.world.t
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        best = None
        seen = set()
        for o in list(self.world.vehicles.values()) + list(self.world.actors.values()):
            if o is ego or getattr(o, "kind", "") not in ("car", "truck", "bus", "moto"):
                continue
            dx, dy = o.x - ego.x, o.y - ego.y
            lon = dx * ch + dy * sh
            if not -70.0 < lon < 0.0 or math.cos(o.h - ego.h) < 0.9:
                continue
            if abs(-dx * sh + dy * ch) > 1.6 + 0.02 * -lon:
                continue
            dv = o.v - ego.v
            if dv < (0.2 if o.id in self._closing_since else 0.8) or getattr(o, "a", 0.0) < -0.5:
                continue  # not closing, or doing something about it
            seen.add(o.id)
            since = self._closing_since.setdefault(o.id, t)
            gap = max(-lon - (o.length + ego.length) / 2, 0.3)
            need = dv * dv / (2.0 * max(gap - 2.0, 0.5))  # braking it will take to stay off us
            press = max(float(np.clip((6.0 - gap / dv) / 3.0, 0.0, 1.0)), float(np.clip((need - 0.8) / 1.2, 0.0, 1.0)))
            if t - since < 0.6 or press <= 0.0:
                continue
            if best is None or press > best[2]:
                best = (o, o.v, press)
        for k in [k for k in self._closing_since if k not in seen]:
            del self._closing_since[k]
        return best

    def _tailgater(self, ego: Vehicle):
        """A vehicle right behind us in our lane (body gap < 3 m) that is not dropping back."""
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        for o in list(self.world.vehicles.values()) + list(self.world.actors.values()):
            if o is ego or getattr(o, "kind", "") not in ("car", "truck", "bus", "moto"):
                continue
            dx, dy = o.x - ego.x, o.y - ego.y
            lon = dx * ch + dy * sh
            if lon > 0 or abs(-dx * sh + dy * ch) > 1.2:
                continue
            gap = -lon - (o.length + ego.length) / 2
            if gap < 3.0 and o.v * math.cos(o.h - ego.h) > ego.v - 0.2 and ego.v > 3.0:
                return o
        return None

    def _evasive(self, ego, route, prof, v_des, horizon_len, packed, keep_k, keep_front=True, hyps=None,
                 threat_id=None, clear_only=False):
        """Emergency swerve into an adjacent lane (may cross a solid line) when braking alone fails."""
        w = self.world
        lanes = w.map.lanes
        if ego.in_lane_change:
            # finish the lane change we're in much faster (swerve the rest of the way)
            Tf = max(0.8, min(1.4, abs(ego.d) / 3.6 * 1.6))
            # (a move already this quick is kept as it is: timing it afresh every plan starts the S-curve
            # over from standing sideways each time, and the car never gets across — CISS 30581)
            keep_on = ego.lc_T - ego.lc_t <= Tf + 0.2 and ego.lc_T > 0.0
            if keep_on:
                d_t = ego.lc_d0 * (1.0 - smoothstep5(self._lc_tau(ego.lc_d0, ego.lc_T, ego.v, ego.lc_t / ego.lc_T)))
            else:
                d_t = ego.d * (1.0 - smoothstep5(self._lc_tau(ego.d, Tf, ego.v)))
            o = self._make_option("keep", ego.lane, ego.s, d_t, route, prof, horizon_len)
            o.lat_spec = (ego.lc_d0, ego.lc_t, ego.lc_T) if keep_on else (ego.d, 0.0, Tf)
            best = None
            fin = []
            for a in (1.5, 0.0, -2.5, -5.0, -8.0):
                c = Cand(f"EVASIVE finish lane change · {a:+.1f} m/s²", o, "const", a)
                fin.append(c)
                self._rollout(c, ego, prof, v_des)
                x = np.interp(c.s, o.ps, o.px)
                y = np.interp(c.s, o.ps, o.py)
                h = np.interp(c.s, o.ps, o.ph)
                dd = self._cand_d(c, ego)
                c.x, c.y, c.h = x + dd * np.sin(h), y - dd * np.cos(h), h - self._own_yaw(c, ego, dd)
                fk, _ = collision_check_oriented(c.x[None], c.y[None], c.h[None], ego.length, ego.width,
                                                 packed, np.array([False]))
                legal = o.stop_s is None or c.s.max() <= o.stop_s + 0.3
                fk0 = min(int(fk[0]), K)
                if a > 0.0 and fk0 < K:
                    continue  # speeding up only to hit later is worse: accelerate only if it fully clears
                # among equally safe options never run a red light, then shed the most speed: in an
                # emergency the prediction of the threat is the least reliable thing we have (a deer
                # turns back, a drifting car keeps coming) and less speed is less impact energy
                key = (fk0, legal, -a)
                if best is None or key > best[0]:
                    best = (key, c)
            if best:
                best = (best[0][0], best[1])
            if best and (best[0] >= K or (best[0] > keep_k + 2 and not clear_only)):
                c = best[1]
                c.ok, c.why = True, "evasive manoeuvre"
                if not keep_on:
                    ego.retime_lane_change(ego.d, 0.0, Tf)
                return c, Tf
            if hyps and not clear_only:
                # On the padded bodies every way of finishing it is a hit — and so is stopping. On the
                # bodies themselves: stopping here leaves us standing across the line in the path of
                # what is coming at us, while rolling on to finish the move touches nothing. Then roll
                # on (the least speed that keeps real room). Braking only stalls a swerve: sideways
                # speed needs forward speed (CISS 30581: braked flat out half-way across, stood on the
                # line, hit head-on by the car drifting over it; holding speed passes it 1.2 m clear).
                room = self._real_room(fin, hyps, packed, ego)
                stop_r = room[id(fin[-1])]
                if stop_r < 0.0:
                    # (and when even rolling on is not clear of every way the other might still drift,
                    # the move that overlaps least by a clear margin beats standing on the line: the
                    # prediction of a car drifting over is its worst case, our own stall is certain)
                    legal = [c for c in fin if o.stop_s is None or c.s.max() <= o.stop_s + 0.3]
                    free = [c for c in legal if room[id(c)] >= 0.3 or room[id(c)] > stop_r + 0.5]
                    if free:
                        c = max(free, key=lambda c: (round(min(room[id(c)], 1.0) * 4.0) / 4.0, -c.a_target))
                        c.ok, c.why = True, "evasive manoeuvre (rolling on: stopping half-way is no refuge)"
                        if not keep_on:
                            ego.retime_lane_change(ego.d, 0.0, Tf)
                        return c, Tf
            return None
        if ego.lane.signal is not None or ego.lane.kind not in ("drive", "ramp"):
            return None
        if ego.v < 3.0:
            return None  # can't swerve without forward speed
        if ego.v < 5.5 and keep_front:
            # crawling and the danger is ahead / beside-ahead: stopping takes a car-length or less and
            # leaves everyone a predictable, stationary car — steering out (often toward faster traffic
            # in the next lane) is the riskier bet
            return None
        nudge = self._evasive_nudge(ego, route, prof, v_des, horizon_len, packed, hyps, threat_id,
                                    behind=not keep_front)
        if nudge is not None and nudge[0] >= K:
            return nudge[1], None  # edging away inside our own lane clears it: nobody else involved
        if clear_only:
            return self._nudge_fallback(nudge, keep_k)
        if keep_front and hyps:
            edge = self._evasive_edge(ego, route, prof, v_des, horizon_len, packed, hyps)
            if edge is not None:
                return edge, None
        T = 2.0 if is_hw(ego.lane) else 1.7
        best = None
        for d, nb in (("left", ego.lane.left), ("right", ego.lane.right)):
            if not nb:
                continue
            nbl = lanes[nb]
            s2 = ego.s * nbl.length / max(ego.lane.length, 1e-6)
            sep = (ego.lane.width + nbl.width) / 2
            d0 = ego.d + (sep if d == "left" else -sep)
            d_t = d0 * (1.0 - smoothstep5(self._lc_tau(d0, T, ego.v)))
            o = self._make_option(d, nbl, s2, d_t, route, prof, horizon_len)
            o.lat_spec = (d0, 0.0, T)
            for a in (-8.0, -5.0, -2.5, 0.0, 1.5, 2.5):
                c = Cand(f"EVASIVE swerve {d} · {a:+.1f} m/s²", o, "const", a)
                self._rollout(c, ego, prof, v_des)
                x = np.interp(c.s, o.ps, o.px)
                y = np.interp(c.s, o.ps, o.py)
                h = np.interp(c.s, o.ps, o.ph)
                dd = self._cand_d(c, ego)
                c.x, c.y, c.h = x + dd * np.sin(h), y - dd * np.cos(h), h - self._own_yaw(c, ego, dd)
                fk, hk = collision_check_oriented(c.x[None], c.y[None], c.h[None], ego.length, ego.width,
                                                  packed, np.array([False]))
                legal = o.stop_s is None or c.s.max() <= o.stop_s + 0.3
                # who would we still hit? cutting in front of someone coming up the lane we swerve
                # into is never acceptable (it is our fault, and usually at a large speed difference)
                cut_in = False
                if hyps is not None and int(fk[0]) < K and 0 <= int(hk[0]) < len(hyps):
                    ob = hyps[int(hk[0])].obj
                    cut_in = ((ob.x - ego.x) * math.cos(ego.h) + (ob.y - ego.y) * math.sin(ego.h)
                              < -ego.length / 2)
                same = False
                if hyps is not None and int(fk[0]) < K and 0 <= int(hk[0]) < len(hyps):
                    same = threat_id is not None and hyps[int(hk[0])].obj.id == threat_id
                key = (min(int(fk[0]), K), not cut_in, legal, -abs(a + 5.0))
                if best is None or key > best[0]:
                    best = (key, c, cut_in, same)
        if clear_only:
            return self._nudge_fallback(nudge, keep_k)
        if best is None:
            return self._nudge_fallback(nudge, keep_k)
        (fk, _, _, _), c, cut_in, same = best
        if fk < K and cut_in:
            return self._nudge_fallback(nudge, keep_k)
        if fk < K and nudge is not None:
            return self._nudge_fallback(nudge, keep_k)
        if fk < K and same and fk > keep_k + 3:
            # moving away from the very agent that is coming at us (e.g. a car drifting into our
            # lane): nobody new is involved and it buys clearly more time — what a human would do
            c.ok = True
            c.why = "evasive manoeuvre (away from it)"
            return c, T
        # only swerve if it is clearly better than braking in lane: into clear space, or — when the
        # danger comes at us from the front (head-on, something ahead we can't stop for) — at least
        # buying a lot of time. Never trade a *possible* hit from the side/rear for driving into
        # someone alongside.
        if fk >= K or (keep_front and fk > keep_k + 3):
            c.ok = True
            c.why = "evasive manoeuvre"
            return c, T
        return self._nudge_fallback(nudge, keep_k)

    def _evasive_nudge(self, ego, route, prof, v_des, horizon_len, packed, hyps, threat_id, behind=False):
        """Edge away inside our own lane (up to 0.8 m) — much quicker than a lane change and it can't
        cut anyone off. Returns (first_hit_k, cand, same_threat) for the best side, or None."""
        if ego.lane.kind not in ("drive", "ramp", "connector"):
            return None
        if behind and any(o.id == threat_id and getattr(o, "kind", "") in ("bike", "moto", "ped", "child")
                          for o in list(self.world.vehicles.values()) + list(self.world.actors.values())
                          + list(self.world.peds.values())):
            return None  # something narrow and quick coming from behind picks its own way round: hold our line
        slack = max(0.0, (ego.lane.width - ego.width) / 2 - 0.05)
        # raw geometry (no safety padding): something riding alongside already overlaps the padded
        # margins "now", which would make every option look equally bad
        HX, HY, M, R, m0, m1, ex = packed
        packed = (HX, HY, M, R, np.zeros_like(m0), np.zeros_like(m1), ex)
        best = None
        base = None
        KC = int(np.searchsorted(TIMES, 1.6))  # the next ~1.6 s decide a sideswipe
        # commitment: once we've started edging one way, keep that side unless the other is clearly
        # better — flip-flopping left/right leaves us in the middle, where the threat is going
        pn = getattr(self, "_nudge", None)
        prev_side = (1.0 if pn[0] > 0 else -1.0) if (pn is not None and pn[1] > self.world.t and pn[0]) else 0.0
        for side in (0.0, 1.0, -1.0):  # stay (baseline), +right, -left
            tgt = side * min(self.NUDGE_D, slack)
            if side != 0.0 and abs(tgt) < 0.2:
                continue
            if side != 0.0 and side * ego.d > abs(tgt):
                tgt = ego.d  # already further over than that: "edging over" must not bring us back toward it
            d_t = ego.d + (tgt - ego.d) * smoothstep5(np.clip(TIMES / self.NUDGE_T, 0.0, 1.0))
            o = self._make_option("keep", ego.lane, ego.s, d_t, route, prof, horizon_len)
            # (someone running into us from behind: braking only brings them here sooner, and harder)
            for a in ((0.0, 1.5) if behind else (-8.0, -5.0, -2.5, 0.0, 1.5)):
                c = Cand(f"EVASIVE nudge {'right' if side > 0 else 'left'} · {a:+.1f} m/s²", o, "const", a)
                self._rollout(c, ego, prof, v_des)
                x = np.interp(c.s, o.ps, o.px)
                y = np.interp(c.s, o.ps, o.py)
                h = np.interp(c.s, o.ps, o.ph)
                # where our own steering really puts the body: the sideways move turns the car, and its
                # tail swings the other way (CISS 31226: alongside a stopped car with 0.4 m to spare, a
                # nudge 'away' yawed us 14° and put the rear quarter into it)
                dn, yaw = (self._nudge_d(ego.d, tgt, c.v) if max(abs(tgt), abs(ego.d)) <= 1.0 else
                           roll_d(ego.d, lambda s, g=tgt: g, c.s, c.v, DT))
                c.x, c.y, c.h = x + dn * np.sin(h), y - dn * np.cos(h), h - yaw
                fk, hk = collision_check_oriented(c.x[None], c.y[None], c.h[None], ego.length, ego.width,
                                                  packed, np.array([False]))
                fk0 = min(int(fk[0]), K)
                if a > 0.0 and fk0 < K:
                    continue
                # circle covers are coarse side-by-side, so 'first hit' can't rank options when the
                # threat is already alongside: compare how deep the predicted overlap gets instead
                clr = _clearance(c, ego, packed, KC)
                legal = o.stop_s is None or c.s.max() <= o.stop_s + 0.3
                same = (hyps is not None and fk0 < K and 0 <= int(hk[0]) < len(hyps) and threat_id is not None
                        and hyps[int(hk[0])].obj.id == threat_id)
                key = (fk0 >= K, round(clr + (0.3 if side != 0.0 and side == prev_side else 0.0), 1), fk0, legal, -a)
                if side == 0.0:
                    if base is None or key > base:
                        base = key
                    continue
                if best is None or key > best[0]:
                    c.nudge = tgt
                    best = (key, c, same)
        if best is None or base is None or not (best[0][0] or best[0][1] >= base[1] + 0.3):
            return None  # edging over doesn't buy real separation
        # clearly more room than holding our line, inside our own lane (first field: fully clear?)
        return (K if best[0][0] else 0), best[1], best[2]

    def _evasive_edge(self, ego, route, prof, v_des, horizon_len, packed, hyps):
        """Braking as hard as the road allows still ends in it, and moving over inside our lane is not
        enough: steer round it over the edge — onto the shoulder, or into the empty other half of a
        two-way road — braking at the same time. Only where nobody is and nobody is predicted to be, and
        only as far over as it takes. Returns the option, or None (braking does it / there is no way out)."""
        if ego.lane.kind not in ("drive", "ramp") or ego.v < 4.0:
            return None
        spare = (ego.lane.width - ego.width) / 2
        # a hard steer at speed: about as much sideways as the tyres have left next to the braking
        out = 1.7 if ego.v < 16.0 else max(1.7 - 0.08 * (ego.v - 16.0), 0.8)
        tgts = [ego.d]
        if not ego.lane.right:
            tgts += [spare + e for e in (0.4, 0.8, 1.2, 1.7) if e <= out]
        # Never to the left with somebody coming the other way over there or drifting over the line: the moment
        # they notice, back to their own side is where they go.
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        coming = any(o.v > 1.0 and math.cos(o.h - ego.h) < -0.3 and 0.0 < (o.x - ego.x) * ch + (o.y - ego.y) * sh < 25.0 + 4.0 * (ego.v + o.v)
                     and abs((o.x - ego.x) * sh - (o.y - ego.y) * ch) < 9.0
                     for o in list(self.world.vehicles.values()) + list(self.world.actors.values()) if o is not ego)
        if not ego.lane.left and not is_hw(ego.lane) and self.cond.vis > 60.0 and not coming:
            tgts += [-(spare + e) for e in (0.4, 0.8, 1.2, 1.7, 2.3)]
        best = None
        for i, tgt in enumerate(tgts):
            o = self._make_option("keep", ego.lane, ego.s, np.full(K, tgt), route, prof, horizon_len)
            for a in (-8.0, -5.0, -2.5, 0.0):
                a = max(a, -prof.get("brake_max", 8.0))
                c = Cand(f"EVASIVE round it {'right' if tgt > ego.d else 'left'} · {a:+.1f} m/s²", o, "const", a)
                self._rollout(c, ego, prof, v_des)
                dn, yaw = roll_d(ego.d, lambda s, g=tgt: g, c.s, c.v, DT)
                h = np.interp(c.s, o.ps, o.ph)
                c.x = np.interp(c.s, o.ps, o.px) + dn * np.sin(h)
                c.y = np.interp(c.s, o.ps, o.py) - dn * np.cos(h)
                c.h = h - yaw
                room = self._real_room([c], hyps, packed, ego)[id(c)]
                if i == 0 and room >= 0.1:
                    return None              # (straight on, braking, does it after all)
                if i == 0 or room < 0.25 or (o.stop_s is not None and c.s.max() > o.stop_s + 0.3):
                    continue
                # room to spare counts up to half a metre; then the less far over, and the harder we brake
                key = 2.0 * min(room, 0.5) - 0.5 * abs(tgt - ego.d) - 0.05 * (a + 8.0) - (0.6 if tgt < 0 else 0.0)
                if best is None or key > best[0]:
                    c.nudge = tgt
                    best = (key, c)
        if best is None:
            return None
        best[1].ok, best[1].why = True, "evasive manoeuvre"
        return best[1]

    @staticmethod
    def _nudge_d(d0, tgt, v_arr):
        """Our in-lane offset and heading off the lane at TIMES while steering toward `tgt` with our own
        car's limits: sideways at most ~0.25·v (≈14° off the lane), settling over ~0.15 s."""
        sub = 4
        h = DT / sub
        d = float(d0)
        out_d = np.empty(K)
        out_y = np.empty(K)
        for k in range(K):
            v = float(v_arr[min(k, len(v_arr) - 1)])
            rate = min(2.2, 0.25 * max(v, 0.0))
            step = 0.0
            for _ in range(sub):
                err = tgt - d
                step = max(-rate * h, min(rate * h, err * min(1.0, h / 0.15)))
                if abs(err) < 0.005:
                    step = err
                d += step
            out_d[k] = d
            out_y[k] = math.atan2(step / h, max(v, 1.0))
        return out_d, out_y

    def _beside_blocks_return(self, ego, nudge):
        """Would drifting back from an in-lane nudge (d = nudge, +right) to the lane centre bring us within
        0.8 m of something standing beside us (the circle model reads closer as contact)? Observed only."""
        w = self.world
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        side = 1.0 if nudge < 0 else -1.0  # returning from a left nudge moves us right (lat < 0)
        for o in list(w.vehicles.values()) + list(w.actors.values()) + list(w.peds.values()):
            if o is ego or getattr(o, "v", 0.0) > 1.0:
                continue
            dx, dy = o.x - ego.x, o.y - ego.y
            if abs(dx) > 15 or abs(dy) > 15:
                continue
            lon, lat = dx * ch + dy * sh, -dx * sh + dy * ch
            rel = getattr(o, "h", ego.h) - ego.h
            half_lon = abs(math.cos(rel)) * o.length / 2 + abs(math.sin(rel)) * o.width / 2
            half_lat = abs(math.sin(rel)) * o.length / 2 + abs(math.cos(rel)) * o.width / 2
            if lon + half_lon < -ego.length / 2 - 0.5 or lon - half_lon > ego.length / 2 + 3.0:
                continue
            if lat * side >= 0:
                continue  # on the side we're edged toward, not the one we'd return to
            lat_c = lat - ego.d_bias  # its lateral position relative to the lane centre (left +)
            if abs(lat_c) - half_lat - ego.width / 2 < 0.8:
                return True
        return False

    def _give_room(self, opt, ego, wrong=None) -> float:
        """Somebody on foot, on a bike or coming the wrong way along one side of our lane: use the width our
        own lane has to spare and go by a bit further over. Never out of the lane, never towards anyone
        beside us. Has to be done while still rolling: a standing car cannot move over any more."""
        if ego.lane.kind not in ("drive", "ramp") or ego.v < 0.8 or len(opt.ps) < 2:
            return ego.d_bias if ego.v < 0.8 and abs(ego.d_bias) <= 1.0 else 0.0
        w = self.world
        slack = (ego.lane.width - ego.width) / 2 - 0.1
        if slack < 0.2:
            return 0.0
        want = {1.0: 0.0, -1.0: 0.0}
        for o in list(w.peds.values()) + list(w.actors.values()) + ([wrong] if wrong is not None else []):
            if o is not wrong and (getattr(o, "crosswalk", None) is not None
                                   or getattr(o, "kind", "ped") not in ("ped", "child", "bike")):
                continue
            if abs(o.x - ego.x) > 60.0 or abs(o.y - ego.y) > 60.0:
                continue
            j = int(np.argmin((opt.px - o.x) ** 2 + (opt.py - o.y) ** 2))
            c, sn = math.cos(opt.ph[j]), math.sin(opt.ph[j])
            dx, dy = o.x - opt.px[j], o.y - opt.py[j]
            lon, lat = float(opt.ps[j]) + dx * c + dy * sn, dx * sn - dy * c   # lat: + right, from our centre line
            if j == 0:   # level with us or behind: measured from the car itself
                lon = (o.x - ego.x) * math.cos(ego.h) + (o.y - ego.y) * math.sin(ego.h)
            if not -ego.length / 2 - 1.5 < lon < 8.0 + 4.0 * ego.v or not 0.3 < abs(lat) < (4.5 if o is wrong else 3.2):
                continue
            if isinstance(o, Ped) or hasattr(o, "vx"):
                if abs(o.vx * sn - o.vy * c) > 0.5:
                    continue         # crossing: that is for the brakes, not for the wheel
            away = -1.0 if lat > 0 else 1.0
            need = (ego.width + o.width) / 2 + (self.WARY if o is wrong else self.ROOM_SIDE) - abs(lat)
            want[away] = max(want[away], need)
        side = max(want, key=want.get)
        if want[side] < 0.1 or want[-side] > 0.0:
            return 0.0               # nobody, or people on both sides: the middle it is
        if Dodge._beside(w, ego, ego, side):
            return 0.0
        return side * min(want[side], slack)

    def _squeeze(self, ego, route, prof, horizon_len, packed, hyps):
        """Creep (<= 2.5 m/s) past a standing obstacle edged up to NUDGE_D inside our lane. Returns the
        candidate only if it is clear of every hypothesis over the whole horizon."""
        if ego.lane.kind not in ("drive", "ramp", "connector") or ego.in_lane_change:
            return None
        slack = max(0.0, (ego.lane.width - ego.width) / 2 - 0.05)
        w = self.world
        objs = list(w.peds.values()) + list(w.actors.values()) + list(w.vehicles.values())
        vulnerable = any(o.id in self._gap_expired and (isinstance(o, Ped) or getattr(o, "kind", "") in
                                                         ("ped", "child", "bike", "animal")) for o in objs)
        min_clr = 1.0 if vulnerable else 0.3  # never brush past a person: a metre or we keep waiting
        if getattr(self, "_squeeze_until", -1.0) > w.t:
            # already creeping past: a noisy frame (fog, spray) shouldn't flip us back to a stop — keep
            # going while it stays collision-free with a smaller margin (hysteresis)
            min_clr *= 0.5
        best = None
        # what stands still is measured body to body (the safety layer's circles stick out half a metre past
        # the corners of a truck: 0.7 m beside its nose looked like a hit, and we stood there for minutes);
        # everybody else with the full margins
        still = np.array([h.obj.id in self._gap_expired for h in hyps], bool)
        ex_ = packed[6].copy()
        ex_[still] = True
        others = (*packed[:6], ex_)
        for side in (0.0, 1.0, -1.0):
            tgt = side * min(self.NUDGE_D, slack)
            if side and abs(tgt) < 0.2:
                continue
            d_t = ego.d + (tgt - ego.d) * smoothstep5(np.clip(TIMES / 1.2, 0.0, 1.0))
            o = self._make_option("keep", ego.lane, ego.s, d_t, route, prof, horizon_len)
            c = Cand(f"Squeeze past {'right' if side > 0 else 'left' if side < 0 else 'straight'} · creep", o, "const", 0.8)
            self._rollout(c, ego, prof, 2.5)
            if o.stop_s is not None and c.s.max() > o.stop_s + 0.3:
                continue
            x = np.interp(c.s, o.ps, o.px)
            y = np.interp(c.s, o.ps, o.py)
            h = np.interp(c.s, o.ps, o.ph)
            dn, yaw = self._nudge_d(ego.d, tgt, c.v)   # (as our steering really does it, nose first)
            c.x, c.y, c.h = x + dn * np.sin(h), y - dn * np.cos(h), h - yaw
            fk, _ = collision_check_oriented(c.x[None], c.y[None], c.h[None], ego.length, ego.width,
                                             others, np.array([True]))
            if int(fk[0]) < K:
                continue
            clr = self._real_room([c], hyps, packed, ego)[id(c)]
            if clr < min_clr:
                continue
            if best is None or clr > best[0]:
                c.nudge, c.ok, c.why = tgt, True, "squeezing past (it isn't moving)"
                best = (clr, c)
        return None if best is None else best[1]

    @staticmethod
    def _nudge_fallback(nudge, keep_k):
        # no lane change clears it: edging away inside our lane (it already won ≥0.3 m of predicted
        # separation over holding our line) beats braking in place or swerving into someone else
        if nudge is not None:
            c = nudge[1]
            c.ok, c.why = True, "evasive nudge (away from it)"
            return c, None
        return None
