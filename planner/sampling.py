"""Which ways of driving on there are: the lanes we could be in, how far each is open, and candidate paths rolled out along them."""
from __future__ import annotations

import math

import numpy as np

from brain.geometry import smoothstep5
from brain.hdmap import is_hw
from brain.motion import idm_accel, path_curvature
from brain.sight import YELLOW_MIN_S
from brain.tracks import Vehicle
from nav.router import LC_COST, Route
from nav.router import LEGACY as LC_LEGACY
from planner.around import GoAround
from planner.junction import time_at
from planner.options import _LOOK_TAU, LC_ACCELS, OVER_TOP, Cand, Option, fmt_kind, sample_path
from planner.predict import DT, TIMES, K


class Sampling:
    """Part of EgoPlanner (planner/ego.py)."""

    def _sideways(self, p):
        """What there is to choose from sideways: this lane, the lanes beside it, going back."""
        ego, horizon_len, lanes, manual_throttle, prof = p.ego, p.horizon_len, p.lanes, p.manual_throttle, p.prof
        route, t, v_des, w = p.route, p.t, p.v_des, p.w
        opts: list[Option] = []
        # lane-change progress clock: matches Vehicle.step_lateral (slower below 3 m/s); assume we
        # keep rolling at least gently (+1 m/s²) while changing lanes
        lc_clock = np.cumsum(DT * np.minimum(1.0, (ego.v + 1.0 * (TIMES - DT)) / 3.0))
        self._lc_clock = lc_clock
        if ego.in_lane_change:
            tau = self._lc_tau(ego.lc_d0, ego.lc_T, ego.v, ego.lc_t / ego.lc_T)
            d_keep = ego.lc_d0 * (1.0 - smoothstep5(tau))
        else:
            d_keep = np.full(K, ego.d)
        opts.append(self._make_option("keep", ego.lane, ego.s, d_keep, route, prof, horizon_len))
        if ego.in_lane_change:
            opts[0].lat_spec = (ego.lc_d0, ego.lc_t, ego.lc_T)
            # abort: while still mostly in the lane we came from, steering back is always an option
            # (the lane we're moving into turned hostile half-way — e.g. pulling out slowly on a highway)
            back_id = ego.lane.right if ego.lc_dir == "left" else ego.lane.left if ego.lc_dir == "right" else None
            if back_id and manual_throttle is None:
                bl = lanes[back_id]
                sep_b = (ego.lane.width + bl.width) / 2
                if abs(ego.d) > 0.5 * sep_b:
                    d_or = ego.d - sep_b if ego.lc_dir == "left" else ego.d + sep_b
                    T_ab = 1.5
                    s_b = ego.s * bl.length / max(ego.lane.length, 1e-6)
                    ob = self._make_option("abort", bl, s_b, d_or * (1.0 - smoothstep5(self._lc_tau(d_or, T_ab, ego.v))), route,
                                           prof, horizon_len)
                    ob.lat_spec = (d_or, 0.0, T_ab)
                    opts.append(ob)
        # standstill gap behind a vehicle: enough to steer around it later (more on the highway)
        self._s0_lead = 6.0 if is_hw(ego.lane) else (GoAround.KEEP_BACK if self.around.hold_back else 4.5)
        self._keep_gap = opts[0].lead_gap
        blocker = self._blocked_lead(opts[0], ego)
        self._problem = self._problem_lead(opts[0], ego, v_des) if blocker is None else None
        self._slow_hw_lc = is_hw(ego.lane) and ego.v < 5.0
        wanted = route.wanted_lane_change(ego.lane.id, ego.s) if route else None
        lc_T = prof["lc_T"] if is_hw(w.ego.lane) else max(2.8, prof["lc_T"] - 0.7)
        # the lane the route needs further on: get into it early, while there is still room and a
        # choice of gaps — the last block before a turn is where the queue for it stands, and often
        # has only a few metres of dashed line left
        lane_need = route.lane_need(ego.lane.id, ego.s) if route else None
        forced = wanted is not None
        if wanted is None and lane_need is not None and ego.lane.kind == "drive":
            if route.early_lane_change(ego.lane.id, ego.s) == lane_need[0]:
                wanted = lane_need[0]
        lane_urg = 0.0
        if wanted and lane_need is not None:
            lane_urg = self._lane_urgency(lane_need, ego, lc_T, ego.lane.left if wanted == "left" else ego.lane.right)
        self._lane_want = (wanted, lane_urg, lane_need)
        # little road left for the lane changes the route needs: no faster than leaves time to make them
        # (also halfway through the first of two — it picked up speed there and ran out of road for the second)
        if lane_need is not None and manual_throttle is None and self._closer is None and lane_need[2] < 400.0:
            lim_ = float(ego.lane.speed_limit)
            v_lc = lane_need[2] / (lane_need[1] * (lc_T + 0.5) + 1.5)
            if lane_need[3] != ego.lane.id:
                # the change can only be made on a stretch still ahead of us: what counts is how long that
                # stretch is, not the road before it. Be down to a speed that fits by the time we get there
                win = route.lane_window(lane_need[3])
                v_w = (win + 8.0) / (lane_need[1] * lc_T + 0.3)
                v_lc = min(v_lc, math.sqrt(v_w * v_w + 2.0 * 0.7 * max(lane_need[2] - win, 0.0)))
            v_des = min(v_des, max(v_lc, (0.55 if is_hw(ego.lane) else 0.4) * lim_, 4.0))
        # how far gap acceptance may tighten for it: not at all while there is time, fully when the
        # last chance is close
        self._lc_press = float(np.clip((lane_urg - 0.3) / 0.5, prof["press0"], 1.0)) if wanted else 0.0
        can_lc = (not ego.in_lane_change and ego.lane.kind in ("drive",) and ego.lane.signal is None
                  and t >= getattr(self, "_lc_cooldown", -1.0)
                  and ego.s + max(ego.v, 3.0) * lc_T < ego.lane.lc_ok_until + 15.0
                  and ego.s < ego.lane.lc_ok_until and manual_throttle is None
                  # highway: no pulling out at walking pace into 60 mph traffic unless we're stuck
                  # behind a stopped car or the route needs that lane (and then only into a gap that
                  # is big enough for how fast that lane is really moving — see _lc_gap_check)
                  and (not self._slow_hw_lc or blocker is not None or (wanted is not None and not LC_LEGACY)))
        if can_lc:
            for d, nb in (("left", ego.lane.left), ("right", ego.lane.right)):
                if not nb:
                    continue
                nbl = lanes[nb]
                if nbl.aux == "on":
                    continue
                if nbl.aux == "off" and wanted != "right" and not (self.lc_request and self.lc_request[0] == d):
                    continue
                s2 = ego.s * nbl.length / max(ego.lane.length, 1e-6)
                sep = (ego.lane.width + nbl.width) / 2
                d0 = ego.d + (sep if d == "left" else -sep)
                d_t = d0 * (1.0 - smoothstep5(self._lc_tau(d0, lc_T, ego.v)))
                opts.append(self._make_option(d, nbl, s2, d_t, route, prof, horizon_len))
                opts[-1].lat_spec = (d0, 0.0, lc_T)
        if blocker is not None:
            self.passing = (blocker[0].id, t + 60.0)
        elif self.passing is not None and self.passing[1] < t:
            self.passing = None
        back_urg = {}
        if route:
            for o in opts:
                if o.lat == "keep":
                    o.route_cost = route.cost(o.lane.id, o.s0)
                else:
                    o.route_cost = self._lc_route_cost(route, o, ego, blocker)
                    if o.lat in ("left", "right") and o.lat != wanted:
                        # moving over there, how soon would the route need us back on this side?
                        nd = route.lane_need(o.lane.id, o.s0)
                        if nd is not None and nd[0] != o.lat:
                            back_urg[o.lat] = self._lane_urgency(nd, ego, lc_T)
        p.back_urg, p.blocker, p.forced, p.lane_need, p.lane_urg = back_urg, blocker, forced, lane_need, lane_urg
        p.lc_T, p.opts, p.v_des, p.wanted = lc_T, opts, v_des, wanted

    def _candidates(self, p):
        """Every option at every acceleration, and following the road, rolled out over the horizon."""
        ego, manual_throttle, opts, prof, v_des, w = p.ego, p.manual_throttle, p.opts, p.prof, p.v_des, p.w
        cands: list[Cand] = []
        for o in opts:
            if o.lat == "keep":
                for a in prof["accels"]:
                    cands.append(Cand(f"Keep lane · {a:+.1f} m/s²", o, "const", a))
                cands.append(Cand("Follow / stop smoothly", o, "follow", 0.0))
            else:
                for a in LC_ACCELS:
                    cands.append(Cand(f"Change {o.lat} · {a:+.1f} m/s²", o, "const", a))
                cands.append(Cand(f"Change {o.lat} · follow", o, "follow", 0.0))
        if manual_throttle is not None:
            a_man = 2.5 * manual_throttle if manual_throttle >= 0 else 8.0 * manual_throttle
            cands = [Cand("Driver input", opts[0], "const", a_man)]

        # stopped bus/truck/car beside our path: fold "pass it slowly" into the follow candidates' speed
        # cap (with a comfortable braking ramp before it), so the planner slows *before* drawing level
        static_side = self._static_beside(ego) if not is_hw(ego.lane) else []
        self._static_side = static_side
        # visible intent: a car beside our path angled INTO our lane (nosing out of a side lane / a gap /
        # a parking spot) — pass it at a speed we can stop from, not at full speed with 2 m to spare
        nosing = self._nosing_in(ego, opts[0]) if not is_hw(ego.lane) else []
        exp_ids = getattr(self, "_gap_expired", set())
        if exp_ids:
            ch_, sh_ = math.cos(ego.h), math.sin(ego.h)
            for o in list(w.vehicles.values()) + list(w.peds.values()) + list(w.actors.values()):
                if o.id in exp_ids:
                    lon_ = (o.x - ego.x) * ch_ + (o.y - ego.y) * sh_
                    if -3.0 < lon_ < 35.0:
                        L_ = getattr(o, "length", 0.5)
                        nosing.append((lon_ - L_ / 2 - ego.length / 2 - 3.0, 2.5, lon_ + L_ / 2 + ego.length / 2 + 3.0, o.id))
        self._nosing = nosing
        static_side = static_side + [n[:3] for n in nosing]
        for o in opts:
            if not static_side or o.vcap is None:
                continue
            vc = o.vcap.copy()
            for lon0, cap, lon1 in static_side:
                zone = (o.ps >= lon0) & (o.ps <= lon1)
                vc[zone] = np.minimum(vc[zone], cap)
                pre = o.ps < lon0
                vc[pre] = np.minimum(vc[pre], np.sqrt(cap * cap + 2.0 * 2.0 * (lon0 - o.ps[pre])))
            o.vcap = vc

        # ---- rollouts
        for c in cands:
            self._rollout(c, ego, prof, v_des if manual_throttle is None else 60.0)
            o = c.opt
            x = np.interp(c.s, o.ps, o.px)
            y = np.interp(c.s, o.ps, o.py)
            h = np.interp(c.s, o.ps, o.ph)
            dd = self._cand_d(c, ego)
            x = x + dd * np.sin(h)
            y = y - dd * np.cos(h)
            c.x, c.y, c.h = x, y, h - self._own_yaw(c, ego, dd)
        p.cands, p.static_side = cands, static_side

    def _index_crosswalks(self):
        """The painted area of every crosswalk on the map: a box round it to find the ones near a path
        quickly, and its real outline (edges as outward normals + offsets) to say where the path is on it —
        a crosswalk lying at an angle fills little of its box, and taking the box for the crossing had the
        car 'already on it' five metres before the paint (and driving on to 'clear' it at someone)."""
        cws = self.world.map.crosswalks
        self._cw_rects = None
        self._cw_edges = []
        if cws:
            self._cw_rects = np.array([[min(p[0] for p in c.poly), min(p[1] for p in c.poly),
                                        max(p[0] for p in c.poly), max(p[1] for p in c.poly)] for c in cws])
            for c in cws:
                P = np.asarray(c.poly, float)[:, :2]
                Q = np.roll(P, -1, axis=0)
                sgn = 1.0 if float(np.sum(P[:, 0] * Q[:, 1] - Q[:, 0] * P[:, 1])) >= 0 else -1.0
                N = np.column_stack([(Q[:, 1] - P[:, 1]) * sgn, -(Q[:, 0] - P[:, 0]) * sgn])
                N /= np.maximum(np.hypot(N[:, 0], N[:, 1]), 1e-9)[:, None]
                self._cw_edges.append((N, N[:, 0] * P[:, 0] + N[:, 1] * P[:, 1]))

    # ------------------------------------------------------------------
    def route_lanes(self, route: Route, lane, n=4):
        out = []
        cur = lane
        for _ in range(n):
            nxt = route.best_successor(cur.id) if route else None
            if nxt is None or route.C.get(nxt, float("inf")) == float("inf"):
                if cur.successors and route is None:
                    nxt = cur.successors[0]
                else:
                    break
            out.append(nxt)
            cur = self.world.map.lanes[nxt]
        return out

    def _over(self, limit):
        """How far over the posted limit the chosen mode lets us go here (m/s, >= 0)."""
        frac, top = self._prof.get("over", (0.0, 0.0))
        frac, top = frac + max(self._offset, 0.0), top + (OVER_TOP if self._offset > 0 else 0.0)
        # only with a dry road under us and a long way to see
        ok = min(max((self.cond.brake_max - 4.0) / 3.0, 0.0), 1.0) * min(max((self.cond.vis - 80.0) / 120.0, 0.0), 1.0)
        return np.minimum(np.asarray(limit, float) * frac, min(top, OVER_TOP)) * ok

    def _make_option(self, lat, lane, s, d_of_t, route, prof, horizon_len):
        w = self.world
        lanes = w.map.lanes
        rl = self.route_lanes(route, lane)
        px, py, ph, ps, plim, bounds, complete = sample_path(lanes, lane, s, rl, horizon_len)
        plim = plim + self._over(plim)
        kap = path_curvature(ph, ps)
        if len(kap) >= 5:  # ~4 m moving average: lane/connector seams give one-sample heading kinks
            kap = np.convolve(np.pad(kap, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
        opt = Option(lat, lane, s, rl, px, py, ph, ps, plim, kap, d_of_t)
        # speed we may have at each point so the curve stays under the lateral-accel budget,
        # propagated backwards with a gentle 2 m/s² so the follow candidate slows *before* the turn
        vc = np.sqrt(prof["lat"] / np.maximum(kap, 1e-4))
        dss = np.diff(ps)
        b_prev = min(2.0, 0.8 * prof["comfort"])  # (less on a slippery road)
        for i in range(len(vc) - 2, -1, -1):
            vc[i] = min(vc[i], math.sqrt(vc[i + 1] ** 2 + 2.0 * b_prev * max(dss[i], 0.0)))
        opt.vcap = opt.vcurve = vc
        ego = w.ego
        # people beside the path: keep to a speed from which we can still stop if one steps out — until we
        # are so close that we are past before they could reach us (then nothing holds us back)
        opt.ped_cap = self._ped_envelope(opt, ego, prof)
        if opt.ped_cap is not None:
            opt.vcap = np.minimum(vc, opt.ped_cap)
        # stop requirements along this path
        fy_wait = None
        # already inside a left-turn connector (pulled into the middle on a flashing yellow arrow, or the
        # light changed while we were in there): keep yielding to oncoming traffic, then finish the turn
        if ego.lane.signal is not None and ego.lane.movement == "left":
            wt = self._left_wait(ego.lane, -ego.s, ego)
            if wt is not None:
                fy_wait = wt
                opt.stop_s, opt.stop_why = wt, "oncoming traffic (left turn — waiting in the intersection)"
        for lid, at in bounds[1:]:
            ln = lanes[lid]
            if ln.signal is None:
                if ln.control is not None:
                    # stop / yield sign, or an unsignalled left across oncoming traffic
                    dist = at - ego.length / 2 - 0.6
                    if dist >= -2.0:
                        why = self._sign_wait(ln, at, dist, ego)
                        if why is None and dist > 0.5 and self._box_full(bounds, [b[0] for b in bounds].index(lid), ego):
                            why = "intersection exit blocked"
                        if why is not None:
                            opt.stop_s, opt.stop_why = max(dist, 0.0), why
                            break
                elif ln.kind == "connector":
                    # the through road of a junction without signals: nothing to wait for but room
                    dist = at - ego.length / 2 - 0.6
                    if dist > 0.5 and self._box_full(bounds, [b[0] for b in bounds].index(lid), ego):
                        opt.stop_s, opt.stop_why = dist, "intersection exit blocked"
                        break
                continue
            dist = at - ego.length / 2 - 0.6
            if dist < -2.0:
                continue  # front bumper well past the line: committed, clear the intersection
            col = self._light(ln)[0]
            stop, why = False, ""
            if col == "R":
                stop, why = True, "red light"
            elif col is None:
                # too far off / too foggy / round a bend: it may be red when it comes into view. Nothing to
                # do while a gentle stop is still possible later; from there on slow down for it
                stop, why = (ego.v * ego.v / (2 * max(dist, 0.1)) > min(1.2, 0.35 * prof.get("brake_max", 8.0))
                             or dist < 8.0), "a light I can't read yet"
            elif col == "Y":
                # US rule: entering on yellow is legal. Go if we'll be past the line before red and
                # stopping isn't a gentle, easy stop; stop if we can stop comfortably and won't make it
                t_left = self._yellow_left(ln)
                make_it = ego.v > 3.0 and dist / max(ego.v, 0.1) < t_left - 0.5
                gentle = ego.v * ego.v / (2 * max(dist, 0.1)) < 1.5
                # (not in time before it goes red: then stop whenever the road lets us, comfortable or not — on
                # snow no stop is "comfortable", and rolling on at a yellow 100 m away ends in the red)
                b_ok = prof["comfort"] if make_it else max(prof["comfort"], 0.95 * min(prof.get("brake_max", 8.0), 4.0))
                if ego.v * ego.v / (2 * b_ok) < dist and not (make_it and not gentle):
                    stop, why = True, "yellow light"
                    if self._amber_go(ln, dist, ego):
                        stop = False
            elif col == "FY" and ln.movement == "left":
                # flashing yellow arrow: pull into the intersection and wait there for a gap in
                # oncoming traffic (so we can finish the turn when it clears or the light changes)
                wt = self._left_wait(ln, at, ego)
                if wt is not None:
                    stop, why = True, "oncoming traffic (left turn on flashing yellow — waiting in the intersection)"
                    fy_wait = wt
            if col == "G" and not stop and dist > 0.0:
                # It may turn yellow at any moment. On a slippery road there is a speed above which we could
                # then neither stop before the line nor be past it in time (snow, 40 mph: slid over the line
                # on red): be below it over the stretch where that would catch us out.
                b = 0.9 * prof.get("brake_max", 8.0)
                v_ok = 2.0 * b * (YELLOW_MIN_S - 0.5 - 0.4)
                if v_ok < ego.lane.speed_limit:
                    left = dist - ps
                    v_ = max(ego.v, v_ok)
                    zone = (left > (YELLOW_MIN_S - 0.5) * v_ok) & (left < 0.4 * v_ + v_ * v_ / (2.0 * b))
                    cap = np.where(zone, v_ok, 1e3)
                    for i in range(len(cap) - 2, -1, -1):
                        cap[i] = min(cap[i], math.sqrt(cap[i + 1] ** 2 + 2.0 * b_prev * max(dss[i], 0.0)))
                    opt.vcap = np.minimum(opt.vcap, cap)
                    opt.sig_cap = cap
            if not stop and dist > 0.5 and self._box_full(bounds, [b[0] for b in bounds].index(lid), ego):
                stop, why = True, "intersection exit blocked"
            if stop:
                opt.stop_s = max(dist, 0.0) if fy_wait is None else fy_wait
                opt.stop_why = why
            break
        # crosswalk yield (hard rule): stop before a crosswalk the path crosses while a pedestrian
        # is on it near our crossing point, or about to step into our way
        if self._cw_rects is not None and len(ps):
            ped_cw = {}
            for p in w.peds.values():
                if p.crosswalk is not None:
                    ped_cw.setdefault(p.crosswalk, []).append(p)
            if ped_cw:
                x0, y0, x1, y1 = self._cw_rects.T
                inside = ((px[:, None] >= x0) & (px[:, None] <= x1) & (py[:, None] >= y0) & (py[:, None] <= y1))
                for ci in np.nonzero(inside.any(axis=0))[0]:
                    cw = w.map.crosswalks[ci]
                    peds = ped_cw.get(cw.id)
                    if not peds:
                        continue
                    # (the path points really on the paint, half a metre of margin for the spacing of
                    # the points; the box only said which crossings to look at)
                    N_, b_ = self._cw_edges[ci]
                    on = inside[:, ci].copy()
                    idx = np.nonzero(on)[0]
                    on[idx] = ((px[idx, None] * N_[:, 0] + py[idx, None] * N_[:, 1]) <= b_ + 0.5).all(axis=1)
                    if not on.any():
                        continue
                    k = int(np.argmax(on))
                    entry = ps[k] - ego.length / 2 - 1.0
                    if entry < -0.5:
                        # already on it. Moving at speed: clear it. Crept/stopped onto it while
                        # someone is crossing nearby: hold still until they are clear of us.
                        if ego.v < 2.0:
                            # hold only for someone in front of our bumper or walking into that space
                            # within ~2 s. People standing beside the car are waiting for US to clear the
                            # crosswalk: holding for them deadlocks the corner, so creep off it.
                            ch_, sh_ = math.cos(ego.h), math.sin(ego.h)
                            front = ego.length / 2
                            half = ego.width / 2 + 0.9
                            for p in peds:
                                hit = False
                                for tt in (0.0, 0.7, 1.4, 2.1):
                                    qx, qy = p.x + p.vx * tt - ego.x, p.y + p.vy * tt - ego.y
                                    lon, lat = qx * ch_ + qy * sh_, -qx * sh_ + qy * ch_
                                    if front - 0.6 < lon < front + 4.5 and abs(lat) < half:
                                        hit = True
                                        break
                                if hit:
                                    opt.stop_s = 0.0
                                    opt.stop_why = f"pedestrian #{p.id} in crosswalk"
                                    opt.stop_obj = p
                                    break
                        continue
                    # The law: do not be on a crosswalk while someone on it is within about a lane and a
                    # half of us. So what counts is where each person will be *while our body is on it*
                    # (if we go now) — not how near they are at this instant. Someone already across and
                    # walking away releases us as soon as they will be clear by then; someone far off who
                    # cannot get near in that time never stops us.
                    kk = np.nonzero(on)[0]
                    k1 = int(kk[-1])
                    go = self._go_times(opt, ego, prof)
                    t_in = time_at(go, max(ps[k] - ego.length / 2, 0.0))
                    t_out = time_at(go, ps[k1] + ego.length / 2 + 0.5) + 0.3
                    hh = float(ph[k])
                    nx, ny = -math.sin(hh), math.cos(hh)
                    cxp, cyp = px[k], py[k]
                    reach = max(1.5 * ego.lane.width, 5.0) + 0.75
                    for p in peds:
                        y0 = (p.x - cxp) * nx + (p.y - cyp) * ny
                        vy = p.vx * nx + p.vy * ny
                        ya, yb = y0 + vy * t_in, y0 + vy * t_out
                        near = 0.0 if ya * yb <= 0.0 else min(abs(ya), abs(yb))
                        if near < reach:
                            # Someone standing still beside our path is waiting — at the kerb for their
                            # own signal, or for us to go by. Give them the moment a person about to step
                            # off needs to show it; after that they are passed at a speed we can stop
                            # from if they do move (the speed envelope), not waited on without end.
                            # (Held-out turn-prep #29: 150 s stopped mid-turn for people waiting at the
                            # corner for their WALK.) Anyone moving, or in our way, still stops us.
                            if (abs(y0) > ego.width / 2 + 0.8 and p.vx * p.vx + p.vy * p.vy < 0.09
                                    and self.agents.still_for(p.id, w.t) > self.KERB_WAIT_S):
                                continue
                            s_stop = max(entry, 0.0)
                            if opt.stop_s is None or s_stop < opt.stop_s:
                                opt.stop_s = s_stop
                                opt.stop_why = f"pedestrian #{p.id} in crosswalk"
                                opt.stop_obj = p
                            break
        if fy_wait is not None and opt.stop_s is not None and opt.stop_s > fy_wait + 0.5:
            opt.stop_s = fy_wait  # never stop across the oncoming lanes (e.g. for a crosswalk beyond them)
        # right hook: before turning right, check the right mirror — a bike (or moped) coming up on our
        # right going straight reaches the corner first → yield at the turn entry, like a stop line
        rh = self._right_hook(bounds, lanes, ego)
        if rh is not None and (opt.stop_s is None or rh[0] < opt.stop_s):
            opt.stop_s, opt.stop_why, opt.stop_obj = rh[0], f"{fmt_kind(rh[1])} #{rh[1].id} on our right (right turn)", rh[1]
        if not complete and opt.stop_s is None:
            end_lane = lanes[bounds[-1][0]]
            is_dest = route is not None and end_lane.id == route.dest.lane
            if not end_lane.successors and not is_dest:
                opt.stop_s = max(ps[-1] - ego.length / 2 - 1.0, 0.0)
                opt.stop_why = "lane ends"
        # leader along this path (from our front bumper)
        i0 = int(np.searchsorted(ps, ego.length / 2))
        if i0 < len(ps) - 1:
            gap, lv, obj = self._path_leader(ego, px[i0:], py[i0:], ph[i0:], ps[i0:] - ps[i0], prof, margin=0.3)
            opt.lead_gap, opt.lead_v, opt.lead_obj = gap, (lv or 0.0), obj
            opt.lead_a = float(getattr(obj, "a", 0.0) or 0.0) if obj is not None else 0.0
        return opt

    # ------------------------------------------------------------------
    def _box_full(self, bounds, idx, ego: Vehicle) -> bool:
        """Don't block the box (the rule in every state; N.C.G.S. 20-142.5): no driving into a junction
        unless the whole car fits beyond the paths that cross or join ours in it. `bounds[idx]` is our turn
        path. Where we would end up standing — behind the tail of whatever the cameras show standing ahead
        on our path, the moving cars in between pulling up ahead of us too — has to be clear of the last of
        those paths. A car standing inside the junction on our own path counts like one beyond it."""
        w = self.world
        lanes = w.map.lanes
        conn_id, at = bounds[idx]
        out = set(lanes[conn_id].successors)
        # paths that CROSS ours. One that merely joins it (a merge, a lane ending, the next lane's turn
        # into the same street) is held up by the same queue we are: standing there takes nothing from it
        ends = [c[1] for c in w.conflicts(conn_id) if not (out & set(lanes[c[2]].successors))]
        if not ends:
            return False  # nothing crosses this path: a merge, a fork or a plain link between two roads
        box_end = at + max(ends)  # (path distances are from our own centre)
        occ = w._occ
        used = 0.0
        for lid, a in bounds[idx:idx + 4]:
            if a > box_end + 40.0:
                break
            for so, o in occ.get(lid, ()):
                if o is ego:
                    continue
                if o.v < 2.0:
                    tail = a + so - o.length / 2 - used - 3.0 - ego.length  # our rear bumper, stood behind it
                    return tail < box_end + 0.5
                used += o.length + 2.5
        return False

    def _turn_ahead(self, ego: Vehicle):
        """"left" / "right" when our route turns at the junction we are in or coming up to, else None: the
        indicator goes on at least 100 ft before the turn (the usual state rule; about 4 s at speed) and
        stays on through it, so oncoming drivers and people crossing know what we are waiting to do."""
        ln = ego.lane
        if ln.kind != "connector":
            if not ego.route or ln.length - ego.s > max(40.0, 4.0 * ego.v):
                return None
            ln = self.world.map.lanes[ego.route[0]]
        mv = getattr(ln, "movement", None)
        return mv if mv in ("left", "right") else None

    @staticmethod
    def _cand_d(c: Cand, ego: Vehicle):
        """Lateral offset over the horizon for this candidate. Lane-change progress depends on the
        candidate's own speed (same rule as Vehicle.step_lateral: full rate from 3 m/s, paused at 0),
        so braking mid-change is predicted to *stay* across the line rather than finish it."""
        o = c.opt
        if o.lat_spec is None:
            return o.d_of_t
        d0, t0, T = o.lat_spec
        v_prev = np.maximum(np.concatenate(([ego.v], c.v[:-1])), 0.0)
        # ...and sideways speed is capped at half the forward speed (steering geometry): braking hard in
        # the middle of a swerve leaves the car across the line, short of where the swerve was going
        # (CISS 27360: braking flat out half-way into the next lane, we stopped straddling the line in
        # front of the car coming over it)
        ad = abs(float(d0))
        tau = min(max(t0 / T, 0.0), 1.0) if T > 0 else 1.0
        out = np.empty(len(v_prev))
        for k, v in enumerate(v_prev):
            m = min(1.0, v / 3.0)
            slope = ad * 30.0 * tau * tau * (1.0 - tau) ** 2 / T
            cap = 0.5 * v
            if slope * m > cap and slope > 0.0:
                m = cap / slope
            tau = min(1.0, tau + DT * m / T)
            out[k] = tau
        return d0 * (1.0 - smoothstep5(out))

    @staticmethod
    def _own_yaw(c: Cand, ego: Vehicle, dd) -> np.ndarray:
        """How far our body is turned off the lane while it moves sideways (rad, + = nose to the right)
        over the horizon. A car points the way it is travelling: at a crawl even a slow sideways move
        turns the nose a long way (1.4 m/s forward, 0.6 m/s sideways: 23 degrees), and the front corner
        is in the next lane well before the middle of the car is (ladder L9, highway: creeping out into
        a lane of 25 m/s traffic, our front corner was clipped by a car the plan had passing clear)."""
        dd = np.asarray(dd, float)
        if dd.ndim == 0 or len(dd) < 2:
            return 0.0
        d_dot = np.gradient(dd, DT)  # (along the option's own offset: a lane change counts from the new lane)
        if not np.any(np.abs(d_dot) > 1e-3):
            return 0.0
        return np.arctan2(d_dot, np.maximum(c.v, 1.0))

    def _in_lane_ahead(self, lane, x, y, length=260.0):
        """Is (x, y) inside `lane` or its straight-on continuation within `length` m?"""
        lanes = self.world.map.lanes
        cur, run = lane, 0.0
        while cur is not None and run < length:
            pts = np.asarray(cur.poly.pts, float)
            if len(pts):
                d2 = float(np.min((pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2))
                if d2 < (cur.width / 2 + 0.5) ** 2:
                    return True
            run += cur.length
            nxt = None
            k = cur.id.rsplit(":", 1)[-1]
            for sid in cur.successors:
                L = lanes[sid]
                if L.movement in (None, "straight") and L.kind != "bike":
                    if nxt is None or sid.endswith(":" + k):
                        nxt = L
            cur = nxt
        return False

    def _follow_T(self, o: "Option", prof):
        """Time headway to keep: +1 s behind a car we've seen brake-check / brake for no reason, so its
        next stab at the brakes doesn't force an emergency stop while we wait for a gap to pass."""
        if o.lead_obj is None:
            return prof["T"]
        extra = 1.0 if self.lead_brakes.get(o.lead_obj.id) else 0.0
        return prof["T"] + max(extra, 1.5 * self.agents.risk(o.lead_obj.id))

    def _static_beside(self, ego: Vehicle):
        """Stopped vehicles we are about to pass in an adjacent lane: (distance along our path to
        their rear, speed cap). Buses get the lowest cap (passengers step out in front of them)."""
        w = self.world
        out = []
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        for o in list(w.vehicles.values()) + list(w.actors.values()):
            if o is ego or o.v >= 0.5 or getattr(o, "kind", "") not in ("car", "truck", "bus"):
                continue
            dx, dy = o.x - ego.x, o.y - ego.y
            lon = dx * ch + dy * sh
            lat = -dx * sh + dy * ch
            if -o.length / 2 - ego.length / 2 < lon < 60.0 and 1.6 < abs(lat) < 5.5:
                cap = 3.5 if o.kind == "bus" else (5.5 if o.kind == "truck" else 8.0)
                out.append((lon - o.length / 2 - ego.length / 2, cap, lon + o.length / 2 + ego.length / 2))
        return out

    def _nosing_in(self, ego: Vehicle, keep: "Option"):
        """Vehicles beside/ahead of our path whose body points into our lane while slow or creeping:
        (lon0, cap, lon1, id). Angle is measured against OUR LANE's direction at that spot (so a bend
        doesn't look like intent). Only what the cameras show: position, heading, speed."""
        w = self.world
        out = []
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        for o in list(w.vehicles.values()) + list(w.actors.values()):
            if o is ego or getattr(o, "kind", "") not in ("car", "truck", "bus") or o.v > 6.0:
                continue
            dx, dy = o.x - ego.x, o.y - ego.y
            lon = dx * ch + dy * sh
            lat = -dx * sh + dy * ch
            if not (-2.0 < lon < 45.0 and 1.2 < abs(lat) < 6.0):
                continue
            ref_h = ego.h
            if keep is not None and len(keep.ps) > 1:
                ref_h = float(np.interp(max(lon, 0.0), keep.ps, np.unwrap(keep.ph)))
            rel = (o.h - ref_h + math.pi) % (2 * math.pi) - math.pi
            if abs(rel) > 2.2 or rel * lat > 0:
                continue  # oncoming, or pointing away from our lane
            moving = o.v > 0.4
            thr = 0.12 if (moving and lon < 25.0) else 0.26
            if abs(rel) < thr:
                continue
            # the caution is for what could come out in FRONT of us: we approach at a speed we can stop
            # from. Follow its nose along the way it points to where it would cross our path — if that
            # strip starts where our front bumper already is (it is aimed at our side, or at where we
            # have just been), there is nothing left to stop short of, and slowing only keeps us in
            # its way for longer.
            lon_f = lon + 0.5 * o.length * math.cos(rel)
            lat_f = lat + 0.5 * o.length * math.sin(rel)
            if lat_f * lat > 0.0:  # (its nose is still on its own side of our path)
                cross = lon_f - lat_f / math.tan(rel)
                if cross - (0.5 * o.width + 0.5) / max(abs(math.sin(rel)), 0.3) < 0.5 * ego.length:
                    continue
            cap = 3.0 if moving else 5.0
            out.append((lon - o.length / 2 - ego.length / 2 - 2.0, cap, lon + o.length / 2 + ego.length / 2 + 4.0,
                        o.id))
        return out

    def _lane_urgency(self, need, ego: Vehicle, lc_T, nb=None) -> float:
        """How pressing the lane change the route needs is, 0..1: what it takes (each change, plus
        finding a gap for it, at the speed traffic is moving) against the road left to do it in —
        and no later than the tail of a queue standing in that lane (visible): beside a standing
        queue there is no gap to find, behind it there is."""
        w = self.world
        _, n, d_last, _ = need
        v_ref = max(ego.v, 0.5 * float(ego.lane.speed_limit), 4.0)
        d_min = n * v_ref * (lc_T + 2.0)
        d_plan = d_min + n * max(250.0, 25.0 * v_ref)
        if nb:  # the lane we want is beside us: where does its queue (if any) end?
            nbl = w.map.lanes[nb]
            s2 = ego.s * nbl.length / max(ego.lane.length, 1e-6)
            lead = w.lane_leader(nb, s2, ego)
            if lead is not None and lead[1].v < 2.0:
                d_last = min(d_last, max(lead[0] - s2 - lead[1].length, 0.0))
        return float(np.clip((d_plan - d_last) / max(d_plan - d_min, 1.0), 0.0, 1.0))

    def _seek_gap(self, cands, side, urg, need, ego: Vehicle):
        """No gap beside us for the lane change the route needs — make one. Every way of driving on
        in our own lane is scored by whether it brings us level with a gap we could then move into:
        easing off to drop in behind the car beside us, or pulling ahead of it (never past the
        limit) — judged with the same gap rule the lane change itself must pass, on where everyone
        will be by then. Close to the last place to change, rolling slowly buys time for a gap to
        open (never stopping for it: a car parked in a live lane is its own hazard)."""
        w = self.world
        nb = ego.lane.left if side == "left" else ego.lane.right
        if not nb:
            return None
        nbl = w.map.lanes[nb]
        k_s = nbl.length / max(ego.lane.length, 1e-6)
        s2 = ego.s * k_s
        cars = []
        fol = w.lane_follower(nb, s2, ego, max_dist=120.0)
        if fol:
            cars.append(fol)
        at = s2
        for _ in range(3):
            ld = w.lane_leader(nb, at, ego, max_dist=90.0)
            if not ld:
                break
            cars.append(ld)
            at = ld[0] + 0.1
        if not cars:
            return None
        S = np.array([c[0] for c in cars], float)
        V = np.array([max(c[1].v, 0.0) for c in cars], float)
        L = np.array([c[1].length for c in cars], float)
        press = self._lc_press
        ks = [k for k in (4, 9, 14, 19, 24) if k < K]  # where everyone is 1 … 5 s from now
        # near the last chance: no faster than leaves ~8 s to find the gap (walking pace at least —
        # half the limit on a highway, where crawling in a live lane is not an option)
        floor = 0.5 * float(ego.lane.speed_limit) if is_hw(ego.lane) else max(2.5, 0.2 * float(ego.lane.speed_limit))
        v_buy = max(need[2] / 8.0, floor) if need is not None else None
        best_all = 0.0
        for c in cands:
            if not c.ok or c.opt.lat != "keep" or c.score is None:
                continue
            best = 0.0
            for k in ks:
                tau = float(TIMES[k])
                se = s2 + float(c.s[k]) * k_s
                ve = float(c.v[k])
                pos = S + V * tau
                short = 0.0
                ahead = pos > se
                if ahead.any():
                    j = int(np.argmin(np.where(ahead, pos, np.inf)))
                    g = pos[j] - se - (L[j] + ego.length) / 2
                    short += max(self._gap_need(ve, V[j], False, press) - g, 0.0)
                if (~ahead).any():
                    j = int(np.argmax(np.where(~ahead, pos, -np.inf)))
                    g = se - pos[j] - (L[j] + ego.length) / 2
                    short += max(self._gap_need(V[j], ve, True, press) - g, 0.0)
                best = max(best, (1.0 - min(short / 8.0, 1.0)) * (1.0 - 0.06 * tau))
            gain = 2.0 * urg * best
            if v_buy is not None:
                gain -= 0.3 * urg * max(float(c.v[min(9, K - 1)]) - v_buy, 0.0)
            c.score = round(c.score + gain, 3)
            best_all = max(best_all, best)
        return side, round(best_all, 2)

    def _lc_route_cost(self, route: Route, o: "Option", ego: Vehicle, blocker):
        """Route cost of changing into o.lane, allowing a change back once we are past whatever we
        are overtaking (so passing a stalled truck isn't scored as 'abandon the route')."""
        lanes = self.world.map.lanes
        base = route.follow_cost(o.lane.id, o.s0)
        pass_len = 30.0
        if blocker is not None:
            pass_len = max(25.0, blocker[1] + blocker[0].length + 12.0)
        s_ret = o.s0 + pass_len
        if s_ret < o.lane.lc_ok_until - 5.0:
            back = ego.lane
            s_back = s_ret * back.length / max(o.lane.length, 1e-6)
            base = min(base, pass_len + LC_COST + route.follow_cost(back.id, s_back))
        return base

    def _rollout(self, c: Cand, ego: Vehicle, prof, v_des):
        o = c.opt
        a = ego.a
        v = ego.v
        s = 0.0
        S = np.zeros(K)
        V = np.zeros(K)
        A = np.zeros(K)
        for k in range(K):
            tk = TIMES[k]
            if c.kind == "follow":
                gap = None
                dv = 0.0
                if o.lead_gap is not None:
                    gap = o.lead_gap + float(o.lead_disp(tk - DT)) - s
                    dv = v - o.lead_v_at(tk - DT)
                if o.stop_s is not None:
                    g2 = o.stop_s - s
                    if gap is None or g2 < gap:
                        gap, dv = g2, v
                vd = v_des if o.vcap is None else min(v_des, max(float(np.interp(s, o.ps, o.vcap)), 2.0))
                target = idm_accel(v, vd, None if gap is None else max(gap, 0.05), dv, prof["amax"],
                                   prof["comfort"] * 0.8,
                                   (self._s0_lead if (o.stop_s is None or gap != o.stop_s - s) else 0.3),
                                   self._follow_T(o, prof))
                target = max(-prof.get("brake_max", 8.0), -8.0, min(target, prof["amax"]))
                if o.vcurve is not None and v > 2.0:
                    # a bend ahead: the speed it allows falls along the path, and the rule above only
                    # notices once we are over it — and then eases off too gently to get back under it
                    # (pulling away into a tight turn it ran 10 % wide of the limit it had set itself, and
                    # the option was thrown out). Look along the next seconds of road and ease off as much
                    # as the slowest point of it asks — early and gently, the way a driver lifts for a bend.
                    d = v * _LOOK_TAU
                    va = np.maximum(np.interp(s + d, o.ps, o.vcurve), 2.0)
                    need = float(((va * va - v * v) / (2.0 * d)).min())
                    if need < 0.0:
                        target = min(target, need)
            else:
                target = c.a_target
            # the brakes only deliver what the road gives (planned with the grip we believe we have)
            target = max(target, -prof.get("brake_max", 9.0))
            if k == 0:
                c.target0 = target
            jerk = 30.0 if target < -3.5 else 8.0
            a += max(-jerk * DT, min(jerk * DT, target - a))
            if v >= v_des - 1e-6 and a > 0:
                a = 0.0
            nv = min(max(v + a * DT, 0.0), max(v_des, v))
            s += 0.5 * (v + nv) * DT
            v = nv
            S[k], V[k], A[k] = s, v, a
        c.s, c.v, c.a = S, V, A

    @staticmethod
    def _lc_tau(d0, T, v0, tau0=0.0):
        """Lane-change progress (0..1) over the horizon, matching Vehicle.step_lateral: slower below
        3 m/s and sideways speed capped at 0.5·v. Assumes we keep rolling gently (+1 m/s²)."""
        out = np.empty(K)
        tau = float(tau0)
        ad = abs(float(d0))
        for k in range(K):
            v = max(v0 + 1.0 * (TIMES[k] - DT), 0.0)
            m = min(1.0, v / 3.0)
            slope = ad * 30.0 * tau * tau * (1.0 - tau) ** 2 / T
            cap = 0.5 * v
            if slope * m > cap and slope > 0.0:
                m = cap / slope
            tau = min(1.0, tau + DT * m / T)
            out[k] = tau
        return out

    def _path_leader(self, ego, px, py, ph, ps, prof, margin=0.3):
        """Nearest thing along a path that we have to follow or stop behind: (gap, its speed along the
        path, object) or (None, None, None). Built from the observed positions and velocities only.

        Something *crossing* the path (a person on a crosswalk, a car going across far ahead) only counts
        if it can still be in our way when we could be there: it is not a parked obstacle at the spot it
        happens to be crossing. The space-time predictions in the safety layer cover it either way."""
        w = self.world
        if len(px) == 0:
            return None, None, None
        R = float(ps[-1]) + 12.0
        dx0 = w.A_x - ego.x
        dy0 = w.A_y - ego.y
        near = (dx0 * dx0 + dy0 * dy0) < R * R
        near &= w.A_id != ego.id
        if getattr(w, "_multilevel", False):
            lv = w.elev(ego)
            if lv is not None:
                near &= ~(np.isfinite(w.A_lv) & (w.A_lv != lv))  # traffic on an overpass / underpass
            if getattr(w, "elevated", False):
                zv = w.deck_z(ego)
                if zv is not None:
                    near &= ~(np.isfinite(w.A_z) & (np.abs(w.A_z - zv) > 3.5))
        idx = np.nonzero(near)[0]
        if len(idx) == 0:
            return None, None, None
        ox, oy = w.A_x[idx], w.A_y[idx]
        d2 = (ox[:, None] - px[None, :]) ** 2 + (oy[:, None] - py[None, :]) ** 2
        j = np.argmin(d2, axis=1)
        lat = np.sqrt(d2[np.arange(len(idx)), j])
        hj = ph[j]
        rel = w.A_h[idx] - hj
        c = np.abs(np.cos(rel))
        sn = np.abs(np.sin(rel))
        ln_, wd_ = w.A_l[idx], w.A_w[idx]
        half_perp = sn * ln_ / 2 + c * wd_ / 2
        half_along = c * ln_ / 2 + sn * wd_ / 2
        hw = ego.width / 2 + half_perp + margin
        inside = lat < hw
        along0 = (ox - px[0]) * math.cos(ph[0]) + (oy - py[0]) * math.sin(ph[0])
        inside &= along0 > -half_along  # not things behind our front bumper
        arc = ps[j] - half_along
        vx, vy = w.A_vx[idx], w.A_vy[idx]
        sj, cj = np.sin(hj), np.cos(hj)
        v_perp = -vx * sj + vy * cj  # sideways to our path (+left)
        y = -(ox - px[j]) * sj + (oy - py[j]) * cj
        crosser = ((c < 0.7) | w.A_ped[idx]) & (np.abs(v_perp) > 0.4)
        v0 = max(float(ego.v), 0.0)
        am = max(prof["amax"], 0.5)

        def t_first(g):  # soonest our front bumper can be g metres further on
            return (-v0 + math.sqrt(v0 * v0 + 2.0 * am * max(g, 0.0))) / am

        best_gap, best_v, best_obj = None, None, None
        for k in np.nonzero(inside)[0]:
            g = max(float(arc[k]), 0.0)
            if crosser[k]:
                t_out = (hw[k] - y[k] * (1.0 if v_perp[k] > 0 else -1.0)) / abs(float(v_perp[k]))
                if t_out + 0.7 < t_first(g):
                    continue  # it will be out of our way before we can possibly be there
            if best_gap is None or g < best_gap:
                best_gap, best_v, best_obj = g, max(float(w.A_v[idx[k]] * math.cos(rel[k])), 0.0), w.objs[idx[k]]
        cand = np.nonzero(crosser & ~inside)[0]
        if len(cand):
            first, last = {}, {}
            for tt in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                qx = ox[cand] + vx[cand] * tt
                qy = oy[cand] + vy[cand] * tt
                dd2 = (qx[:, None] - px[None, :]) ** 2 + (qy[:, None] - py[None, :]) ** 2
                jj = np.argmin(dd2, axis=1)
                ll = np.sqrt(dd2[np.arange(len(cand)), jj])
                for m in np.nonzero(ll < hw[cand])[0]:
                    kk = int(cand[m])
                    if kk not in first:
                        first[kk] = (tt, max(float(ps[jj[m]] - half_along[kk]), 0.0))
                    last[kk] = tt
            for kk, (t_in, g) in first.items():
                t_out = last[kk]
                if t_out < 3.0 and t_out + 0.7 < t_first(g):
                    continue  # across and gone before we can be there
                if t_out >= 3.0 and g > v0 * 3.0 + 12.0:
                    continue  # too far ahead to matter yet
                if (g + ego.length + 1.0) / max(v0, 0.1) < t_in - 0.7:
                    continue  # we are past before it gets there
                if best_gap is None or g < best_gap:
                    best_gap, best_v, best_obj = g, 0.0, w.objs[idx[kk]]
        return best_gap, best_v, best_obj
