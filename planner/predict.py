"""Behaviour prediction for nearby agents (rule-aware, multi-hypothesis).

Phase-0 predictor: hand-written, map-based. Uses only things a real car could observe
(positions, velocities, accelerations, lane geometry, signal states). It is the slot a learned
prediction model will drop into later.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

from brain2 import beliefs as _bel
import numpy as np

from brain.geometry import smoothstep5
from brain.sight import inferred_signal, observed_signal, walk_inferred
from brain.tracks import Actor, Ped, Vehicle

K = 25  # steps
DT = 0.2
TIMES = DT * np.arange(1, K + 1)
NC = 6  # max circles per agent


@dataclass
class Hyp:
    obj: object
    kind: str  # car/truck/bus/bike/ped
    label: str  # lane / cv / cross / runner
    x: np.ndarray  # (K,)
    y: np.ndarray
    h: np.ndarray
    valid: np.ndarray  # (K,) bool
    behind_aligned: bool = False
    risk_note: str = ""
    prob: float = 1.0  # mode probability (learned hypotheses); rule hypotheses are treated as certain


def circles_for(length, width):
    n = int(min(NC, max(1, round(length / max(width, 0.6)))))
    seg = length / n
    offs = -length / 2 + seg * (np.arange(n) + 0.5)
    r = math.hypot(seg / 2, width / 2)
    return offs, r


def _lateral_profile(world, veh: Vehicle):
    """Predicted lateral offset (+right, w.r.t. the lane the car is physically in) over the horizon,
    from what we *see*: its offset and sideways drift. A car drifting towards a neighbouring lane is
    predicted to settle in that lane's centre; one holding its line keeps its offset. No access to
    the driver's intent.

    Returns the possibilities, each an array over the horizon. Holding its line: one. Moving over:
    two — at the pace it is drifting now, and the way a vehicle that has just begun really moves over
    (slowly at first and quicker as it gets going: how fast a car can move sideways grows with how fast
    it is rolling, so one pulling out of a standing queue is in the next lane much sooner than its
    first half-metre suggests). The last one is the steady one."""
    d0, dd = float(veh.d), float(veh.d_dot)
    if abs(dd) < 0.25:
        return [np.full(K, d0)]
    lanes = world.map.lanes
    cent = [0.0]
    if veh.lane.left:
        cent.append(-(veh.lane.width + lanes[veh.lane.left].width) / 2)
    if veh.lane.right:
        cent.append((veh.lane.width + lanes[veh.lane.right].width) / 2)
    p = d0 + dd * 2.0
    tgt = min(cent, key=lambda c: abs(c - p))
    if tgt == d0:
        return [np.full(K, d0)]
    sgn, room = math.copysign(1.0, tgt - d0), abs(tgt - d0)
    steady = d0 + sgn * np.minimum(max(abs(dd), 0.5) * TIMES, room)
    if tgt == 0.0:
        return [steady]  # only settling back into the middle of its own lane
    vt = max(float(veh.v), 0.0) + max(float(getattr(veh, "a", 0.0)), 0.0) * TIMES  # it may keep speeding up
    rate = np.minimum(abs(dd) + 0.8 * TIMES, np.maximum(0.5 * vt, abs(dd)))  # (0.5·v: as far as wheels turn)
    quick = d0 + sgn * np.minimum(np.cumsum(np.minimum(rate, 2.5)) * DT, room)
    return [quick, steady]


def _nose_first(h, d, s_along):
    """A body points the way it is moving: while it moves over, its nose is ahead of its middle into the
    lane it is taking (by a metre for a car turned 25°). Headings along a path `h`, given the lateral
    offsets `d` (+right) and the distances along the path at each step."""
    rate = np.gradient(d, DT)
    if not rate.any():
        return h
    v = np.maximum(np.gradient(s_along, DT), 1.0)
    return h - np.arctan2(rate, v)


def _vehicle_branches(world, veh: Vehicle, reach: float):
    lanes = world.map.lanes
    left = veh.lane.length - veh.s
    if left > reach or not veh.lane.successors:
        return [[]]  # stays in this lane within the horizon (its route is not observable)
    out = []
    for s1 in veh.lane.successors[:3]:
        nxt = lanes[s1].successors
        out.append([s1] + ([nxt[0]] if nxt else []))
    return out


def rear_threat(o, ego, along: float) -> bool:
    """A follower in our lane is normally trusted to keep its distance. Not when what we can *see*
    says otherwise: it is closing so fast that stopping behind us would take harder braking than
    drivers normally use, and it is not braking. Purely from observed gap, speeds and deceleration."""
    v_o = math.hypot(getattr(o, "vx", 0.0), getattr(o, "vy", 0.0)) or o.v
    dv = v_o - ego.v
    if dv < 1.5:
        return False
    gap = max(0.3, -along - (getattr(o, "length", 4.5) + ego.length) / 2)
    a_req = dv * dv / (2.0 * gap)  # deceleration it needs (relative to us) to not hit us
    a_o = getattr(o, "a", 0.0)
    if a_o < -1.5:  # it is braking: only a threat if even that cannot stop it in time
        return a_req > 6.0
    # not (yet) braking: an attentive driver reacts within ~0.8 s and then brakes at up to ~4 m/s².
    # Only if even that would not stop it short of us is it a threat (a follower that simply has not
    # reacted yet to *our* braking is normal traffic, not a threat).
    gap_after = gap - dv * 0.8
    if gap_after <= 0.5:
        return True
    return dv * dv / (2.0 * gap_after) > 4.0


STEP_OFF_S = 0.4  # the moment someone standing at the kerb needs before they are walking
STEP_OFF_V = 1.5  # ... and the pace they cross at


def car_is_first(o, ux, uy, L, ego, path) -> bool:
    """Someone standing at the kerb may step off — in front of a car that is still coming. They do not
    walk into the side of one that is already passing. True when our front bumper, at the speed we are
    doing now, is across their line before they could be in our way: it is there already, or gets there
    first. They wait the moment it takes us to pass, and what they do then is behind us. (Braking for
    them at that point is the one way to make it worse: it leaves the car standing across their crossing.)
    Anyone who could be in the road ahead of us first is still ours to stop for.

    `path` = (x, y, distance from our centre) of the line we are driving; (ux, uy), L = their crossing."""
    px, py, ps = path
    if len(px) == 0:
        return False
    # ... and the rear half of the car, plus what the safety check reaches behind it: crossing behind us
    # is not in our way either (we only drive forwards)
    back = np.arange(-4.0, 0.0, 1.0)
    ch, sh = math.cos(ego.h), math.sin(ego.h)
    px = np.concatenate((ego.x + back * ch, px))
    py = np.concatenate((ego.y + back * sh, py))
    ps = np.concatenate((back, ps))
    # how near our line counts as in our way: what the collision check itself would flag (see pack())
    reach = math.hypot(ego.length / 8.0, ego.width / 2.0) + circles_for(o.length, o.width)[1] + 0.42
    d = np.arange(0.0, min(L, STEP_OFF_V * (TIMES[-1] - STEP_OFF_S)) + 0.25, 0.25)
    qx, qy = o.x + ux * d, o.y + uy * d
    d2 = (qx[:, None] - px[None, :]) ** 2 + (qy[:, None] - py[None, :]) ** 2
    j = d2.argmin(axis=1)
    near = d2[np.arange(len(d)), j] < reach * reach
    if not near.any():
        return False  # their crossing does not come near our line within the horizon
    i = int(near.argmax())
    t_in = STEP_OFF_S + float(d[i]) / STEP_OFF_V
    return float(ps[j[i]]) <= ego.length / 2 + max(ego.v, 0.0) * t_in


def predict(world, ego, radius=75.0, model=None, own=None, vis_m=None, path=None):
    hyps: list[Hyp] = []
    lanes = world.map.lanes
    ex, ey, eh = ego.x, ego.y, ego.h
    ch, sh = math.cos(eh), math.sin(eh)
    for o in world.objs:
        if o is ego or getattr(o, "dead", False):
            continue
        dx, dy = o.x - ex, o.y - ey
        if dx * dx + dy * dy > radius * radius:
            continue
        along = dx * ch + dy * sh
        dh = abs((o.h - eh + math.pi) % (2 * math.pi) - math.pi)
        lat_off = -dx * sh + dy * ch
        # agents behind us *in our lane* are responsible for keeping their distance; ones beside/behind
        # in the next lane are not exempt (they may drift or merge into us)
        behind_aligned = (along < -ego.length / 2 and dh < 0.6 and abs(lat_off) < 1.6
                          and not isinstance(o, Ped))
        if behind_aligned and rear_threat(o, ego, along):
            behind_aligned = False  # it is not going to stop for us: our problem too
        if isinstance(o, Actor):
            # unknown / rule-breaking agent: no lane assumptions. Constant velocity and constant
            # turn rate (CTRV) hypotheses over the whole horizon.
            kind = "ped" if o.kind in ("ped", "child") else ("bike" if o.kind == "bike" else "car")
            spd = math.hypot(o.vx, o.vy) if (o.vx or o.vy) else o.v
            hd = math.atan2(o.vy, o.vx) if spd > 0.3 else o.h
            px = o.x + spd * math.cos(hd) * TIMES
            py = o.y + spd * math.sin(hd) * TIMES
            if kind == "ped":
                hyps.append(Hyp(o, kind, "cv", px, py, np.full(K, o.h), np.ones(K, bool), False,
                                "unpredictable agent"))
                if spd > 0.3:
                    # people who step into the road often speed up (hurry / run across): same
                    # direction, jogging pace, short horizon
                    fast = max(spd * 1.8, 2.5 if o.kind == "child" else 2.2)
                    hyps.append(Hyp(o, kind, "cv", o.x + fast * math.cos(hd) * TIMES,
                                    o.y + fast * math.sin(hd) * TIMES, np.full(K, o.h), TIMES <= 2.0,
                                    False, "may start running"))
                continue
            # (1) pure constant velocity, short horizon
            hyps.append(Hyp(o, kind, "cv", px, py, np.full(K, o.h), TIMES <= 1.6,
                            behind_aligned and dh < 0.6, "unpredictable agent"))
            # (2) road-aligned: keeps going along (or against) the nearest lane, sideways drift
            #     continues but stops after about one lane width
            ln, _ = world.map.nearest_lane(o.x, o.y)
            if ln is not None and spd > 0.5:
                _, _, lh = ln.poly.at(ln.poly.project(o.x, o.y)[0])
                lh = float(lh)
                rel = (hd - lh + math.pi) % (2 * math.pi) - math.pi
                if abs(rel) > math.pi / 2:
                    lh += math.pi  # moving against the lane
                    rel = (hd - lh + math.pi) % (2 * math.pi) - math.pi
                v_lon = spd * math.cos(rel)
                v_lat = spd * math.sin(rel)  # +left of lh
                cap = ln.width
                lat = np.clip(v_lat * TIMES, -cap, cap)
                ux, uy = math.cos(lh), math.sin(lh)
                qx = o.x + v_lon * TIMES * ux - lat * uy
                qy = o.y + v_lon * TIMES * uy + lat * ux
                hyps.append(Hyp(o, kind, "road", qx, qy, np.full(K, lh), np.ones(K, bool),
                                behind_aligned and dh < 0.6, "unpredictable agent"))
            if abs(o.yaw_rate) > 0.03 and spd > 1.0:
                hh = hd + o.yaw_rate * TIMES
                hx = o.x + np.cumsum(spd * np.cos(hh) * DT)
                hy = o.y + np.cumsum(spd * np.sin(hh) * DT)
                hyps.append(Hyp(o, kind, "ctrv", hx, hy, o.h + o.yaw_rate * TIMES, TIMES <= 2.0,
                                False, "unpredictable agent"))
            continue
        if isinstance(o, Ped):
            vx, vy = o.vx, o.vy
            px = o.x + vx * TIMES
            py = o.y + vy * TIMES
            hh = np.full(K, o.h)
            hyps.append(Hyp(o, "ped", "cv", px, py, hh, np.ones(K, bool)))
            # a ped standing at a crosswalk corner while the walk light is on may start crossing
            if o.v < 0.2:
                for cw in world.map.crosswalks_near(o.x, o.y, 30.0):
                    for (ax, ay), (bx, by) in ((cw.a, cw.b), (cw.b, cw.a)):
                        if (o.x - ax) ** 2 + (o.y - ay) ** 2 < 2.5 ** 2:
                            # no signal (stop-sign / residential corner): they may step out any time
                            # with one: what our own light says about theirs (cannot tell: they may)
                            walk = walk_inferred(cw, *(own or (None, None)))
                            if walk != "DW":
                                L = math.hypot(bx - ax, by - ay)
                                ux, uy = (bx - ax) / L, (by - ay) / L
                                if path is not None and car_is_first(o, ux, uy, L, ego, path):
                                    continue  # we are across their line before they could be on it
                                tt = np.maximum(TIMES - STEP_OFF_S, 0.0)
                                d = np.minimum(STEP_OFF_V * tt, L)
                                hyps.append(Hyp(o, "ped", "cross", o.x + ux * d, o.y + uy * d,
                                                np.full(K, math.atan2(uy, ux)), np.ones(K, bool)))
            continue
        veh: Vehicle = o
        v = veh.v
        reach = v * K * DT + 15.0
        lat_profs = _lateral_profile(world, veh)
        path0 = None
        for branch in _vehicle_branches(world, veh, reach):
            ghost = SimpleNamespace(lane=veh.lane, s=veh.s, length=0.0, route=branch)
            px_, py_, ph_, ps_ = world.path_ahead(ghost, reach + 5.0, step=1.0, from_front=False)
            if path0 is None:
                path0 = (px_, py_, ph_, ps_)
            # rule-aware speed profile
            s_t = v * TIMES
            note = ""
            conn = lanes[branch[0]] if branch else None
            dist_end = veh.lane.length - veh.s - veh.length / 2
            go_profile = s_t
            stop_profile = None
            if conn is not None and conn.signal is not None and 0.0 < dist_end < reach:
                # their light: read off the head if it also faces us, else what ours implies about it
                col = observed_signal(world, conn, ego, vis_m) or inferred_signal(conn, *(own or (None, None)))
                if col in ("R", "Y", "FY", None):
                    b_req = v * v / (2 * max(dist_end, 0.1))
                    if col in ("R", "FY", None) or b_req < 3.5:
                        stop_at = max(dist_end - 0.5, 0.0)
                        b = max(b_req, 0.5)
                        tstop = v / b if b > 0 else 0.0
                        stop_profile = np.where(TIMES < tstop, v * TIMES - 0.5 * b * TIMES ** 2, stop_at)
                        compliant = b_req < 4.5 and (b_req < 1.2 or veh.a < -0.4 * b_req or v < 1.0)
                        if not compliant:
                            note = "may run red light"
                        if col == "FY" and v > 2.0:
                            note = "may turn across (flashing yellow arrow)"
                        if col is None:
                            note = "its light is not visible to us"  # plan for both: it stops, it goes
            profiles = []
            if stop_profile is not None:
                profiles.append(("lane", stop_profile))
                if note:
                    profiles.append(("runner", go_profile))
            else:
                profiles.append(("lane", go_profile))
            for label, prof in profiles:
                s_q = np.minimum(prof, ps_[-1] if len(ps_) else 0.0)
                x0 = np.interp(s_q, ps_, px_)
                y0 = np.interp(s_q, ps_, py_)
                h = np.interp(s_q, ps_, np.unwrap(ph_))
                for d in lat_profs:
                    hyps.append(Hyp(veh, veh.kind, label, x0 + d * np.sin(h), y0 - d * np.cos(h),
                                    _nose_first(h, d, s_q), np.ones(K, bool), behind_aligned,
                                    note if label == "runner" else ""))
        # constant-acceleration hypothesis, short horizon (catches unexpected manoeuvres)
        a = veh.a
        vt = np.maximum(v + a * TIMES, 0.0)
        tstop = -v / a if a < -1e-3 else 1e9
        dist = np.where(TIMES < tstop, v * TIMES + 0.5 * a * TIMES ** 2, v * tstop + 0.5 * a * tstop ** 2)
        dist = np.maximum(dist, 0.0)
        valid = TIMES <= 1.6
        if path0 is not None and len(path0[3]) > 1:
            # along the road it is on (a car on a curve follows the curve — a straight line would
            # "drift" into the next lane), with its *observed* sideways drift extrapolated as is
            px_, py_, ph_, ps_ = path0
            s_q = np.minimum(dist, ps_[-1])
            hh = np.interp(s_q, ps_, np.unwrap(ph_))
            d_lin = float(veh.d) + float(veh.d_dot) * TIMES
            cx = np.interp(s_q, ps_, px_) + d_lin * np.sin(hh)
            cy = np.interp(s_q, ps_, py_) - d_lin * np.cos(hh)
        else:
            hh = np.full(K, veh.h)
            cx, cy = veh.x + dist * math.cos(veh.h), veh.y + dist * math.sin(veh.h)
        hyps.append(Hyp(veh, veh.kind, "cv", cx, cy, hh, valid, behind_aligned))
        del vt
        tr = model.get(veh.id) if model is not None else None
        # ---- turn signal (visible intent): it may move over into the signalled lane soon. A blinker
        # that has been on for a long time without any move is probably forgotten — trust it less.
        bl = getattr(veh, "blinker", None)
        if bl in ("left", "right") and abs(float(veh.d_dot)) < 0.25:
            nb = veh.lane.left if bl == "left" else veh.lane.right
            dist_end = veh.lane.length - veh.s
            turn_ahead = dist_end < 45.0 and any(getattr(lanes[s1], "movement", None) == bl
                                                 for s1 in veh.lane.successors)
            stale = tr is not None and tr.blink_for > 8.0
            base = next((h for h in reversed(hyps) if h.obj is veh and h.label == "lane"), None)
            if nb and not turn_ahead and base is not None:
                sep = (veh.lane.width + lanes[nb].width) / 2
                tgt = -sep if bl == "left" else sep
                tau = np.clip((TIMES - 0.5) / 3.0, 0.0, 1.0)
                sm = tau * tau * tau * (10 - 15 * tau + 6 * tau * tau)
                dsh = (tgt - float(veh.d)) * sm  # on top of the base path's own offset
                hyps.append(Hyp(veh, veh.kind, "signal" if not stale else "wander",
                                base.x + dsh * np.sin(base.h), base.y - dsh * np.cos(base.h), base.h,
                                np.ones(K, bool), False, f"signalling {bl}",
                                prob=0.3 if stale else _bel.value("blinker_then_lc")))
        # ---- adapted to what we've *seen* this driver do (planner/agent_model.py)
        if tr is not None and tr.risk > 0.2:
            base = next((h for h in reversed(hyps) if h.obj is veh and h.label == "lane"), None)
            if base is not None and tr.lat_sigma > 0.25:
                # a weaver / drifter: it may wander this far sideways from its lane path
                ramp = np.minimum(TIMES / 1.5, 1.0) * min(tr.lat_sigma + 0.3, 2.0)
                for sgn in (-1.0, 1.0):
                    hyps.append(Hyp(veh, veh.kind, "wander", base.x + sgn * ramp * np.sin(base.h),
                                    base.y - sgn * ramp * np.cos(base.h), base.h, np.ones(K, bool),
                                    behind_aligned, "has been weaving", prob=float(tr.risk)))
            if tr.brake_prone > 0.3 and v > 3.0 and along > 0:
                # it has brake-checked / slammed the brakes for no reason before: it may do it again now
                b = 6.0
                tb = v / b
                dd = np.where(TIMES < tb, v * TIMES - 0.5 * b * TIMES ** 2, v * tb - 0.5 * b * tb ** 2)
                hyps.append(Hyp(veh, veh.kind, "brakecheck", veh.x + dd * math.cos(veh.h),
                                veh.y + dd * math.sin(veh.h), np.full(K, veh.h), np.ones(K, bool), False,
                                "has braked hard for no reason",
                                # what the 2nd brain has learned about repeat brake-checkers can only add caution
                                prob=float(max(tr.brake_prone,
                                               1.0 - (1.0 - _bel.value("hardbrake_repeat")) ** max(tr.hard_brakes, 1.0)))))
    _learned_hyps(world, ego, hyps, radius)
    return hyps


def _learned_hyps(world, ego, hyps, radius):
    """Add modes from the data-trained predictor (learn/predictor.py, trained on Argoverse 2 / NGSIM /
    TGSIM) as extra hypotheses. It knows how real drivers and pedestrians move but nothing about the
    map or signals, so the rule-aware hypotheses above stay; these only add possibilities. Limited
    to ≤ 3 s and to speeds the model has data for (< 22 m/s)."""
    pred = getattr(world, "learned", None)
    hist = getattr(world, "hist", None)
    if pred is None or hist is None:
        return
    seen, objs, behind = set(), [], {}
    for hp in hyps:
        o = hp.obj
        if o.id in seen:
            continue
        seen.add(o.id)
        if o.v < 0.5 or o.v > 22.0 or getattr(o, "kind", "") == "debris":
            continue
        if "erratic" in getattr(o, "flags", ()):
            continue  # wrong-way / swerving drivers are outside the training data: rules + CV only
        if (o.x - ego.x) ** 2 + (o.y - ego.y) ** 2 > min(radius, 60.0) ** 2:
            continue
        objs.append(o)
        behind[o.id] = hp.behind_aligned
    if not objs:
        return
    H, V = hist.get([o.id for o in objs], world.t)
    ok = V.sum(1) >= 5  # need ≥ 0.5 s of history
    if not ok.any():
        return
    objs = [o for o, k in zip(objs, ok) if k]
    H, V = H[ok], V[ok]
    kinds = ["ped" if isinstance(o, Ped) or getattr(o, "kind", "") in ("ped", "child") else o.kind for o in objs]
    heads = np.array([o.h for o in objs])
    EH, EV = hist.get([ego.id], world.t)
    fut, probs = pred.predict(H, V, kinds, heads, context_xy=EH, context_valid=EV, context_kinds=["car"])
    from learn.predictor import headings_from_xy
    hh = headings_from_xy(fut, H[:, -1], heads)
    valid = TIMES <= 3.0
    for i, o in enumerate(objs):
        kind = "ped" if kinds[i] in ("ped", "child") else kinds[i]
        for m in np.argsort(-probs[i])[:3]:
            if probs[i, m] < 0.15:
                break
            hyps.append(Hyp(o, kind, "learned", fut[i, m, :, 0], fut[i, m, :, 1], hh[i, m], valid,
                            behind[o.id], "learned from real traffic", float(probs[i, m])))


def pack(hyps: list[Hyp]):
    """Pack hypotheses into arrays for vectorised collision checking."""
    H = len(hyps)
    HX = np.zeros((H, K, NC))
    HY = np.zeros((H, K, NC))
    M = np.zeros((H, K, NC), bool)
    R = np.zeros(H)
    m0 = np.zeros(H)
    m1 = np.zeros(H)
    exempt = np.zeros(H, bool)
    for i, hp in enumerate(hyps):
        o = hp.obj
        offs, r = circles_for(o.length, o.width)
        n = len(offs)
        c = np.cos(hp.h)[:, None]
        s = np.sin(hp.h)[:, None]
        HX[i, :, :n] = hp.x[:, None] + offs[None, :] * c
        HY[i, :, :n] = hp.y[:, None] + offs[None, :] * s
        M[i, :, :n] = hp.valid[:, None]
        R[i] = r
        if hp.kind == "ped":
            m0[i], m1[i] = 0.3, 0.12
        elif hp.kind == "bike":
            m0[i], m1[i] = 0.15, 0.05
        else:
            m0[i], m1[i] = 0.1, 0.06
        exempt[i] = hp.behind_aligned
    return HX, HY, M, R, m0, m1, exempt
