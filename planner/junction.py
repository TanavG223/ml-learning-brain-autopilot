"""Gap acceptance where we have to give way: stop signs, yield signs, lefts across oncoming traffic.

One mechanism for all of them, built on three things the cameras give us:

* **who is coming** — position and speed of the vehicles we can see on the roads that cross or join our
  turn path, their indicators, and how long we have watched them stand still;
* **what we cannot see** — the stretch of each conflicting approach the cameras cover (range, field of
  view, vehicles in the way). Road beyond it is unknown, not empty: a phantom car is assumed right at the
  edge of it, driving at the limit;
* **what we would do** — when our own body enters and leaves each shared patch if we go now (from the
  acceleration and corner speed this drive actually allows, not a fixed guess).

We go when nobody we can see has to change what they are doing. While we wait we edge forward to the
last point clear of every crossing path: we see further from there and everyone can see what we want.
The longer we wait there, the smaller the gap we take — but never one that needs more than gentle
braking from a car we can see, and never one a car cannot stop for.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from brain.sight import inferred_signal, visible_extent

RESPONSE_S = 1.0     # an attentive driver's response time before they start slowing for us
STOP_B = 3.5         # ordinary firm braking every driver has available (m/s²)


@dataclass
class Gap:
    go: bool
    why: str = ""        # what we are waiting for, in words
    obj: object = None   # the vehicle we are waiting for (None: unseen road)
    unseen: bool = False
    hold: float = 0.0    # how far our front bumper may still travel while we wait (m)


def travel_times(v0, amax, ps, vcap, v_top, lag=0.0, dt=0.1, t_max=18.0):
    """(distance (n,), time (n,)) of pulling away now: accelerate at amax, never faster than the corner
    speed along the path or v_top. `lag` = dead time before the car moves (brake release from standstill)."""
    n = int(t_max / dt)
    D = np.empty(n + 1)
    T = np.empty(n + 1)
    v, x, t = max(v0, 0.0), 0.0, 0.0
    D[0], T[0] = 0.0, 0.0
    for i in range(1, n + 1):
        t += dt
        if t > lag:
            cap = v_top if vcap is None else min(v_top, max(float(np.interp(x, ps, vcap)), 2.0))
            v = min(v + amax * dt, cap) if v < cap else max(cap, v - 2.0 * dt)
            x += v * dt
        D[i], T[i] = x, t
    return D, T


def time_at(DT, d):
    D, T = DT
    if d <= 0.0:
        return 0.0
    if d >= D[-1]:
        return float(T[-1]) + (d - float(D[-1])) / 2.0
    return float(np.interp(d, D, T))


def needed_decel(d, v, t_free):
    """Deceleration a car `d` m from the shared patch at speed v needs so that it gets there no sooner
    than t_free (after responding for RESPONSE_S). 0 = it need not do anything."""
    if v <= 0.1 or d / v >= t_free:
        return 0.0
    tau = t_free - RESPONSE_S
    rem = d - v * RESPONSE_S
    if tau <= 0.2 or rem <= 0.5:
        return 99.0
    b = 2.0 * (v * tau - rem) / (tau * tau)
    if b * tau > v:  # it would have to stop before the patch instead
        b = v * v / (2.0 * rem)
    return max(b, 0.0)


def can_stop(d, v):
    """Could it stop short of the patch with ordinary firm braking if it had to?"""
    rem = d - v * RESPONSE_S - 2.0
    return rem > 0.0 and v * v / (2.0 * rem) <= STOP_B


def _signalled_elsewhere(v, lane, conn, lanes):
    """Its indicator says it is taking another way out of its lane than the one that meets our path."""
    bl = getattr(v, "blinker", None)
    if bl not in ("left", "right") or len(lane.successors) < 2:
        return False
    mv = getattr(conn, "movement", None)
    if mv == bl:
        return False
    return any(getattr(lanes[q], "movement", None) == bl for q in lane.successors if q in lanes)


def judge(world, ego, conn, at, confs, DT, model, waited, my_stop_t=None, own=None, vis_m=None,
          cache=None, line_dist=0.0, yield_all=False):
    """Is it our turn to drive the turn path `conn` (its start is `at` m ahead along our path)?
    confs: [(s0, s1, other turn path id, s on the other)] — the patches our path shares with others.
    DT: travel_times() of pulling away now. model: AgentModel (stand-still timers). waited: seconds we have
    been holding here. my_stop_t: when we made our stop (all-way stop order). own: (our signal movement,
    its observed colour) when the junction is signalised. yield_all: every path in confs has the right of
    way over us (a permissive left at a signal), whatever the sign priorities say."""
    lanes = world.map.lanes
    occ = world._occ
    t = world.t
    L = ego.length
    z0 = at + min(c[0] for c in confs)
    hold = max(z0 - L / 2 - 1.0, line_dist, 0.0)
    if z0 < L / 2 - 1.0:
        return Gap(True)  # nose already in the shared space: never stop there, clear it
    margin = max(1.0, 2.0 - waited / 20.0)           # spare time we want on top (shrinks while we wait)
    b_ok = min(2.0, max(0.0, 0.15 * (waited - 4.0)))  # braking we may ask of a car we can see
    b_ph = 2.5 + 0.2 * max(waited - 3.0, 0.0)         # ... of one that is only assumed
    my_pri = getattr(conn, "pri", 2)
    cache = {} if cache is None else cache
    worst = None

    def block(why, obj=None, unseen=False, rank=0.0):
        nonlocal worst
        if worst is None or rank < worst[0]:
            worst = (rank, Gap(False, why, obj, unseen, hold))

    for s0, s1, cid, sc in confs:
        c = lanes.get(cid)
        if c is None:
            continue
        t_in = time_at(DT, at + s0 - L / 2 - 0.5)
        t_out = time_at(DT, at + s1 + L / 2 + 1.0)
        c_pri = my_pri + 1 if yield_all else getattr(c, "pri", 2)
        col = None
        if getattr(c, "signal", None) is not None and own is not None:
            col = inferred_signal(c, own[0], own[1])
        # ---- vehicles already on the crossing path, short of the shared patch
        for so, v in occ.get(cid, ()):
            if v is ego or so - v.length / 2 > sc + 2.5:
                continue  # through it already
            d = sc - so - v.length / 2
            if v.v < 0.3 and model.still_for(v.id, t) > 3.0 and d > 3.0:
                continue  # standing well short of our path for a while: waiting for something else
            if v.v > 0.5 and (d + v.length + 2.0) / v.v < t_in - 0.5:
                continue  # gone before we get there
            block(f"{v.kind} #{v.id} in the junction", v, rank=max(d, 0.0) / max(v.v, 1.0))
        both_stop = getattr(c, "control", None) == "stop" and getattr(conn, "control", None) == "stop"
        if c_pri <= my_pri:
            # they give way to us (or we are equals: at stop signs whoever stopped first goes first, as we
            # watched it happen) — unless one of them plainly is not stopping
            for pid in c.predecessors:
                p = lanes.get(pid)
                if p is None:
                    continue
                for so, v in occ.get(pid, ()):
                    d_line = p.length - so - v.length / 2
                    if v is ego or d_line > 40.0:
                        continue
                    still = model.still_for(v.id, t)
                    if c_pri == my_pri and both_stop and d_line < 6.0 and 0.0 < still < 12.0 \
                            and my_stop_t is not None and (t - still, v.id) < (my_stop_t, ego.id):
                        block(f"{v.kind} #{v.id} was at its stop sign first", v, rank=0.0)
                    elif (getattr(c, "control", None) is not None and v.v > 4.0
                          and v.v * v.v / (2.0 * max(d_line, 0.5)) > 4.5 and float(getattr(v, "a", 0.0)) > -1.5):
                        block(f"{v.kind} #{v.id} is not slowing for its sign", v, rank=(d_line + sc) / v.v)
            continue
        if col in ("R", "Y") and c_pri >= my_pri:
            # held by their light (inferred from ours): only one that cannot stop for it still counts
            held = True
        else:
            held = False
        # ---- vehicles on the approaches, walked upstream as far as it matters
        v_lim = max(float(c.speed_limit), 4.0)
        look = min(160.0, v_lim * 1.15 * (t_out + margin + 1.0) + 20.0)
        seenp = set()
        frontier = [(pid, sc) for pid in c.predecessors]
        depth = 0
        while frontier and depth < 6:
            nxt = []
            for pid, base in frontier:
                if pid in seenp or pid not in lanes:
                    continue
                seenp.add(pid)
                p = lanes[pid]
                v_lim = max(v_lim, float(p.speed_limit))
                for so, v in occ.get(pid, ()):
                    if v is ego:
                        continue
                    d_line = p.length - so - v.length / 2 + (base - sc)
                    d = p.length - so - v.length / 2 + base
                    if d > look or d < -2.0:
                        continue
                    if depth == 0 and _signalled_elsewhere(v, p, c, lanes):
                        continue
                    still = model.still_for(v.id, t)
                    if still > 4.0:
                        continue  # standing for a while: held up, not coming
                    if v.v < 1.0 and d_line > 6.0:
                        continue  # queued back from the junction
                    if held:
                        b_stop = v.v * v.v / (2.0 * max(d_line, 0.5))
                        if not (v.v > 3.0 and b_stop > 3.5 and float(getattr(v, "a", 0.0)) > -0.4 * b_stop):
                            continue  # it is stopping (or can easily) for its red
                    vv = max(v.v, 1.0)
                    if v.v > 0.5 and (d + v.length + 2.0) / vv < t_in - 0.5:
                        continue  # past before we get there
                    if d / vv > t_out + margin:
                        continue  # arrives after we are gone, with time to spare
                    need = needed_decel(d, vv, t_out + 0.5)
                    if need <= b_ok and can_stop(d, vv):
                        continue  # (after a long wait) it only has to ease off a little, and it sees us
                    block(f"{v.kind} #{v.id}", v, rank=d / vv)
                if p.length + base < look:
                    nxt += [(q, base + p.length) for q in p.predecessors]
            frontier = nxt
            depth += 1
        # ---- the part of that approach no camera covers
        if held:
            continue
        need_dist = v_lim * (t_out + margin)
        key = (tuple(c.predecessors), round(sc, 0))
        ext = cache.get(key)
        if ext is None:
            ext = cache[key] = visible_extent(world, ego, cid, sc, max_dist=min(160.0, need_dist + 8.0),
                                              vis_m=vis_m)
        extent, v_edge, covered = ext
        if covered or extent >= need_dist:
            continue
        vp = max(v_edge, v_lim)
        if needed_decel(extent, vp, t_out + 0.5) <= b_ph:
            continue  # a car appearing there would see us and have room to ease off
        block(f"cannot see far enough up {c.road or 'the road'} ({extent:.0f} m of {need_dist:.0f} m)",
              None, True, rank=extent / vp + 50.0)
    if worst is None:
        return Gap(True)
    return worst[1]
