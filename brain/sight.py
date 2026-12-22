"""What the car's four cameras could see, worked out by the brain from its own picture of the world
(brain/world.py): how far along a road the cameras cover (road beyond is unknown, not empty), whether a
point is in view, what a signal head shows, and what our own head implies for the other movements of a
junction and for the people's walk signals. Only the map, our own pose, the camera mounts and the road
users in view (the only things that can hide anything) go in."""
from __future__ import annotations

import math

import numpy as np

from .cameras import rig as _cam_rig

VEH_W, VEH_PX = 1.8, 20.0      # a car must span this many pixels to be detected (same model as the rig)
LAMP_W, LAMP_PX = 0.30, 5.0    # a lit signal lamp is readable from much further than a car's outline
_RIG = None


def _rig():
    global _RIG
    if _RIG is None:
        _RIG = _cam_rig()
    return _RIG


def _occluders(world, ego):
    """Boxes (x, y, cos, sin, half length, half width) of the vehicles in view: they hide what is behind."""
    out = []
    for src in (getattr(world, "vehicles", {}), getattr(world, "actors", {})):
        for o in src.values():
            if o is ego or getattr(o, "dead", False):
                continue
            if getattr(o, "kind", "car") in ("ped", "child", "debris", "animal", "bike"):
                continue
            if (o.x - ego.x) ** 2 + (o.y - ego.y) ** 2 > 120.0 ** 2:
                continue
            out.append((o.x, o.y, math.cos(o.h), math.sin(o.h), o.length / 2, o.width / 2))
    return np.array(out, float).reshape(-1, 6)


def _los_blocked(cx, cy, P, B):
    """Is the segment camera → P[i] cut by any box B (slab test in each box frame)? (N,) bool."""
    if not len(B) or not len(P):
        return np.zeros(len(P), bool)
    ox, oy, oc, os_, hl, hw = (B[:, k][:, None] for k in range(6))
    ax = (cx - ox) * oc + (cy - oy) * os_          # camera in each box frame, (M, 1)
    ay = -(cx - ox) * os_ + (cy - oy) * oc
    ex, ey = P[None, :, 0] - ox, P[None, :, 1] - oy
    bx = ex * oc + ey * os_                        # target in each box frame, (M, N)
    by = -ex * os_ + ey * oc
    dx, dy = bx - ax, by - ay
    t0 = np.zeros_like(bx)
    t1 = np.ones_like(bx)
    with np.errstate(divide="ignore", invalid="ignore"):
        for p, q in ((-dx, ax + hl), (dx, hl - ax), (-dy, ay + hw), (dy, hw - ay)):
            r = q / p
            par = np.abs(p) < 1e-12
            t1 = np.where(par & (q < 0), -1.0, t1)
            t0 = np.where((p < 0) & ~par, np.maximum(t0, r), t0)
            t1 = np.where((p > 0) & ~par, np.minimum(t1, r), t1)
    hit = (t0 < t1) & (t1 > 0.0) & (t0 < 0.97)     # must cut the ray before it reaches the target
    return hit.any(axis=0)


def points_visible(world, ego, P, vis_m=None, width=VEH_W, min_px=VEH_PX, occluders=None):
    """Could the rig detect an object of this size standing at each point P[i]? (N,) bool."""
    P = np.asarray(P, float).reshape(-1, 2)
    ok = np.zeros(len(P), bool)
    if not len(P):
        return ok
    B = _occluders(world, ego) if occluders is None else occluders
    ce, se = math.cos(ego.h), math.sin(ego.h)
    for _, mx, my, yaw, half, rpp in _rig():
        cx = ego.x + mx * ce - my * se
        cy = ego.y + mx * se + my * ce
        dx, dy = P[:, 0] - cx, P[:, 1] - cy
        dist = np.hypot(dx, dy)
        bearing = (np.arctan2(dy, dx) - (ego.h + yaw) + np.pi) % (2 * np.pi) - np.pi
        rng = width / (min_px * rpp)
        if vis_m is not None:
            rng = min(rng, 1.1 * vis_m)
        cand = (np.abs(bearing) <= half) & (dist <= rng) & ~ok
        if cand.any():
            idx = np.nonzero(cand)[0]
            ok[idx[~_los_blocked(cx, cy, P[idx], B)]] = True
    return ok


def upstream_points(world, lane_id, s_from, max_dist, step=4.0, max_branches=6):
    """Road that leads *to* arc length s_from of a lane, walked backwards through its predecessors.
    Returns a list of branches, each (dist (n,), xy (n, 2), speed limit (n,), lane ids [n]) with dist
    increasing away from the start point; side branches are followed up to max_branches."""
    lanes = world.map.lanes
    out = []
    stack = [(lane_id, float(s_from), 0.0, [], [], [], [])]
    while stack and len(out) < max_branches:
        lid, s_end, d0, D, X, V, I = stack.pop()
        while True:
            ln = lanes[lid]
            n = max(1, int(s_end / step))
            ss = s_end - np.linspace(0.0, s_end, n + 1)[:-1] if s_end > 0 else np.zeros(0)
            if len(ss):
                x, y, _ = ln.poly.at(ss)
                dd = d0 + (s_end - ss)
                keep = dd <= max_dist
                D.append(dd[keep])
                X.append(np.stack([np.atleast_1d(x), np.atleast_1d(y)], 1)[keep])
                V.append(np.full(int(keep.sum()), ln.speed_limit))
                I.extend([lid] * int(keep.sum()))
            d0 += s_end
            preds = [p for p in ln.predecessors if p in lanes]
            if d0 >= max_dist or not preds:
                break
            for p in preds[1:]:
                stack.append((p, lanes[p].length, d0, list(D), list(X), list(V), list(I)))
            lid = preds[0]
            s_end = lanes[lid].length
        if D:
            out.append((np.concatenate(D), np.concatenate(X), np.concatenate(V), I))
    return out


def visible_extent(world, ego, lane_id, s_from, max_dist=160.0, vis_m=None, step=4.0, occluders=None):
    """Metres of road leading to (lane, s_from) that the cameras cover without a gap, starting at that
    point: (extent, speed limit at the edge, fully_covered). A car further upstream than `extent` cannot
    be seen — its absence from the view says nothing. Branching approaches: the shortest covered one."""
    best = (max_dist, 0.0, True)
    B = _occluders(world, ego) if occluders is None else occluders
    for D, X, V, _ in upstream_points(world, lane_id, s_from, max_dist, step):
        if not len(D):
            continue
        vis = points_visible(world, ego, X, vis_m, occluders=B)
        # the first few metres next to the conflict point are where we are heading / looking: a hole right
        # there is our own body or the junction box, not hidden road
        bad = np.nonzero(~vis & (D > 6.0))[0]
        if len(bad):
            k = int(bad[0])
            ext = float(D[k - 1]) if k > 0 else 0.0
            if ext < best[0]:
                best = (ext, float(V[k]), False)
        # (a branch that simply ends — map edge, dead end — hides nothing: no car can come from beyond it)
    return best


LAMP_W, LAMP_PX = 0.30, 5.0    # (also above) a lit lamp is readable from much further than a car


def observed_signal(world, conn, ego, vis_m=None):
    """Colour ("G" / "Y" / "R" / "FY") of the head for movement `conn` if the front camera can read it right
    now, else None. The frame lists every head the front camera has in view with its distance; how far a
    lamp can be read in this weather is the brain's own estimate (vis_m)."""
    if getattr(conn, "signal", None) is None:
        return "G"
    got = world.lamps.get(conn.id)
    if got is None:
        return None
    col, dist = got
    rpp = _rig()[0][5]
    rng = LAMP_W / (LAMP_PX * rpp)
    if vis_m is not None:
        rng = min(rng, 1.15 * vis_m)
    if dist > rng:
        return None
    return col


YELLOW_MIN_S = 3.0  # the shortest yellow US rules allow (MUTCD 4F.17): all a driver can count on


def inferred_signal(conn, own_conn, own_col):
    """What our own head (`own_col` for movement `own_conn`) implies for another movement `conn`.
    Same junction only; None = cannot tell (plan for both)."""
    if getattr(conn, "signal", None) is None:
        return "G"
    if own_conn is None or own_col is None or own_conn.signal != conn.signal:
        return None
    a, b = own_conn.phase or "", conn.phase or ""
    if a == b:
        return own_col
    base_a = a[:-5] if a.endswith("_left") else a
    base_b = b[:-5] if b.endswith("_left") else b
    if base_a != base_b:
        # a crossing street: it is held on red whenever we are shown green, yellow or a flashing arrow
        return "R" if own_col in ("G", "Y", "FY") else None
    # same street, other movement (through vs. its left arrow)
    if a.endswith("_left"):
        if own_col == "FY":
            return "G"       # our arrow flashes while the through movement beside us runs
        if own_col == "G":
            return "R"       # protected arrow: the through movement waits
        return None
    if own_col == "G":
        return "FY"          # their arrow is permissive (or red) while we run: they must yield
    return None


def walk_inferred(cw, own_conn, own_col):
    """Pedestrian head of crosswalk `cw`, inferred from our own vehicle head: "DW", "WALK" (walk or
    flashing don't-walk: people may be stepping off) or None (cannot tell). Unsignalised: "WALK"."""
    if getattr(cw, "signal", None) is None:
        return "WALK"
    if own_conn is None or own_col is None or own_conn.signal != cw.signal:
        return None
    a = own_conn.phase or ""
    base = a[:-5] if a.endswith("_left") else a
    if base == cw.walk_group:
        # people walking alongside our street get WALK only while its through movement runs
        if a.endswith("_left"):
            return "WALK" if own_col == "FY" else "DW"
        return "WALK" if own_col == "G" else "DW"
    # people crossing our street: held while we are shown anything but red; on our red, unknown
    return "DW" if own_col in ("G", "Y", "FY") else None
