"""Whole-map audit: checks everything the browser draws and the simulation uses, before anything is simulated.

Runs over every lane, junction, crossing, sidewalk and kerb point of a map and reports what would look or behave
wrong, then draws a top-down picture of each worst spot (runs/map_audit/*.png) so a person can see it:

  lanes        no_road / wrong_height / sheet / mark_floating (eval.render_audit), lane_overlap (two unlinked
               lanes on the same pavement), kink (freeway connector tighter than a 15 m radius)
  crossings    cw_overlap (two crossings on top of each other), cw_through_road (a crossing cuts across a
               lane mid-run, not at its end), cw_freeway, cw_off_pavement (zebra painted over grass)
  peds         ped_node_off (a kerb point with no pavement under it), walk_off (a sidewalk / corner path
               leaves the pavement), walk_on_road (a sidewalk / corner path runs inside a driving lane)
  surfaces     slab (a junction paved far beyond what its lanes, crossings and sidewalks use),
               sidewalk_on_road (sidewalk drawn over a driving lane)
  bridges      pier_in_road (a bridge support standing in a lane of the road underneath)
  buildings    building_on_road (a building footprint touching pavement)
  signals      signal_no_heads (a signalised junction with no signal heads drawn), signal_conflict (two
               crossing straight-through movements get green together), signal_dead_phase

Usage:  python -m eval.map_audit [--map osm:charlotte_uptown] [--top 12] [--at x,y --size 200]
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eval.render_audit import ROADISH, Drawn, audit as lane_audit

OUT = Path("runs/map_audit")
PAVED = ("road", "intersection", "bike", "sidewalk", "median")


# --------------------------------------------------------------------------- lane index
class LaneIndex:
    """Lane centreline samples every 1 m on a 6 m grid: which lanes cover a point (inside their width)."""

    def __init__(self, m, kinds=("drive", "ramp", "connector")):
        self.m = m
        X, Y, H, S, W, Z, I = [], [], [], [], [], [], []
        self.ids = []
        for lid, ln in m.lanes.items():
            if ln.kind not in kinds or ln.length < 0.5:
                continue
            ss = np.arange(0.0, ln.length + 0.5, 1.0)
            ss[-1] = min(ss[-1], ln.length)
            x, y, h = ln.poly.at(ss)
            k = len(self.ids)
            self.ids.append(lid)
            X.append(x), Y.append(y), H.append(h), S.append(ss)
            W.append(np.full(len(ss), ln.width / 2))
            Z.append(np.array([ln.z_at(q) for q in ss]) if ln.zk is not None else np.zeros(len(ss)))
            I.append(np.full(len(ss), k))
        self.X, self.Y, self.H = np.concatenate(X), np.concatenate(Y), np.concatenate(H)
        self.S, self.W, self.Z, self.I = np.concatenate(S), np.concatenate(W), np.concatenate(Z), np.concatenate(I)
        self.grid = defaultdict(list)
        for j, (gx, gy) in enumerate(zip((self.X // 6).astype(int), (self.Y // 6).astype(int))):
            self.grid[(gx, gy)].append(j)
        self.grid = {k: np.asarray(v) for k, v in self.grid.items()}

    def covering(self, x, y, z=None, margin=0.0, dz=1.5):
        """[(lane id, s, lateral)] of lanes whose pavement (half width - margin) covers (x, y) at height z."""
        gx, gy = int(x // 6), int(y // 6)
        js = [self.grid[k] for k in ((gx + a, gy + b) for a in (-1, 0, 1) for b in (-1, 0, 1)) if k in self.grid]
        if not js:
            return []
        j = np.concatenate(js)
        dx, dy = x - self.X[j], y - self.Y[j]
        c, s = np.cos(self.H[j]), np.sin(self.H[j])
        lon = dx * c + dy * s
        lat = -dx * s + dy * c
        ok = (np.abs(lon) <= 0.55) & (np.abs(lat) < self.W[j] - margin)
        if z is not None:
            ok &= np.abs(self.Z[j] - z) < dz
        out = {}
        for q in np.nonzero(ok)[0]:
            lid = self.ids[int(self.I[j[q]])]
            if lid not in out or abs(lat[q]) < abs(out[lid][1]):
                out[lid] = (float(self.S[j[q]]), float(lat[q]))
        return [(k, v[0], v[1]) for k, v in out.items()]


def _poly_area(P):
    P = np.asarray(P, float)
    return 0.5 * abs(float(np.dot(P[:, 0], np.roll(P[:, 1], 1)) - np.dot(P[:, 1], np.roll(P[:, 0], 1))))


def _inside(P, x, y):
    P = np.asarray(P, float)
    px, py = P[:, 0], P[:, 1]
    qx, qy = np.roll(px, 1), np.roll(py, 1)
    dy = np.where(qy == py, 1e-12, qy - py)
    return bool(np.count_nonzero(((py > y) != (qy > y)) & (x < (qx - px) * (y - py) / dy + px)) % 2)


def _signed(P):
    P = np.asarray(P, float)
    return 0.5 * float(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))


def _clip_area(A, B):
    """Area of the overlap of two convex polygons (Sutherland-Hodgman)."""
    out = [np.asarray(p, float) for p in A]
    B = np.asarray(B, float)
    if _signed(B) < 0:
        B = B[::-1]
    if _signed(A) < 0:
        out = out[::-1]
    for i in range(len(B)):
        p, q = B[i], B[(i + 1) % len(B)]
        e = q - p
        inp, out = out, []
        if not inp:
            break
        for j in range(len(inp)):
            a, b = inp[j - 1], inp[j]
            ia = e[0] * (a[1] - p[1]) - e[1] * (a[0] - p[0]) >= 0
            ib = e[0] * (b[1] - p[1]) - e[1] * (b[0] - p[0]) >= 0
            if ib:
                if not ia:
                    out.append(_seg_x(a, b, p, q))
                out.append(b)
            elif ia:
                out.append(_seg_x(a, b, p, q))
    return _poly_area(out) if len(out) >= 3 else 0.0


def _seg_x(a, b, p, q):
    d1, d2 = b - a, q - p
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return b
    t = ((p[0] - a[0]) * d2[1] - (p[1] - a[1]) * d2[0]) / den
    return a + d1 * t


def _paths_cross(P, Q):
    """Do two polylines properly cross?"""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        r = b - a
        c, d = Q[:-1], Q[1:]
        s_ = d - c
        den = r[0] * s_[:, 1] - r[1] * s_[:, 0]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        t = ((c[:, 0] - a[0]) * s_[:, 1] - (c[:, 1] - a[1]) * s_[:, 0]) / den
        u = ((c[:, 0] - a[0]) * r[1] - (c[:, 1] - a[1]) * r[0]) / den
        if np.any(ok & (t > 0.02) & (t < 0.98) & (u > 0.02) & (u < 0.98)):
            return True
    return False


def _polys_overlap(A, B):
    A, B = np.asarray(A, float), np.asarray(B, float)
    for P, Q in ((A, B), (B, A)):  # separating axis (both convex)
        for i in range(len(P)):
            e = P[(i + 1) % len(P)] - P[i]
            n = np.array([-e[1], e[0]])
            a, b = P @ n, Q @ n
            if a.max() <= b.min() + 0.05 or b.max() <= a.min() + 0.05:
                return False
    return True


def _surf_z(D, x, y, z, kinds=None, tol=0.8):
    return any(abs(h - z) < tol for h, k in D.at(x, y, kinds=None) if kinds is None or k in kinds)


# --------------------------------------------------------------------------- checks
def run(map_name="osm:charlotte_uptown", log=print):
    from harness.session import Session
    t0 = time.time()
    s = Session(map_name, "normal", seed=1)
    m = s.world.map
    mj = s.map_json()["map"]
    log(f"built {map_name} in {time.time() - t0:.0f}s: {len(m.lanes)} lanes, {len(m.crosswalks)} crossings, "
        f"{len(m.ped_nodes)} kerb points; removed by the builder: {getattr(m, 'osm_meta', {}).get('ped_clean')}")
    issues = []

    def add(kind, x, y, **kw):
        issues.append({"kind": kind, "x": round(float(x), 1), "y": round(float(y), 1), **kw})

    # lanes: drawn pavement vs lanes
    D, li = lane_audit(m, mj)
    for it in li:
        issues.append(it)
    log(f"  lanes vs drawn pavement: {dict(Counter(i['kind'] for i in li))}")
    LI = LaneIndex(m)

    # lane overlaps (unlinked, same level, parallel)
    n0 = len(issues)
    rows = []
    for lid, ln in m.lanes.items():
        if ln.kind not in ("drive", "ramp"):
            continue
        ss = np.arange(1.0, max(ln.length - 1.0, 1.1), 3.0)
        x, y, h = ln.poly.at(ss)
        rows += [(lid, float(a), float(b), float(c)) for a, b, c in zip(x, y, h)]
    g = defaultdict(list)
    for r in rows:
        g[(int(r[1] // 6), int(r[2] // 6))].append(r)
    seen = set()
    for r in rows:
        la = m.lanes[r[0]]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in g.get((int(r[1] // 6) + dx, int(r[2] // 6) + dy), ()):
                    if q[0] <= r[0] or (r[0], q[0]) in seen:
                        continue
                    lb = m.lanes[q[0]]
                    if q[0] in (la.left, la.right) or r[0] in (lb.left, lb.right) or q[0] in la.successors \
                            or q[0] in la.predecessors:
                        continue
                    if la.level is not None and lb.level is not None and la.level != lb.level:
                        continue
                    d = math.hypot(r[1] - q[1], r[2] - q[2])
                    if d < (la.width + lb.width) / 2 - 0.8 and abs((r[3] - q[3] + math.pi) % (2 * math.pi) - math.pi) < 0.6:
                        seen.add((r[0], q[0]))
                        add("lane_overlap", r[1], r[2], lane=r[0], other=q[0], d=round(d, 2))
    # kinks on freeway connectors
    for lid, ln in m.lanes.items():
        if ln.kind != "connector" or not ln.freeway or ln.length < 3:
            continue
        ss = np.arange(0, ln.length, 1.0)
        x, y, h = ln.poly.at(ss)
        k = np.abs(np.diff(np.unwrap(h)))
        if len(k) and 1 / max(float(k.max()), 1e-6) < 15.0:
            i = int(k.argmax())
            add("kink", x[i], y[i], lane=lid, radius=round(1 / max(float(k.max()), 1e-6), 1))
    log(f"  lane overlaps / kinks: {dict(Counter(i['kind'] for i in issues[n0:]))}")

    # crossings
    n0 = len(issues)
    cws = m.crosswalks
    cg = defaultdict(list)
    for i, cw in enumerate(cws):
        P = np.asarray(cw.poly, float)
        for gx in range(int(P[:, 0].min() // 20), int(P[:, 0].max() // 20) + 1):
            for gy in range(int(P[:, 1].min() // 20), int(P[:, 1].max() // 20) + 1):
                cg[(gx, gy)].append(i)
    done = set()
    for cell in cg.values():
        for a in cell:
            for b in cell:
                if a < b and (a, b) not in done:
                    done.add((a, b))
                    if _polys_overlap(cws[a].poly, cws[b].poly):
                        ar = _clip_area(cws[a].poly, cws[b].poly)
                        if ar > 3.0:  # more than corners touching: two zebras painted over each other
                            P = np.asarray(cws[a].poly)
                            add("cw_overlap", *P.mean(0), cw=cws[a].id, other=cws[b].id, m2=round(ar, 1))
    node_at = {(round(x, 2), round(y, 2)): k for k, (x, y) in m.ped_nodes.items()}
    for cw in cws:
        A, B = np.asarray(cw.a, float), np.asarray(cw.b, float)
        za = m.ped_z.get(node_at.get((round(float(A[0]), 2), round(float(A[1]), 2)), ""), 0.0)
        zb = m.ped_z.get(node_at.get((round(float(B[0]), 2), round(float(B[1]), 2)), ""), 0.0)
        L = float(np.hypot(*(B - A)))
        n = max(2, int(L / 0.7))
        hit_mid, hit_fw, off = set(), set(), 0
        cz = (za + zb) / 2
        for t in np.linspace(0.08, 0.92, n):
            p = A + (B - A) * t
            hs = [h for h, k in D.at(p[0], p[1], kinds=None) if k in PAVED and abs(h - cz) < 1.5]
            if not hs:
                off += 1
                continue
            zz = min(hs, key=lambda h: abs(h - cz))
            for lid, sl, lat in LI.covering(p[0], p[1], zz, margin=0.3):
                ln = m.lanes[lid]
                if ln.freeway and ln.kind != "connector":
                    hit_fw.add(lid)
                if ln.kind != "connector" and 12.0 < sl < ln.length - 12.0:
                    hit_mid.add(lid)
        P = (A + B) / 2
        if hit_fw:
            add("cw_freeway", *P, cw=cw.id, lanes=sorted(hit_fw)[:3])
        if hit_mid:
            add("cw_through_road", *P, cw=cw.id, lanes=sorted(hit_mid)[:3])
        if off > max(1, n // 5):
            add("cw_off_pavement", *P, cw=cw.id, off_frac=round(off / n, 2))
    log(f"  crossings: {dict(Counter(i['kind'] for i in issues[n0:]))}")

    # kerb points and sidewalk / corner paths
    n0 = len(issues)
    for nid, (x, y) in m.ped_nodes.items():
        z = m.ped_z.get(nid, 0.0)
        ok = any(_surf_z(D, x + dx, y + dy, z, PAVED) for dx, dy in ((0, 0), (0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6)))
        if not ok:
            add("ped_node_off", x, y, node=nid, z=round(z, 2))
    done = set()
    for u, lst in m.ped_graph.items():
        for v, info in lst:
            if info["type"] == "cross" or id(info) in done:
                continue
            done.add(id(info))
            path = info.get("path") or [list(m.ped_nodes[info["edge"][0]]), list(m.ped_nodes[info["edge"][1]])]
            P = np.asarray([q[:2] for q in path], float)
            Z = np.asarray([q[2] if len(q) > 2 else 0.0 for q in path], float)
            seg = np.hypot(*np.diff(P, axis=0).T)
            sarc = np.concatenate([[0.0], np.cumsum(seg)])
            if sarc[-1] < 1.0:
                continue
            ss = np.arange(0.5, sarc[-1], 1.0)
            xs, ys, zs = np.interp(ss, sarc, P[:, 0]), np.interp(ss, sarc, P[:, 1]), np.interp(ss, sarc, Z)
            off = [(x, y) for x, y, z in zip(xs, ys, zs) if not _surf_z(D, x, y, z, PAVED)]
            road = [(x, y) for x, y, z in zip(xs, ys, zs) if LI.covering(x, y, z, margin=0.4)]
            if off:
                add("walk_off", *off[len(off) // 2], type=info["type"], edge=list(info["edge"]), n=len(off),
                    of=len(ss))
            if road:
                add("walk_on_road", *road[len(road) // 2], type=info["type"], edge=list(info["edge"]), n=len(road),
                    of=len(ss))
    log(f"  kerb points / sidewalks: {dict(Counter(i['kind'] for i in issues[n0:]))}")

    # surfaces: junction slabs, sidewalks over lanes
    n0 = len(issues)
    cw_by_cell = cg
    for si, sf in enumerate(mj.get("surfaces", [])):
        k = sf.get("kind")
        P = np.asarray(sf.get("poly") or [], float)
        if len(P) < 3:
            continue
        P = P[:, :2]
        if k == "intersection":
            area = _poly_area(P)
            if area < 300:
                continue
            x0, y0 = P.min(0)
            x1, y1 = P.max(0)
            free = 0
            tot = 0
            fx = []
            for x in np.arange(x0 + 1, x1, 2.0):
                for y in np.arange(y0 + 1, y1, 2.0):
                    if not _inside(P, x, y):
                        continue
                    tot += 1
                    if LI.covering(x, y, None, margin=-1.0):
                        continue
                    if any(_inside(cws[i].poly, x, y) for i in cw_by_cell.get((int(x // 20), int(y // 20)), ())):
                        continue
                    if any(kk == "sidewalk" for _, kk in D.at(x, y, kinds=None)):
                        continue
                    free += 1
                    fx.append((x, y))
            if free * 4 > 400:
                c = np.mean(fx, 0)
                add("slab", *c, area=round(area), unused_m2=free * 4, unused_frac=round(free / max(tot, 1), 2))
        elif k == "sidewalk":
            Z = sf.get("z")
            step = max(1, len(P) // 40)
            for i in range(0, len(P), step):
                x, y = P[i]
                z = float(Z[i]) if Z else 0.0
                c = LI.covering(x, y, z, margin=0.8)
                if [l for l, _, _ in c if m.lanes[l].kind != "connector"]:
                    add("sidewalk_on_road", x, y, lane=c[0][0])
                    break
    # bridge supports: none standing in a road underneath; decks well up have supports
    for pr in mj.get("piers", []):
        x, y, z, w, h = pr[:5]
        wp = max(1.6, w * 0.5)
        hit = None
        for t in np.linspace(-wp / 2, wp / 2, 7):
            qx, qy = x + t * math.sin(h), y - t * math.cos(h)
            for lid, _, _ in LI.covering(qx, qy, None, margin=0.2):
                ln = m.lanes[lid]
                d = np.hypot(ln.poly.pts[:, 0] - qx, ln.poly.pts[:, 1] - qy)
                zl = ln.z_at(float(ln.poly.s[int(d.argmin())]))
                if zl < z - 3.0:
                    hit = lid
                    break
            if hit:
                break
        if hit:
            add("pier_in_road", x, y, lane=hit, deck_z=z)
    # buildings: none on a road, sidewalk or turn path
    for b in mj.get("buildings", []):
        P = np.asarray(b[1:], float).reshape(-1, 2)
        Q = np.roll(P, -1, axis=0)
        bad = None
        for a_, b_ in zip(P, Q):
            k = max(2, int(np.hypot(*(b_ - a_)) / 1.5) + 1)
            for t in np.linspace(0, 1, k):
                x, y = a_ + (b_ - a_) * t
                if any(kd in PAVED for _, kd in D.at(x, y, kinds=None)):
                    bad = (x, y)
                    break
            if bad:
                break
        if bad is None:
            c0 = P.mean(0)
            if any(kd in PAVED for _, kd in D.at(c0[0], c0[1], kinds=None)) and _inside(P, c0[0], c0[1]):
                bad = tuple(c0)
        if bad:
            add("building_on_road", bad[0], bad[1], height=b[0])
    # signals
    by_sig = defaultdict(list)
    for ln in m.lanes.values():
        if ln.kind == "connector" and getattr(ln, "signal", None):
            by_sig[ln.signal].append(ln)
    for sid, plan in m.signals.items():
        if not plan.heads:
            add("signal_no_heads", plan.x, plan.y, signal=sid)
        names = {p for p, _ in plan.phases}
        cs = by_sig.get(sid, [])
        for ln in cs:
            if ln.phase not in names:
                add("signal_dead_phase", plan.x, plan.y, signal=sid, lane=ln.id, phase=ln.phase)
        # movements of two different streets that cross or merge (right turns aside) must never have
        # green together
        mv = [ln for ln in cs if getattr(ln, "movement", "") in ("straight", "left")]
        done_pair = set()
        for a in mv:
            for b in mv:
                if a.id >= b.id or a.phase.replace("_left", "") != b.phase.replace("_left", ""):
                    continue
                pa, pb = next(iter(a.predecessors), None), next(iter(b.predecessors), None)
                if pa is None or pb is None:
                    continue
                ea, eb = pa.split(":")[0], pb.split(":")[0]
                if ea == eb or (ea, eb) in done_pair:
                    continue
                la, lb = m.lanes[pa], m.lanes[pb]
                ha, hb = la.poly.hv[-1], lb.poly.hv[-1]
                ang = abs((ha - hb + math.pi) % (2 * math.pi) - math.pi)
                if ang < math.radians(35) or ang > math.radians(145):
                    continue  # same street (same way / oncoming): lefts yield or have their own arrow
                if (set(a.successors) & set(b.successors)) or _paths_cross(a.poly.pts, b.poly.pts):
                    done_pair.add((ea, eb))
                    add("signal_conflict", plan.x, plan.y, signal=sid, a=a.id, b=b.id, phase=a.phase,
                        angle=round(math.degrees(ang)))
    log(f"  surfaces / signals: {dict(Counter(i['kind'] for i in issues[n0:]))}")
    return s, m, mj, D, LI, issues


def hotspots(issues, cell=60.0, weight=None):
    w = weight or {}
    g = defaultdict(list)
    for it in issues:
        g[(int(it["x"] // cell), int(it["y"] // cell))].append(it)
    out = []
    for k, v in g.items():
        score = sum(w.get(i["kind"], 1.0) for i in v)
        xs = np.mean([i["x"] for i in v])
        ys = np.mean([i["y"] for i in v])
        out.append({"x": round(float(xs), 1), "y": round(float(ys), 1), "score": round(score, 1),
                    "kinds": dict(Counter(i["kind"] for i in v))})
    out.sort(key=lambda o: -o["score"])
    return out


# --------------------------------------------------------------------------- pictures
COL = {"road": (64, 64, 72), "intersection": (88, 88, 98), "bike": (70, 110, 80), "sidewalk": (150, 148, 138),
       "median": (110, 120, 100)}


class Canvas:
    def __init__(self, cx, cy, size, px=900):
        self.cx, self.cy, self.size, self.px = cx, cy, size, px
        self.res = size / px
        self.img = np.zeros((px, px, 3), np.uint8)
        self.img[:] = (36, 64, 36)

    def to_px(self, x, y):
        return (np.asarray(x) - (self.cx - self.size / 2)) / self.res, ((self.cy + self.size / 2) - np.asarray(y)) / self.res

    def tri(self, P, col):
        c, r = self.to_px(P[:, 0], P[:, 1])
        c0, c1 = int(max(math.floor(c.min()), 0)), int(min(math.ceil(c.max()), self.px - 1))
        r0, r1 = int(max(math.floor(r.min()), 0)), int(min(math.ceil(r.max()), self.px - 1))
        if c0 > c1 or r0 > r1:
            return
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1) + 0.5, np.arange(r0, r1 + 1) + 0.5)
        (x0, x1, x2), (y0, y1, y2) = c, r
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            return
        l0 = ((y1 - y2) * (cc - x2) + (x2 - x1) * (rr - y2)) / den
        l1 = ((y2 - y0) * (cc - x2) + (x0 - x2) * (rr - y2)) / den
        ins = (l0 >= -0.01) & (l1 >= -0.01) & (1 - l0 - l1 >= -0.01)
        sub = self.img[r0:r1 + 1, c0:c1 + 1]
        sub[ins] = col

    def poly(self, P, col):
        P = np.asarray(P, float)[:, :2]
        c, r = self.to_px(P[:, 0], P[:, 1])
        r0, r1 = int(max(math.floor(r.min()), 0)), int(min(math.ceil(r.max()), self.px - 1))
        c0, c1 = int(max(math.floor(c.min()), 0)), int(min(math.ceil(c.max()), self.px - 1))
        if c0 > c1 or r0 > r1:
            return
        qc, qr = np.roll(c, 1), np.roll(r, 1)
        for row in range(r0, r1 + 1):
            y = row + 0.5
            m_ = (r > y) != (qr > y)
            if not m_.any():
                continue
            xs = np.sort(c[m_] + (y - r[m_]) * (qc[m_] - c[m_]) / (qr[m_] - r[m_]))
            for a, b in zip(xs[0::2], xs[1::2]):
                a_, b_ = int(max(math.ceil(a - 0.5), 0)), int(min(math.floor(b - 0.5), self.px - 1))
                if a_ <= b_:
                    self.img[row, a_:b_ + 1] = col

    def line(self, P, col, w=1):
        P = np.asarray(P, float)[:, :2]
        for a, b in zip(P[:-1], P[1:]):
            n = max(2, int(np.hypot(*(b - a)) / (self.res * 0.5)))
            t = np.linspace(0, 1, n)[:, None]
            q = a + (b - a) * t
            c, r = self.to_px(q[:, 0], q[:, 1])
            for dc in range(-(w // 2), w - w // 2):
                for dr in range(-(w // 2), w - w // 2):
                    ci, ri = (c + dc).astype(int), (r + dr).astype(int)
                    ok = (ci >= 0) & (ci < self.px) & (ri >= 0) & (ri < self.px)
                    self.img[ri[ok], ci[ok]] = col

    def dot(self, x, y, col, rad=3, ring=False):
        c, r = self.to_px(x, y)
        cc, rr = np.meshgrid(np.arange(self.px), np.arange(self.px))
        d = np.hypot(cc - c, rr - r)
        msk = (d <= rad) & (d >= rad - 2) if ring else d <= rad
        self.img[msk] = col

    def save(self, path):
        raw = b"".join(b"\x00" + self.img[r].tobytes() for r in range(self.px))

        def chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", self.px, self.px, 8, 2, 0, 0, 0))
                    + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def picture(m, mj, D, cx, cy, size, path, issues=(), px=900):
    """Top-down picture: pavement by kind (lighter = higher), crossings, lanes (white; connectors yellow),
    sidewalk paths (cyan), corner walks (magenta), kerb points (cyan dots), issues (red rings)."""
    cv = Canvas(cx, cy, size, px)
    x0, x1, y0, y1 = cx - size / 2, cx + size / 2, cy - size / 2, cy + size / 2
    tris = []
    for t in D.T:
        if t[[0, 3, 6]].max() < x0 or t[[0, 3, 6]].min() > x1 or t[[1, 4, 7]].max() < y0 or t[[1, 4, 7]].min() > y1:
            continue
        tris.append(t)
    order = {"sidewalk": 0, "median": 0, "bike": 1, "road": 2, "intersection": 3}
    tris.sort(key=lambda t: (round(float(t[[2, 5, 8]].mean()) / 2.0), order.get(D.kind_of[int(t[9])], 2)))
    for P, si, k in D.polys:
        if P[:, 0].max() < x0 or P[:, 0].min() > x1 or P[:, 1].max() < y0 or P[:, 1].min() > y1:
            continue
        cv.poly(P, COL.get(k, (90, 90, 90)))
    for t in tris:
        k = D.kind_of[int(t[9])]
        base = np.array(COL.get(k, (90, 90, 90)), float)
        z = float(t[[2, 5, 8]].mean())
        col = tuple(np.clip(base + min(z, 25) * 4.5, 0, 255).astype(np.uint8))
        cv.tri(np.array([[t[0], t[1]], [t[3], t[4]], [t[6], t[7]]]), col)
    for cw in m.crosswalks:
        P = np.asarray(cw.poly, float)
        if P[:, 0].max() < x0 or P[:, 0].min() > x1 or P[:, 1].max() < y0 or P[:, 1].min() > y1:
            continue
        cv.poly(P, (235, 235, 225) if cw.marked else (175, 175, 160))
    for lid, ln in m.lanes.items():
        if ln.kind not in ("drive", "ramp", "connector"):
            continue
        ss = np.arange(0, ln.length + 1, max(cv.res, 0.5))
        x, y, _ = ln.poly.at(np.minimum(ss, ln.length))
        if x.max() < x0 or x.min() > x1 or y.max() < y0 or y.min() > y1:
            continue
        cv.line(np.stack([x, y], 1), (230, 200, 40) if ln.kind == "connector" else (235, 235, 235))
    done = set()
    for u, lst in m.ped_graph.items():
        for v, info in lst:
            if info["type"] == "cross" or id(info) in done:
                continue
            done.add(id(info))
            wp = info.get("path") or [m.ped_nodes[info["edge"][0]], m.ped_nodes[info["edge"][1]]]
            P = np.asarray([q[:2] for q in wp], float)
            if P[:, 0].max() < x0 or P[:, 0].min() > x1 or P[:, 1].max() < y0 or P[:, 1].min() > y1:
                continue
            cv.line(P, (60, 220, 230) if info["type"] == "walk" else (230, 60, 220))
    for nid, (x, y) in m.ped_nodes.items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            cv.dot(x, y, (60, 220, 230), rad=2)
    for it in issues:
        if x0 <= it["x"] <= x1 and y0 <= it["y"] <= y1:
            cv.dot(it["x"], it["y"], (255, 40, 40), rad=7, ring=True)
    cv.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="osm:charlotte_uptown")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--at")
    ap.add_argument("--size", type=float, default=160.0)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s, m, mj, D, LI, issues = run(a.map)
    by = Counter(i["kind"] for i in issues)
    print("ISSUES", dict(by))
    (out / "issues.json").write_text(json.dumps(issues, default=str))
    if a.at:
        x, y = (float(q) for q in a.at.split(","))
        p = out / f"at_{int(x)}_{int(y)}.png"
        picture(m, mj, D, x, y, a.size, p, issues)
        print("picture", p)
        return
    W = {"no_road": 0.3, "wrong_height": 0.3, "sheet": 0.3, "mark_floating": 0.1, "walk_off": 2, "walk_on_road": 3,
         "ped_node_off": 1, "cw_overlap": 3, "cw_through_road": 3, "cw_off_pavement": 2, "cw_freeway": 3,
         "slab": 4, "sidewalk_on_road": 1, "lane_overlap": 3, "kink": 2, "pier_in_road": 3, "signal_conflict": 5, "signal_dead_phase": 5, "building_on_road": 2}
    hs = hotspots(issues, weight=W)
    (out / "hotspots.json").write_text(json.dumps(hs[:200]))
    for i, h in enumerate(hs[:a.top]):
        p = out / f"hot{i:02d}_{int(h['x'])}_{int(h['y'])}.png"
        picture(m, mj, D, h["x"], h["y"], a.size, p, issues)
        print(f"hot{i:02d} {h['x']},{h['y']} score {h['score']} {h['kinds']}")
    for kind in sorted(by):  # one picture of the worst spot of every kind
        hk = hotspots([i for i in issues if i["kind"] == kind])
        if hk:
            h = hk[0]
            p = out / f"kind_{kind}_{int(h['x'])}_{int(h['y'])}.png"
            picture(m, mj, D, h["x"], h["y"], a.size, p, issues)


if __name__ == "__main__":
    main()
