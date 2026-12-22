"""Render audit: checks the map the browser actually draws against the lanes the simulation drives on.

The browser gets the compact map (Session.map_json) and fills every surface polygon; ribbons that carry a
`split` index are stitched side-to-side as a strip (each triangle spans the road, so its height follows the
lane), everything else is filled flat or with per-vertex heights. This module rebuilds those drawn
surfaces and asks, at points every 2 m along every lane (centre and both edges):

  no_road        nothing is drawn under the lane — cars drive on grass / void ("where is the road")
  wrong_height   pavement is drawn there but not at the lane's height — cars float or sink
  sheet          a road surface is drawn 0.5-4.5 m above the lane — a slab slicing through the cars
  mark_floating  a lane line is drawn in the air (no pavement under it at its height)

Usage:  python -m eval.render_audit [--map osm:charlotte_uptown] [--png out.png --at x,y --size 400]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np

ROADISH = ("road", "intersection", "bike")


def _strip_tris(P, Z, split):
    """Side-to-side stitching of a ribbon (side A forward, then side B backward): the same zipper the
    browser runs, so the heights here are the heights on screen."""
    A = list(range(0, split))
    B = list(range(len(P) - 1, split - 1, -1))
    if len(A) < 2 or len(B) < 2:
        return []
    tris = []
    i = j = 0
    while i < len(A) - 1 or j < len(B) - 1:
        if j >= len(B) - 1:
            adv_a = True
        elif i >= len(A) - 1:
            adv_a = False
        else:
            da = np.hypot(*(P[A[i + 1]] - P[B[j]]))
            db = np.hypot(*(P[A[i]] - P[B[j + 1]]))
            adv_a = da <= db
        if adv_a:
            tris.append((A[i], A[i + 1], B[j]))
            i += 1
        else:
            tris.append((A[i], B[j + 1], B[j]))
            j += 1
    return tris


def _fan_tris(n):
    return [(0, k, k + 1) for k in range(1, n - 1)]


class Drawn:
    """Drawn surfaces of a compact map, queryable by point: heights of pavement / raised slabs there."""

    def __init__(self, mj, cell=16.0):
        self.cell = cell
        # triangles: (x0,y0,z0,x1,y1,z1,x2,y2,z2, kind_code, surface index)
        T, polys = [], []
        self.kinds = []
        for si, s in enumerate(mj.get("surfaces", [])):
            k = s.get("kind")
            if k == "grass" or not s.get("poly") or len(s["poly"]) < 3:
                continue
            P = np.asarray(s["poly"], float)[:, :2]
            z = s.get("z")
            Z = np.asarray(z, float) if z is not None and len(z) == len(P) else np.zeros(len(P))
            if "split" in s and 2 <= s["split"] <= len(P) - 2:
                tris = _strip_tris(P, Z, int(s["split"]))
            elif z is not None:
                tris = _fan_tris(len(P))  # hulls: convex, near-flat
            else:
                polys.append((P, si, k))  # flat polygon: even-odd containment at height 0
                continue
            for a, b, c in tris:
                T.append([P[a, 0], P[a, 1], Z[a], P[b, 0], P[b, 1], Z[b], P[c, 0], P[c, 1], Z[c], si])
            self.kinds.append(k)
        self.T = np.asarray(T, float) if T else np.zeros((0, 10))
        self.kind_of = [s.get("kind") for s in mj.get("surfaces", [])]
        self.polys = polys
        self.tgrid = defaultdict(list)
        for ti, t in enumerate(self.T):
            xs, ys = t[[0, 3, 6]], t[[1, 4, 7]]
            for ix in range(int(xs.min() // cell), int(xs.max() // cell) + 1):
                for iy in range(int(ys.min() // cell), int(ys.max() // cell) + 1):
                    self.tgrid[(ix, iy)].append(ti)
        self.pgrid = defaultdict(list)
        for pi, (P, _, _) in enumerate(polys):
            x0, y0 = P.min(0)
            x1, y1 = P.max(0)
            for ix in range(int(x0 // cell), int(x1 // cell) + 1):
                for iy in range(int(y0 // cell), int(y1 // cell) + 1):
                    self.pgrid[(ix, iy)].append(pi)

    def at(self, x, y, kinds=ROADISH):
        """[(height, kind)] of every drawn surface covering (x, y)."""
        out = []
        key = (int(x // self.cell), int(y // self.cell))
        ti = self.tgrid.get(key)
        if ti:
            t = self.T[ti]
            x0, y0, x1, y1, x2, y2 = t[:, 0], t[:, 1], t[:, 3], t[:, 4], t[:, 6], t[:, 7]
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            ok = np.abs(den) > 1e-9
            den = np.where(ok, den, 1.0)
            l0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den
            l1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den
            l2 = 1 - l0 - l1
            inside = ok & (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            for r in np.nonzero(inside)[0]:
                kd = self.kind_of[int(t[r, 9])]
                if kinds is None or kd in kinds:
                    out.append((float(l0[r] * t[r, 2] + l1[r] * t[r, 5] + l2[r] * t[r, 8]), kd))
        for pi in self.pgrid.get(key, ()):
            P, si, kd = self.polys[pi]
            if kinds is not None and kd not in kinds:
                continue
            px, py = P[:, 0], P[:, 1]
            qx, qy = np.roll(px, 1), np.roll(py, 1)
            dy = np.where(qy == py, 1e-12, qy - py)
            cross = ((py > y) != (qy > y)) & (x < (qx - px) * (y - py) / dy + px)
            if np.count_nonzero(cross) % 2:
                out.append((0.0, kd))
        return out


def lane_samples(world_map, step=2.0):
    """(lane id, road name, kind, x, y, z_lane, which) along the centre and both edges of every lane."""
    rows = []
    for lid, ln in world_map.lanes.items():
        if ln.kind not in ("drive", "ramp", "connector"):
            continue
        ss = np.arange(0.5, max(ln.length - 0.5, 0.6), step)
        x, y, h = ln.poly.at(ss)
        nx, ny = np.sin(h), -np.cos(h)
        zz = np.array([ln.z_at(float(q)) for q in ss]) if ln.zk is not None else np.zeros(len(ss))
        for off, tag in ((0.0, "centre"), (ln.width / 2 - 0.45, "edge"), (-(ln.width / 2 - 0.45), "edge")):
            for k in range(len(ss)):
                rows.append((lid, ln.road, ln.kind, float(x[k] + nx[k] * off), float(y[k] + ny[k] * off),
                             float(zz[k]), tag, float(ss[k])))
    return rows


def audit(world_map, mj, step=2.0):
    D = Drawn(mj)
    issues = []
    for lid, road, kind, x, y, z, tag, s in lane_samples(world_map, step):
        hs = [h for h, _ in D.at(x, y)]
        if not hs:
            issues.append({"kind": "no_road", "lane": lid, "road": road, "x": x, "y": y, "z": z, "where": tag, "s": s})
            continue
        if not any(abs(h - z) < 0.35 for h in hs):
            near = min(hs, key=lambda h: abs(h - z))
            issues.append({"kind": "wrong_height", "lane": lid, "road": road, "x": x, "y": y, "z": z,
                           "drawn": round(near, 2), "where": tag, "s": s})
        sheet = [h for h in hs if z + 0.5 < h < z + 4.5]
        if sheet:
            issues.append({"kind": "sheet", "lane": lid, "road": road, "x": x, "y": y, "z": z,
                           "drawn": round(min(sheet), 2), "where": tag, "s": s})
    for mk in mj.get("marks", []):
        zs = mk.get("z")
        P = mk["pts"]
        for k, p in enumerate(P):
            z = float(zs[k]) if zs else 0.0
            hs = [h for h, _ in D.at(p[0], p[1])]
            if hs and not any(abs(h - z) < 0.4 for h in hs) and z > 0.3:
                issues.append({"kind": "mark_floating", "x": p[0], "y": p[1], "z": z,
                               "drawn": round(min(hs, key=lambda h: abs(h - z)), 2)})
    return D, issues


def clusters(issues, cell=40.0):
    g = defaultdict(list)
    for it in issues:
        g[(it["kind"], int(it["x"] // cell), int(it["y"] // cell))].append(it)
    out = []
    for (k, _, _), its in g.items():
        roads = sorted({i.get("road") or "" for i in its})
        out.append({"kind": k, "n": len(its), "x": round(float(np.mean([i["x"] for i in its])), 1),
                    "y": round(float(np.mean([i["y"] for i in its])), 1), "roads": roads[:3],
                    "lanes": sorted({i.get("lane") for i in its if i.get("lane")})[:4]})
    return sorted(out, key=lambda c: -c["n"])


def png(D, world_map, mj, cx, cy, size, path, px=1000):
    """Top-down picture of what is drawn: pavement shaded by height, lanes as thin lines, issue points red."""
    import struct
    import zlib
    img = np.zeros((px, px, 3), np.uint8)
    img[:] = (34, 60, 34)
    res = size / px
    xs = cx - size / 2 + (np.arange(px) + 0.5) * res
    ys = cy + size / 2 - (np.arange(px) + 0.5) * res
    for r in range(px):
        for c in range(0, px):
            hs = D.at(xs[c], ys[r], kinds=None)
            if not hs:
                continue
            road = [h for h, k in hs if k in ROADISH]
            if road:
                top = max(road)
                v = int(70 + min(top, 20) * 8)
                img[r, c] = (v, v, min(255, v + 25))
                if len(road) > 1 and max(road) - min(road) < 0.5:
                    pass
            else:
                img[r, c] = (120, 120, 110)
    for lid, ln in world_map.lanes.items():
        if ln.kind not in ("drive", "ramp", "connector"):
            continue
        ss = np.arange(0, ln.length, res)
        x, y, _ = ln.poly.at(ss)
        c = ((x - (cx - size / 2)) / res).astype(int)
        r = (((cy + size / 2) - y) / res).astype(int)
        ok = (c >= 0) & (c < px) & (r >= 0) & (r < px)
        img[r[ok], c[ok]] = (255, 210, 0) if ln.kind == "connector" else (255, 255, 255)
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(px))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", px, px, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="osm:charlotte_uptown")
    ap.add_argument("--png")
    ap.add_argument("--at")
    ap.add_argument("--size", type=float, default=400.0)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json")
    a = ap.parse_args()
    from harness.session import Session
    s = Session(a.map, "normal", seed=1)
    mj = s.map_json()["map"]
    D, issues = audit(s.world.map, mj)
    by = defaultdict(int)
    for it in issues:
        by[it["kind"]] += 1
    lanes_bad = defaultdict(set)
    for it in issues:
        if it.get("lane"):
            lanes_bad[it["kind"]].add(it["lane"])
    print("issues:", dict(by), " lanes affected:", {k: len(v) for k, v in lanes_bad.items()})
    for c in clusters(issues)[: a.top]:
        print(json.dumps(c))
    if a.json:
        json.dump(issues, open(a.json, "w"))
    if a.png:
        cx, cy = (float(v) for v in a.at.split(","))
        png(D, s.world.map, mj, cx, cy, a.size, a.png)
        print("wrote", a.png)


if __name__ == "__main__":
    main()
