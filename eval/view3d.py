"""3D views of the drawn map (and optionally live traffic) without a browser: a small numpy z-buffer renderer.

Draws what the browser draws from the compact map (Session.map_json): pavement (roads, junctions, sidewalks
raised as kerbs) at its real heights, lane lines, zebra crossings, stop lines, bridge parapets / fascias, piers,
and optionally the cars / trucks / bikes / people of a running simulation as boxes. Cameras: a chase cam
behind a car on a lane (like the live view), or an aerial oblique view of a spot.

Usage:
  python -m eval.view3d --at x,y [--heading deg] [--mode bird|chase|both] [--dist 120] [--sim rush_hour --ticks 600]
  python -m eval.view3d --lane <lane id> [--s 30]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from eval.render_audit import Drawn

OUT = Path("runs/view3d")
SKY = np.array([22, 26, 44], float)
KIND_COL = {"road": (58, 58, 66), "intersection": (66, 66, 76), "bike": (60, 96, 70), "sidewalk": (128, 126, 118),
            "median": (96, 110, 86), "ground": (34, 58, 34)}


class Cam:
    def __init__(self, pos, target, W=1100, H=700, fov=62.0):
        self.C = np.asarray(pos, float)
        f = np.asarray(target, float) - self.C
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, [0.0, 0.0, 1.0])
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.W, self.H = W, H
        self.F = (W / 2) / math.tan(math.radians(fov) / 2)

    def project(self, P):
        v = np.asarray(P, float) - self.C
        x, y, z = v @ self.r, v @ self.u, v @ self.f
        return self.W / 2 + x / np.maximum(z, 1e-6) * self.F, self.H / 2 - y / np.maximum(z, 1e-6) * self.F, z


class Raster:
    def __init__(self, cam):
        self.cam = cam
        self.img = np.zeros((cam.H, cam.W, 3), float)
        self.img[:] = SKY
        for r in range(cam.H):  # sky gradient
            self.img[r] = SKY + (r / cam.H) * np.array([10, 12, 16])
        self.zb = np.full((cam.H, cam.W), np.inf)

    def tris(self, T, col, bias=0.0, shade=True, fog=900.0):
        """T: (n, 3, 3) world triangles; col: (3,) or (n, 3)."""
        if len(T) == 0:
            return
        cam = self.cam
        n = len(T)
        sx, sy, sz = cam.project(T.reshape(-1, 3))
        sx, sy, sz = sx.reshape(n, 3), sy.reshape(n, 3), sz.reshape(n, 3)
        cols = np.broadcast_to(np.asarray(col, float), (n, 3)) if np.ndim(col) == 1 else np.asarray(col, float)
        ok = (sz.min(1) > 0.6) & (sx.max(1) >= 0) & (sx.min(1) < cam.W) & (sy.max(1) >= 0) & (sy.min(1) < cam.H)
        if shade:
            nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            nl = np.linalg.norm(nrm, axis=1) + 1e-9
            nrm = nrm / nl[:, None]
            L = np.array([0.35, -0.45, 0.82])
            L = L / np.linalg.norm(L)
            lam = 0.55 + 0.45 * np.abs(nrm @ L)
        else:
            lam = np.ones(n)
        for i in np.nonzero(ok)[0]:
            x0, x1, x2 = sx[i]
            y0, y1, y2 = sy[i]
            c0, c1 = int(max(math.floor(min(x0, x1, x2)), 0)), int(min(math.ceil(max(x0, x1, x2)), cam.W - 1))
            r0, r1 = int(max(math.floor(min(y0, y1, y2)), 0)), int(min(math.ceil(max(y0, y1, y2)), cam.H - 1))
            if c0 > c1 or r0 > r1 or (c1 - c0) * (r1 - r0) > 4e6:
                continue
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-9:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1 + 1) + 0.5, np.arange(r0, r1 + 1) + 0.5)
            l0 = ((y1 - y2) * (cc - x2) + (x2 - x1) * (rr - y2)) / den
            l1 = ((y2 - y0) * (cc - x2) + (x0 - x2) * (rr - y2)) / den
            l2 = 1 - l0 - l1
            ins = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
            if not ins.any():
                continue
            iz = l0 / sz[i, 0] + l1 / sz[i, 1] + l2 / sz[i, 2]
            depth = 1.0 / np.maximum(iz, 1e-9) - bias
            zsub = self.zb[r0:r1 + 1, c0:c1 + 1]
            w = ins & (depth < zsub)
            if not w.any():
                continue
            zsub[w] = depth[w]
            f = np.clip(depth[w] / fog, 0, 1)[:, None] ** 1.2
            self.img[r0:r1 + 1, c0:c1 + 1][w] = cols[i] * lam[i] * (1 - f) + SKY * f

    def save(self, path):
        import struct
        import zlib
        img = np.clip(self.img, 0, 255).astype(np.uint8)
        H, W = img.shape[:2]
        raw = b"".join(b"\x00" + img[r].tobytes() for r in range(H))

        def chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
                    + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# --------------------------------------------------------------------------- scene geometry
def _strip(P, Z, w, lift):
    """Quads of a thin line (width w) along polyline P (n,2) with heights Z (n,)."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return np.zeros((0, 3, 3))
    d = np.diff(P, axis=0)
    L = np.hypot(d[:, 0], d[:, 1]) + 1e-9
    nx, ny = -d[:, 1] / L * w / 2, d[:, 0] / L * w / 2
    a, b = P[:-1], P[1:]
    za, zb = Z[:-1] + lift, Z[1:] + lift
    A0 = np.stack([a[:, 0] + nx, a[:, 1] + ny, za], 1)
    A1 = np.stack([a[:, 0] - nx, a[:, 1] - ny, za], 1)
    B0 = np.stack([b[:, 0] + nx, b[:, 1] + ny, zb], 1)
    B1 = np.stack([b[:, 0] - nx, b[:, 1] - ny, zb], 1)
    return np.concatenate([np.stack([A0, A1, B1], 1), np.stack([A0, B1, B0], 1)])


def _dashes(P, Z, on=3.0, off=9.0):
    P = np.asarray(P, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    out = []
    t = 0.0
    while t < s[-1]:
        a, b = t, min(t + on, s[-1])
        ss = np.linspace(a, b, 3)
        out.append((np.stack([np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])], 1), np.interp(ss, s, Z)))
        t += on + off
    return out


def _wall(P, Z0, Z1):
    """Vertical quads along polyline P between heights Z0 and Z1 (arrays)."""
    P = np.asarray(P, float)
    T = []
    for i in range(len(P) - 1):
        a = [P[i, 0], P[i, 1]]
        b = [P[i + 1, 0], P[i + 1, 1]]
        p00, p01 = a + [Z0[i]], a + [Z1[i]]
        p10, p11 = b + [Z0[i + 1]], b + [Z1[i + 1]]
        T += [[p00, p10, p11], [p00, p11, p01]]
    return np.asarray(T, float).reshape(-1, 3, 3)


def _box(x, y, z, h, L, W, Hh):
    c, s = math.cos(h), math.sin(h)
    pts = []
    for dx, dy in ((L / 2, W / 2), (L / 2, -W / 2), (-L / 2, -W / 2), (-L / 2, W / 2)):
        pts.append((x + dx * c - dy * s, y + dx * s + dy * c))
    T = []
    lo = [p + (z,) for p in pts]
    hi = [p + (z + Hh,) for p in pts]
    for i in range(4):
        j = (i + 1) % 4
        T += [[lo[i], lo[j], hi[j]], [lo[i], hi[j], hi[i]]]
    T += [[hi[0], hi[1], hi[2]], [hi[0], hi[2], hi[3]]]
    return np.asarray(T, float)


def render(mj, D, cam, path, agents=(), radius=400.0):
    R = Raster(cam)
    cx, cy = cam.C[0] + cam.f[0] * radius * 0.4, cam.C[1] + cam.f[1] * radius * 0.4

    def near(P):
        P = np.asarray(P, float)
        return np.hypot(P[..., 0] - cx, P[..., 1] - cy).min() < radius
    # ground
    g = []
    for x in np.arange(cx - radius, cx + radius, 12.0):
        for y in np.arange(cy - radius, cy + radius, 12.0):
            g += [[[x, y, -0.06], [x + 12, y, -0.06], [x + 12, y + 12, -0.06]],
                  [[x, y, -0.06], [x + 12, y + 12, -0.06], [x, y + 12, -0.06]]]
    R.tris(np.asarray(g), KIND_COL["ground"], shade=False)
    # pavement
    T = D.T
    if len(T):
        xs = T[:, [0, 3, 6]]
        ys = T[:, [1, 4, 7]]
        sel = np.hypot(xs.mean(1) - cx, ys.mean(1) - cy) < radius + 60
        TT = T[sel]
        kinds = [D.kind_of[int(k)] for k in TT[:, 9]]
        tri = TT[:, :9].reshape(-1, 3, 3).copy()
        lift = np.array([0.14 if k in ("sidewalk", "median") else (0.02 if k == "intersection" else 0.0)
                         for k in kinds])
        tri[:, :, 2] += lift[:, None]
        cols = np.array([KIND_COL.get(k, (70, 70, 70)) for k in kinds], float)
        R.tris(tri, cols)
    for P, si, k in D.polys:
        if not near(P):
            continue
        Z = np.zeros(len(P)) + (0.14 if k in ("sidewalk", "median") else 0.02 if k == "intersection" else 0.0)
        tri = np.asarray([[[P[0, 0], P[0, 1], Z[0]], [P[i, 0], P[i, 1], Z[i]], [P[i + 1, 0], P[i + 1, 1], Z[i + 1]]]
                          for i in range(1, len(P) - 1)])
        R.tris(tri, KIND_COL.get(k, (70, 70, 70)))
    # lane lines
    for mk in mj.get("marks", []):
        P = np.asarray(mk.get("pts") or [], float)
        if len(P) < 2 or not near(P):
            continue
        Z = np.asarray(mk.get("z") or [0.0] * len(P), float)
        col = (225, 190, 40) if mk.get("color") == "yellow" else (225, 225, 225)
        sty = mk.get("style")
        if sty == "dashed":
            for q, zq in _dashes(P, Z):
                R.tris(_strip(q, zq, 0.15, 0.06), col, bias=0.05, shade=False)
        elif sty == "double":
            d = np.diff(P, axis=0)
            for off in (-0.18, 0.18):
                hv = np.arctan2(d[:, 1], d[:, 0])
                hv = np.append(hv, hv[-1])
                Q = np.stack([P[:, 0] - np.sin(hv) * off, P[:, 1] + np.cos(hv) * off], 1)
                R.tris(_strip(Q, Z, 0.12, 0.06), col, bias=0.05, shade=False)
        else:
            R.tris(_strip(P, Z, 0.15, 0.06), col, bias=0.05, shade=False)
    # crossings: zebra bars
    for cw in mj.get("crosswalks", []):
        P = np.asarray(cw.get("poly") or [], float)
        if len(P) != 4 or not near(P) or cw.get("marked") is False:
            continue
        z = float(cw.get("z") or 0.0)
        A, B = (P[0] + P[3]) / 2, (P[1] + P[2]) / 2
        w = (P[3] - P[0]) / 2
        L = float(np.hypot(*(B - A)))
        n = int(L / 0.6)
        for i in range(0, n, 2):
            a, b = A + (B - A) * (i / n), A + (B - A) * (min(i + 1, n) / n)
            q = np.array([[*(a - w), z + 0.07], [*(b - w), z + 0.07], [*(b + w), z + 0.07], [*(a + w), z + 0.07]])
            R.tris(np.array([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]), (230, 230, 230), bias=0.06, shade=False)
    for sl in mj.get("stoplines", []):
        P = np.asarray(sl.get("pts") or [], float)
        if len(P) >= 2 and near(P):
            R.tris(_strip(P, np.full(len(P), float(sl.get("z") or 0.0)), 0.5, 0.07), (230, 230, 230), bias=0.06,
                   shade=False)
    # bridges: fascia below the deck edge, parapet on top; piers
    for dk in mj.get("decks", []):
        P = np.asarray(dk.get("pts") or [], float)
        if len(P) < 2 or not near(P):
            continue
        Z = np.asarray(dk.get("z"), float)
        R.tris(_wall(P, Z - 1.1, Z + 0.0), (120, 120, 128))
        R.tris(_wall(P, Z + 0.0, Z + 0.85), (150, 150, 158))
    for pr in mj.get("piers", []):
        x, y, z, w, h = pr
        if math.hypot(x - cx, y - cy) < radius:
            R.tris(_box(x, y, 0.0, h + math.pi / 2, max(w * 0.6, 2.0), 1.2, max(z - 1.1, 0.5)), (110, 110, 118))
    # buildings: real footprints extruded to their heights
    for b in mj.get("buildings", []):
        h = b[0]
        P = np.asarray(b[1:], float).reshape(-1, 2)
        if len(P) < 3 or not near(P):
            continue
        k = int(abs(P[0, 0] * 7 + P[0, 1] * 13)) % 5
        base = np.array([[92, 98, 110], [104, 108, 118], [112, 106, 100], [88, 96, 108], [118, 122, 132]][k], float)
        Pc = np.vstack([P, P[:1]])
        R.tris(_wall(Pc, np.zeros(len(Pc)), np.full(len(Pc), h)), base)
        c0 = P.mean(0)
        roof = np.asarray([[[c0[0], c0[1], h], [Pc[i, 0], Pc[i, 1], h], [Pc[i + 1, 0], Pc[i + 1, 1], h]]
                           for i in range(len(P))])
        R.tris(roof, base * 0.6, shade=False)
    # traffic
    for a in agents:
        kind, x, y, h, L, W, z, col = a
        if math.hypot(x - cx, y - cy) > radius:
            continue
        Hh = {"truck": 3.6, "bus": 3.2, "ped": 1.75, "bike": 1.6}.get(kind, 1.5)
        R.tris(_box(x, y, z + 0.05, h, L, W, Hh), col)
    if path is None:
        return np.clip(R.img, 0, 255).astype(np.uint8)
    R.save(path)
    return path


def agents_of(world):
    out = []
    for o in world.objs:
        if getattr(o, "dead", False):
            continue
        kind = getattr(o, "kind", "ped") if hasattr(o, "lane") else "ped"
        if o is world.ego:
            col = (60, 120, 255)
        elif kind == "ped":
            col = (240, 150, 60)
        elif kind == "bike":
            col = (80, 220, 120)
        elif kind in ("truck", "bus"):
            col = (90, 110, 200)
        else:
            col = (190, 190, 200)
        L = getattr(o, "length", 0.6)
        W = getattr(o, "width", 0.6)
        out.append((kind, o.x, o.y, o.h, L, W, world.z_of(o) if getattr(world, "elevated", False) else 0.0, col))
    return out


def cams_at(x, y, z, heading, mode, dist):
    hx, hy = math.cos(heading), math.sin(heading)
    out = []
    if mode in ("chase", "both"):
        out.append(("chase", Cam((x - hx * 14, y - hy * 14, z + 6.5), (x + hx * 30, y + hy * 30, z))))
    if mode in ("bird", "both"):
        out.append(("bird", Cam((x - hx * dist * 0.7, y - hy * dist * 0.7, z + dist * 0.75), (x, y, z))))
    if mode in ("top", "both"):
        out.append(("top", Cam((x - hx * 1.0, y - hy * 1.0, z + dist * 1.6), (x, y, z), fov=55)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="osm:charlotte_uptown")
    ap.add_argument("--at")
    ap.add_argument("--heading", type=float, default=None, help="degrees (0 = east, 90 = north)")
    ap.add_argument("--lane")
    ap.add_argument("--s", type=float, default=0.0)
    ap.add_argument("--mode", default="both")
    ap.add_argument("--dist", type=float, default=110.0)
    ap.add_argument("--sim")
    ap.add_argument("--ticks", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    from harness.session import Session
    s = Session(a.map, a.sim or "normal", seed=a.seed)
    m = s.world.map
    mj = s.map_json()["map"]
    D = getattr(m, "_overseer_drawn", None) or Drawn(mj)
    agents = ()
    if a.sim:
        for _ in range(a.ticks):
            s.step()
        agents = agents_of(s.world)
    if a.lane:
        ln = m.lanes[a.lane]
        x, y, h = ln.poly.at(min(a.s, ln.length))
        z = ln.z_at(min(a.s, ln.length))
    else:
        x, y = (float(q) for q in a.at.split(","))
        near = min(m.lanes.values(), key=lambda l: min(np.hypot(*(l.poly.pts - [x, y]).T)))
        i = int(np.argmin(np.hypot(*(near.poly.pts - [x, y]).T)))
        h = near.poly.hv[i] if a.heading is None else math.radians(a.heading)
        z = near.z_at(float(near.poly.s[i]))
    name = a.name or f"{int(x)}_{int(y)}"
    for tag, cam in cams_at(float(x), float(y), float(z), float(h), a.mode, a.dist):
        p = OUT / f"{name}_{tag}.png"
        render(mj, D, cam, p, agents)
        print(p)


if __name__ == "__main__":
    main()
