"""The brain's own geometry: arc-length polylines for the lanes of the map it carries, and oriented
boxes. Written for the brain alone — the simulator has its own; nothing here is shared with it."""
from __future__ import annotations

import math

import numpy as np


def smoothstep5(t):
    """Quintic smoothstep: 0→1 with zero velocity and acceleration at both ends."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class Polyline:
    """A 2D polyline parameterised by arc length s."""

    __slots__ = ("pts", "s", "length", "hv", "kv")

    def __init__(self, pts):
        pts = np.asarray(pts, dtype=float)
        # drop duplicate consecutive points
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.hypot(*(np.diff(pts, axis=0).T)) > 1e-6
        pts = pts[keep]
        if len(pts) < 2:
            raise ValueError("polyline needs at least 2 distinct points")
        self.pts = pts
        d = np.diff(pts, axis=0)
        seg = np.hypot(d[:, 0], d[:, 1])
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])
        hd = np.arctan2(d[:, 1], d[:, 0])
        if len(hd) > 1 and float(np.abs(np.diff(hd)).max()) > np.pi:
            hd = np.unwrap(hd)
        # heading at vertices (unwrapped) for smooth interpolation
        hv = np.empty(len(pts))
        hv[0] = hd[0]
        hv[-1] = hd[-1]
        if len(hd) > 1:
            hv[1:-1] = 0.5 * (hd[:-1] + hd[1:])
        self.hv = hv
        # signed curvature at vertices
        if len(pts) > 2:
            self.kv = np.gradient(hv, self.s)
        else:
            self.kv = np.zeros(len(pts))

    def at(self, s):
        """Return (x, y, heading) at arc length s (scalar or array). Extrapolates linearly past the ends."""
        s_arr = np.asarray(s, dtype=float)
        sc = np.clip(s_arr, 0.0, self.length)
        x = np.interp(sc, self.s, self.pts[:, 0])
        y = np.interp(sc, self.s, self.pts[:, 1])
        h = np.interp(sc, self.s, self.hv)
        over = s_arr - sc  # nonzero beyond either end
        if np.any(over != 0):
            x = x + over * np.cos(h)
            y = y + over * np.sin(h)
        return x, y, h

    def curvature(self, s):
        return np.interp(np.clip(s, 0.0, self.length), self.s, self.kv)

    def project(self, x, y):
        """Return (s, signed lateral offset; +right) of the closest point. Brute force, fine for short lines."""
        p = self.pts
        a = p[:-1]
        d = p[1:] - a
        L2 = np.maximum((d * d).sum(1), 1e-12)
        t = np.clip(((x - a[:, 0]) * d[:, 0] + (y - a[:, 1]) * d[:, 1]) / L2, 0.0, 1.0)
        cx = a[:, 0] + t * d[:, 0]
        cy = a[:, 1] + t * d[:, 1]
        dist2 = (x - cx) ** 2 + (y - cy) ** 2
        i = int(np.argmin(dist2))
        s = self.s[i] + t[i] * math.sqrt(L2[i])
        # right of direction => negative cross product
        cross = d[i, 0] * (y - cy[i]) - d[i, 1] * (x - cx[i])
        return float(s), float(-np.sign(cross) * math.sqrt(dist2[i]))


def offset_points(pts, hv, d):
    """Offset points to the right by d (negative = left) using vertex headings."""
    pts = np.asarray(pts, float)
    nx = np.sin(hv)
    ny = -np.cos(hv)
    return np.stack([pts[:, 0] + d * nx, pts[:, 1] + d * ny], axis=1)


def rect_poly(cx, cy, h, l, w):
    """Corners of an oriented rectangle (counter-clockwise)."""
    c, s = math.cos(h), math.sin(h)
    hl, hw = l / 2.0, w / 2.0
    out = []
    for ax, ay in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw)):
        out.append((cx + ax * c - ay * s, cy + ax * s + ay * c))
    return out


def obb_overlap(a, b):
    """Separating-axis test for two oriented boxes given as (x, y, h, l, w)."""
    pa = rect_poly(*a)
    pb = rect_poly(*b)
    for poly in (pa, pb):
        for i in range(2):
            ex = poly[i + 1][0] - poly[i][0]
            ey = poly[i + 1][1] - poly[i][1]
            nx, ny = -ey, ex
            pa_proj = [px * nx + py * ny for px, py in pa]
            pb_proj = [px * nx + py * ny for px, py in pb]
            if max(pa_proj) < min(pb_proj) or max(pb_proj) < min(pa_proj):
                return False
    return True
