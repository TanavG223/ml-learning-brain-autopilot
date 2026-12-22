"""What the planner's answer would mean at the pedals and the steering wheel of a given car. Numbers only: these are
compared with what the human did, never sent anywhere."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Steering:
    """Steering wheel angle (deg, + left) = offset + (gain + slip * v²) * path curvature (1/m, + left).
    gain is about steering ratio * wheelbase in degrees; slip is what the tyres add with speed."""
    offset: float
    gain: float
    slip: float
    resid: float = float("nan")  # how well this formula repeats the human's own wheel (deg, rms)

    def wheel(self, curvature, v):
        return self.offset + (self.gain + self.slip * v * v) * curvature

    def curvature(self, wheel, v):
        return (wheel - self.offset) / (self.gain + self.slip * v * v)

    @classmethod
    def from_geometry(cls, wheelbase, ratio):
        return cls(0.0, math.degrees(1.0) * wheelbase * ratio, 0.0)

    @classmethod
    def fit(cls, wheel, curvature, v, wheelbase=2.65, ratio=16.0, known=None):
        """`known`: (gain, slip) of this car, fitted on many drives: then one drive only tells the offset. Otherwise fitted to a drive (where the car went for a given wheel angle). Too straight a drive says nothing about the
        gain: then only the offset is fitted and the gain comes from the car's geometry."""
        w, k, v = (np.asarray(a, float) for a in (wheel, curvature, v))
        ok = (v > 5.0) & np.isfinite(w) & np.isfinite(k) & (np.abs(k) < 0.05)
        w, k, v = w[ok], k[ok], v[ok]
        geo = cls.from_geometry(wheelbase, ratio)
        if len(w) < 50:
            return geo
        out = None if known is None else cls(float(np.median(w - (known[0] + known[1] * v * v) * k)), *known)
        if out is None and np.std(k * v * v) > 0.15:
            A = np.stack([np.ones_like(k), k, k * v * v], 1)
            for _ in range(3):  # (a few passes without the ticks that fit worst: lane changes, bumps)
                c, *_ = np.linalg.lstsq(A, w, rcond=None)
                e = np.abs(A @ c - w)
                keep = e <= np.quantile(e, 0.95) + 1e-9
                A, w, k, v = A[keep], w[keep], k[keep], v[keep]
            if 0.5 * geo.gain < c[1] < 2.0 * geo.gain:
                out = cls(float(c[0]), float(c[1]), float(c[2]))
        if out is None:
            out = cls(float(np.median(w - geo.gain * k)), geo.gain, 0.0)
        r = out.wheel(k, v) - w
        return cls(out.offset, out.gain, out.slip, float(np.sqrt(np.mean(r * r))))


def path_curvature(path, x, y, h, v):
    """Pure pursuit: the constant curvature (+ left) that takes the car onto the planned path a second or so ahead. None when the path is too short to say (standing still)."""
    p = np.asarray(path, float)
    if len(p) < 2:
        return None
    c, s = math.cos(h), math.sin(h)
    dx, dy = p[:, 0] - x, p[:, 1] - y
    lon, lat = dx * c + dy * s, -dx * s + dy * c
    look = min(max(1.0 * v, 5.0), 40.0)
    d = np.hypot(lon, lat)
    if d[-1] < look:
        if d[-1] < 4.0:
            return None
        look = float(d[-1])
    i = int(np.argmax(d >= look - 1e-9))
    if i > 0 and d[i] > d[i - 1]:
        f = (look - d[i - 1]) / (d[i] - d[i - 1])
        a, b = lon[i - 1] + f * (lon[i] - lon[i - 1]), lat[i - 1] + f * (lat[i] - lat[i - 1])
    else:
        a, b = lon[i], lat[i]
    return float(2.0 * b / max(a * a + b * b, 1e-6))
