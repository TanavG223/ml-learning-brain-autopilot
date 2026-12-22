"""Small motion formulas the brain uses: car-following acceleration (IDM) and path curvature."""
from __future__ import annotations

import math

import numpy as np


def idm_accel(v, v0, gap, dv, amax, bcomf, s0, T):
    free = 1.0 - (v / max(v0, 0.1)) ** 4
    if gap is None:
        return amax * free
    sstar = s0 + max(0.0, v * T + v * dv / (2.0 * math.sqrt(amax * bcomf)))
    return amax * (free - (sstar / max(gap, 0.1)) ** 2)


def _dheading(ph):
    """Heading change from point to point along a path (unwrapped only where it passes through ±π)."""
    dh = np.diff(ph)
    if len(dh) and float(np.abs(dh).max()) > math.pi:
        dh = np.diff(np.unwrap(ph))
    return dh


def path_curvature(ph, ps):
    dh = _dheading(ph)
    ds = np.maximum(np.diff(ps), 0.5)
    k = np.abs(dh / ds)
    return np.append(k, k[-1] if len(k) else 0.0)
