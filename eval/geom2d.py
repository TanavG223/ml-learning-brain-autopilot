"""Independent oriented-box geometry for the auditors (deliberately does NOT import sim.geometry).

Boxes are (x, y, h, length, width) with length along heading h (CCW from +x), centred on (x, y).
"""
from __future__ import annotations

import math

import numpy as np

_SIGNS = np.array([[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]])  # CCW in body frame


def corners(x, y, h, l, w):
    """(4, 2) corner array of one box."""
    c, s = math.cos(h), math.sin(h)
    bx = _SIGNS[:, 0] * l
    by = _SIGNS[:, 1] * w
    return np.stack([x + bx * c - by * s, y + bx * s + by * c], axis=1)


def corners_many(B):
    """B: (n, 5) array of boxes -> (n, 4, 2) corners."""
    B = np.asarray(B, float).reshape(-1, 5)
    c, s = np.cos(B[:, 2])[:, None], np.sin(B[:, 2])[:, None]
    bx = _SIGNS[None, :, 0] * B[:, 3:4]
    by = _SIGNS[None, :, 1] * B[:, 4:5]
    X = B[:, 0:1] + bx * c - by * s
    Y = B[:, 1:2] + bx * s + by * c
    return np.stack([X, Y], axis=2)


def sat_overlap_many(a, B, eps=0.0):
    """Exact separating-axis overlap of box `a` against each box in B (n, 5). Returns bool (n,).

    Touching (zero-area contact) counts as overlap when eps == 0. A positive eps requires the boxes to
    interpenetrate by more than eps on every axis (used to ignore float noise)."""
    B = np.asarray(B, float).reshape(-1, 5)
    if len(B) == 0:
        return np.zeros(0, bool)
    A = corners(*a)[None]  # (1, 4, 2)
    C = corners_many(B)  # (n, 4, 2)
    ha = a[2]
    axes_a = np.array([[math.cos(ha), math.sin(ha)], [-math.sin(ha), math.cos(ha)]])  # (2, 2)
    axes_b = np.stack([np.stack([np.cos(B[:, 2]), np.sin(B[:, 2])], 1),
                       np.stack([-np.sin(B[:, 2]), np.cos(B[:, 2])], 1)], 1)  # (n, 2, 2)
    axes = np.concatenate([np.broadcast_to(axes_a, (len(B), 2, 2)), axes_b], axis=1)  # (n, 4, 2)
    pa = np.einsum("nkd,ncd->nkc", axes, np.broadcast_to(A, C.shape))  # (n, 4 axes, 4 corners)
    pb = np.einsum("nkd,ncd->nkc", axes, C)
    sep = (pa.max(2) < pb.min(2) + eps) | (pb.max(2) < pa.min(2) + eps)
    return ~sep.any(1)


def _pt_seg_dist(P, A, B):
    """P (..., 2), A/B (..., 2) broadcastable -> distance from P to segment AB."""
    ab = B - A
    t = np.clip(((P - A) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    q = A + t[..., None] * ab
    return np.hypot(*(P - q).transpose(-1, *range(P.ndim - 1)))


def gap_many(a, B):
    """Exact min distance between box a and each box in B (0 where they overlap)."""
    B = np.asarray(B, float).reshape(-1, 5)
    if len(B) == 0:
        return np.zeros(0)
    A = corners(*a)  # (4, 2)
    C = corners_many(B)  # (n, 4, 2)
    An = np.roll(A, -1, 0)
    Cn = np.roll(C, -1, 1)
    # A's corners vs C's edges: (n, 4 corners, 4 edges)
    d1 = _pt_seg_dist(A[None, :, None, :], C[:, None, :, :], Cn[:, None, :, :])
    d2 = _pt_seg_dist(C[:, :, None, :], A[None, None, :, :], An[None, None, :, :])
    g = np.minimum(d1.min((1, 2)), d2.min((1, 2)))
    g[sat_overlap_many(a, B)] = 0.0
    return g


def penetration_many(a, B):
    """Minimum penetration depth (SAT overlap along the best axis); 0 if separated."""
    B = np.asarray(B, float).reshape(-1, 5)
    if len(B) == 0:
        return np.zeros(0)
    A = corners(*a)[None]
    C = corners_many(B)
    ha = a[2]
    axes_a = np.array([[math.cos(ha), math.sin(ha)], [-math.sin(ha), math.cos(ha)]])
    axes_b = np.stack([np.stack([np.cos(B[:, 2]), np.sin(B[:, 2])], 1),
                       np.stack([-np.sin(B[:, 2]), np.cos(B[:, 2])], 1)], 1)
    axes = np.concatenate([np.broadcast_to(axes_a, (len(B), 2, 2)), axes_b], axis=1)
    pa = np.einsum("nkd,ncd->nkc", axes, np.broadcast_to(A, C.shape))
    pb = np.einsum("nkd,ncd->nkc", axes, C)
    ov = np.minimum(pa.max(2), pb.max(2)) - np.maximum(pa.min(2), pb.min(2))
    return np.maximum(ov.min(1), 0.0)
