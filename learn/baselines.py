"""Kinematic baselines and forecasting metrics (numpy; agent frame, 10 Hz history)."""
from __future__ import annotations

import numpy as np

from learn.common import HIST
from learn.predictor import TIMES, cv_velocity


def constant_velocity(hist, valid):
    """(B, 25, 2): velocity from the last 0.5 s of history, held constant."""
    v = cv_velocity(hist, valid)
    return hist[:, -1][:, None] + v[:, None] * TIMES[None, :, None]


def constant_acceleration(hist, valid, window=21):
    """(B, 25, 2): least-squares fit p(t) = p_now + v t + a t^2 / 2 to the whole 2.0 s of valid history
    (falls back to constant velocity with < 3 points). The agent stops instead of reversing when the
    fitted acceleration opposes its velocity (the usual 'clamped' CA)."""
    B = hist.shape[0]
    t = (np.arange(HIST) - (HIST - 1)) * 0.1
    w = valid[:, -window:].astype(np.float64)
    tt = t[-window:]
    dp = hist[:, -window:] - hist[:, -1:]  # (B, W, 2)
    # normal equations for [v, a] with basis [t, t^2/2], weighted by validity
    b1, b2 = tt, 0.5 * tt ** 2
    A11 = (w * b1 * b1).sum(1)
    A12 = (w * b1 * b2).sum(1)
    A22 = (w * b2 * b2).sum(1)
    r1 = (w[..., None] * b1[None, :, None] * dp).sum(1)
    r2 = (w[..., None] * b2[None, :, None] * dp).sum(1)
    det = A11 * A22 - A12 ** 2
    ok = (w.sum(1) >= 3) & (np.abs(det) > 1e-9)
    det = np.where(ok, det, 1.0)
    v = (A22[:, None] * r1 - A12[:, None] * r2) / det[:, None]
    a = (-A12[:, None] * r1 + A11[:, None] * r2) / det[:, None]
    v_cv = cv_velocity(hist, valid)
    v = np.where(ok[:, None], v, v_cv)
    a = np.where(ok[:, None], a, 0.0)
    av = (a * v).sum(1)
    t_stop = np.where(av < 0, -(v * v).sum(1) / np.where(av < 0, av, -1.0), np.inf)
    tc = np.minimum(TIMES[None, :], t_stop[:, None])  # (B, 25)
    return hist[:, -1][:, None] + v[:, None] * tc[..., None] + 0.5 * a[:, None] * tc[..., None] ** 2


def forecast_metrics(pred, probs, gt, miss_m=2.0):
    """pred (B, M, 25, 2), probs (B, M) or None, gt (B, 25, 2) -> dict of per-sample arrays."""
    if pred.ndim == 3:
        pred = pred[:, None]
    err = np.linalg.norm(pred - gt[:, None], axis=-1)  # (B, M, T)
    ade = err.mean(-1)
    fde = err[..., -1]
    best = fde.argmin(1)  # minFDE mode (AV2 convention: minADE is reported for the minFDE mode)
    r = np.arange(len(gt))
    out = {
        "minADE": ade[r, best],
        "minFDE": fde[r, best],
        "MR": (fde[r, best] > miss_m).astype(np.float64),
    }
    top = probs.argmax(1) if probs is not None else np.zeros(len(gt), int)
    out["top1ADE"] = ade[r, top]
    out["top1FDE"] = fde[r, top]
    if probs is not None:
        p = np.clip(probs[r, best], 1e-6, 1.0)
        out["brierFDE"] = fde[r, best] + (1 - p) ** 2  # AV2 brier-minFDE
    return out
