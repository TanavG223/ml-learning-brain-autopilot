"""Vectorised per-track kinematics shared by the NGSIM / TGSIM converters.

Input arrays must be sorted by (track key, time).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def segment_tracks(key: np.ndarray, t: np.ndarray, max_gap_s: float) -> np.ndarray:
    """Boolean 'segment start' mask: new key, or a time gap > max_gap_s
    (or a non-increasing time stamp)."""
    new_key = np.r_[True, key[1:] != key[:-1]]
    dt = np.r_[np.inf, np.diff(t)]
    return new_key | (dt > max_gap_s) | (dt <= 0)


def rolling_mean(values: np.ndarray, seg_id: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return values.astype(np.float64)
    s = pd.Series(values, dtype="float64")
    return (s.groupby(seg_id).rolling(win, center=True, min_periods=1).mean()
            .reset_index(level=0, drop=True).sort_index().to_numpy())


def velocity(t, x, y, starts, smooth_win: int = 1):
    """Central-difference velocity (one-sided at segment ends, 0 for
    single-sample segments), then a centred moving average of the velocity
    over `smooth_win` samples within each segment (damps position noise
    without the edge bias of smoothing positions)."""
    seg = np.cumsum(starts) - 1
    ends = np.r_[starts[1:], True]
    i = np.arange(len(t))
    ip = np.where(starts, i, i - 1)
    inx = np.where(ends, i, i + 1)
    dt = t[inx] - t[ip]
    with np.errstate(invalid="ignore", divide="ignore"):
        vx = np.where(dt > 0, (x[inx] - x[ip]) / dt, 0.0)
        vy = np.where(dt > 0, (y[inx] - y[ip]) / dt, 0.0)
    return rolling_mean(vx, seg, smooth_win), rolling_mean(vy, seg, smooth_win)


def heading_from_velocity(vx, vy, starts, min_speed) -> np.ndarray:
    """atan2(vy, vx) where speed > min_speed (scalar or per-row array);
    elsewhere carried from the nearest moving sample of the same segment."""
    seg = np.cumsum(starts) - 1
    speed = np.hypot(vx, vy)
    h = pd.Series(np.where(speed > min_speed, np.arctan2(vy, vx), np.nan))
    return h.groupby(seg).transform(lambda s: s.ffill().bfill()).to_numpy()
