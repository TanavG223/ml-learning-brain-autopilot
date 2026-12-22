"""Deterministic safety checks. Nothing here is learned, so nothing here can hallucinate."""
from __future__ import annotations

import numpy as np

from planner.predict import TIMES

# Responsibility-Sensitive Safety (Shalev-Shwartz et al., 2017) longitudinal parameters
RSS_RHO = 0.5  # response time (s)
RSS_A_ACCEL = 2.0  # max accel of rear car during response time
RSS_B_MIN = 4.0  # min braking the rear car is guaranteed to apply
RSS_B_MAX = 8.0  # max braking the front car could apply


def rss_min_gap(v_rear: float, v_front: float, rho=RSS_RHO, a_acc=RSS_A_ACCEL, b_min=RSS_B_MIN, b_max=RSS_B_MAX):
    """Minimum safe longitudinal gap (bumper to bumper) for a rear car behind a front car."""
    v_resp = v_rear + rho * a_acc
    d = v_rear * rho + 0.5 * a_acc * rho * rho + v_resp * v_resp / (2 * b_min) - v_front * v_front / (2 * b_max)
    return max(d, 0.0)


def ego_circles(EX, EY, EH, length, width, n=4):
    """Cover the ego footprint with n circles along its length."""
    offs = -length / 2 + (length / n) * (np.arange(n) + 0.5)
    r = float(np.hypot(length / (2 * n), width / 2))
    cx = EX[..., None] + offs * np.cos(EH)[..., None]
    cy = EY[..., None] + offs * np.sin(EH)[..., None]
    return cx, cy, r


def collision_check_oriented(EX, EY, EH, length, width, packed, keep_mask):
    """
    Space-time collision check of C candidate ego trajectories (C, K) against H agent hypotheses.
    keep_mask: (C,) True for candidates that stay in lane (they ignore aligned agents behind us:
    those are responsible for keeping their distance).
    Returns (first_k (C,), hyp_index (C,)); first_k == K means collision-free.
    """
    HX, HY, M, R, m0, m1, exempt = packed
    C, K = EX.shape
    if HX.shape[0] == 0:
        return np.full(C, K), np.full(C, -1)
    ecx, ecy, er = ego_circles(EX, EY, EH, length, width)  # (C, K, 4)
    dx = ecx[:, None, :, :, None] - HX[None, :, :, None, :]  # (C, H, K, 4, NC)
    dy = ecy[:, None, :, :, None] - HY[None, :, :, None, :]
    thr = er + R[:, None] + m0[:, None] + m1[:, None] * TIMES[None, :]  # (H, K)
    hit = (dx * dx + dy * dy) < (thr[None, :, :, None, None] ** 2)
    hit &= M[None, :, :, None, :]
    hit = hit.any(axis=(3, 4))  # (C, H, K)
    hit[np.ix_(keep_mask, exempt)] = False
    any_h = hit.any(axis=1)  # (C, K)
    first_k = np.where(any_h.any(axis=1), any_h.argmax(axis=1), K)
    hyp_idx = np.full(C, -1)
    for c in np.nonzero(first_k < K)[0]:
        hyp_idx[c] = int(np.argmax(hit[c, :, first_k[c]]))
    return first_k, hyp_idx


def body_gap(ex, ey, eh, el, ew, hx, hy, hh, hl, hw):
    """Room between two rectangles (m; negative: how far they overlap). Arrays broadcast together.
    Exact where a corner of one faces a side of the other; never more than the true distance."""
    dx, dy = hx - ex, hy - ey
    best = None
    for ang in (eh, eh + np.pi / 2, hh, hh + np.pi / 2):
        dist = np.abs(dx * np.cos(ang) + dy * np.sin(ang))
        r1 = 0.5 * el * np.abs(np.cos(eh - ang)) + 0.5 * ew * np.abs(np.sin(eh - ang))
        r2 = 0.5 * hl * np.abs(np.cos(hh - ang)) + 0.5 * hw * np.abs(np.sin(hh - ang))
        g = dist - r1 - r2
        best = g if best is None else np.maximum(best, g)
    return best


# ---------------------------------------------------------------------------------- when there is no safe plan
FIRM = 3.0  # m/s²: a stop everybody behind can follow
FULL = 8.0  # m/s²: all the brakes have
HOLD = -1.5  # standing: keep the brake on


def last_resort_accel(a_planned: float, accelerating_out: bool) -> float:
    """Every candidate the planner looked at touches something. Whatever it picked as the least bad one, take
    all the energy out that the brakes can — unless the pick is to get out of the way of somebody coming
    from behind or the side, where braking is what gets us hit."""
    return float(a_planned) if accelerating_out else -FULL


def plan_fault(out, a_min=-10.0, a_max=6.0):
    """What is wrong with an answer of the planner (None: nothing). It must be something a car can do."""
    if not isinstance(out, dict) or not isinstance(out.get("control"), dict):
        return "no answer"
    c = out["control"]
    for k, lo, hi in (("a_cmd", a_min, a_max), ("d_bias", -4.0, 4.0)):
        v = c.get(k)
        if not isinstance(v, (int, float, np.floating)) or not np.isfinite(v):
            return f"{k} is not a number"
        if not lo <= v <= hi:
            return f"{k} = {v:.1f} is not something a car can do"
    path = (out.get("plan") or {}).get("path")
    if path and not np.isfinite(np.asarray(path, float)).all():
        return "the path is not made of numbers"
    return None


class MinimalRisk:
    """The way out when there is no plan to follow: the planner failed, answered nonsense, or the pictures of
    the road stopped coming. Uses nothing of the planner's: our own speed and what was last seen ahead.

    * stay on the path we were on, start nothing new (no lane change, no offset change), hazard lights on;
    * brake firmly, not flat out — whoever is behind has to be able to follow — and flat out only if what was
      last seen ahead needs it;
    * once standing, stay standing;
    * hand back only after the planner has been well for `healthy_s`; if it was gone longer than `latch_s`
      (or for the third time in a minute), not before we have come to a stop.
    """

    def __init__(self, healthy_s=1.0, latch_s=1.0, stale_frames=3):
        self.healthy_s, self.latch_s, self.stale_frames = healthy_s, latch_s, stale_frames
        self.since = None  # when it took over
        self.reason = None
        self._well_since = None
        self._latched = False
        self._taken = []  # times it took over
        self._t = None
        self._same = 0

    def frame_fault(self, t: float):
        """Pictures that stopped moving on are not pictures of now."""
        self._same = self._same + 1 if self._t is not None and t <= self._t else 0
        self._t = t
        return "the sensor frame is stuck" if self._same >= self.stale_frames else None

    def active(self, t: float, v: float, fault) -> bool:
        """Is the fallback driving at this tick? `fault`: what is wrong now (None: nothing)."""
        if fault is not None:
            if self.since is None:
                self.since = t
                self._taken = [q for q in self._taken if t - q < 60.0] + [t]
                self._latched = len(self._taken) >= 3
            self.reason = fault
            self._well_since = None
        elif self.since is not None and self._well_since is None:
            self._well_since = t
        if self.since is None:
            return False
        if t - self.since > self.latch_s and self._well_since is None:
            self._latched = True
        if v < 0.1:
            self._latched = False
        if self._well_since is not None and t - self._well_since >= self.healthy_s and not self._latched:
            self.since = self.reason = self._well_since = None
            return False
        return True

    @staticmethod
    def accel(v: float, ahead=()) -> float:
        """Braking for a speed and the (gap bumper to bumper, its speed along our way) seen ahead."""
        if v < 0.1:
            return HOLD
        need = FIRM
        for gap, vo in ahead:
            vo = max(vo, 0.0)
            if vo >= v:
                continue
            room = gap - 1.0 - v * 0.1 + vo * vo / (2.0 * FULL)  # it may brake flat out itself
            need = max(need, v * v / (2.0 * room) if room > 0.1 else FULL)
        return -min(need, FULL)


def seen_ahead(frame, half_width=1.4, reach=120.0):
    """(gap, speed along our heading) of everything a sensor frame shows straight ahead of our car."""
    e = frame["ego"]
    c, s = np.cos(e["h"]), np.sin(e["h"])
    out = []
    for r in frame["objects"]:
        if r["c"] == "ego":
            continue
        x, y, h, _, l, w, vx, vy = r["a"][:8]
        dx, dy = x - e["x"], y - e["y"]
        lon, lat = dx * c + dy * s, -dx * s + dy * c
        rel = h - e["h"]
        hl = 0.5 * (l * abs(np.cos(rel)) + w * abs(np.sin(rel)))
        hw = 0.5 * (l * abs(np.sin(rel)) + w * abs(np.cos(rel)))
        if 0.0 < lon < reach and abs(lat) < half_width + hw:
            out.append((float(lon - hl - e["length"] / 2), float(vx * c + vy * s)))
    return out
