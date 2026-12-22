"""Learned multi-modal trajectory predictor: numpy-only inference.

Trained on real traffic (Argoverse 2 val, NGSIM, TGSIM; see learn/README.md) by
learn/train_predictor.py, which exports the weights to checkpoints/predictor.npz. This module must
never import torch: it runs inside the simulator loop.

Network (mirrored exactly by learn/model.py, checked by tests/test_learn.py):
  target features  = [hist/10 (21x2), valid (21), vel/10 (20x2), type one-hot (5)]       -> 108
  target encoder   = Linear-ReLU-Linear-ReLU                                               -> E
  neighbour encoder= same features per neighbour, Linear-ReLU-Linear-ReLU, max over K       -> Enb
  decoder          = [target, neighbours] Linear-ReLU-Linear-ReLU                          -> D
  heads            = trajectory residuals (M x 25 x 2, x10 m) added to a constant-velocity
                     prior, and M mode logits (softmax -> probabilities)
"""
from __future__ import annotations

import os

import numpy as np

from learn.common import FUT, HIST, K_NB, MODES, N_TYPES, NB_RADIUS, SIM_KIND

POS_SCALE = 10.0
OUT_SCALE = 10.0
TIMES = 0.2 * np.arange(1, FUT + 1)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(_ROOT, "checkpoints", "predictor.npz")


def cv_velocity(hist: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Velocity (B, 2) from the earliest valid point in the last 0.5 s to now (0 if none)."""
    B = hist.shape[0]
    idx = np.where(valid[:, HIST - 6:], np.arange(HIST - 6, HIST)[None, :], HIST - 1)
    j0 = idx.min(1)
    dt = np.maximum((HIST - 1 - j0) * 0.1, 0.1)
    v = (hist[:, -1] - hist[np.arange(B), j0]) / dt[:, None]
    return np.where((j0 < HIST - 1)[:, None], v, 0.0)


def features(hist: np.ndarray, valid: np.ndarray, typ: np.ndarray) -> np.ndarray:
    """hist (..., 21, 2) zeroed where invalid, valid (..., 21) bool, typ (...) int (-1 = none)."""
    v = valid.astype(np.float32)
    pos = hist * (v[..., None] / POS_SCALE)
    vm = v[..., 1:] * v[..., :-1]
    vel = (hist[..., 1:, :] - hist[..., :-1, :]) * (vm[..., None] * (10.0 / POS_SCALE))
    oh = (typ[..., None] == np.arange(N_TYPES)).astype(np.float32)
    lead = hist.shape[:-2]
    return np.concatenate([pos.reshape(*lead, -1), v, vel.reshape(*lead, -1), oh], -1).astype(np.float32)


def _relu(x):
    return np.maximum(x, 0.0, out=x)


class LearnedPredictor:
    def __init__(self, weights: dict[str, np.ndarray], meta: dict | None = None):
        self.w = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in weights.items()}
        self.meta = meta or {}
        self.modes = self.w["traj_b"].shape[0] // (FUT * 2)

    @classmethod
    def load(cls, path: str = DEFAULT_PATH) -> "LearnedPredictor | None":
        if not os.path.isabs(path) and not os.path.exists(path):
            path = os.path.join(_ROOT, path)
        if not os.path.exists(path):
            return None
        with np.load(path, allow_pickle=False) as z:
            w = {k: z[k] for k in z.files if not k.startswith("meta_")}
            meta = {k[5:]: z[k].tolist() for k in z.files if k.startswith("meta_")}
        return cls(w, meta)

    # ---- network in the agent frame -------------------------------------------------------------
    def forward_agent_frame(self, hist, valid, typ, nb, nb_valid, nb_type):
        """All inputs already in each target's agent frame (see learn/extract.py).

        hist (B,21,2), valid (B,21), typ (B,), nb (B,K,21,2), nb_valid (B,K,21), nb_type (B,K).
        Returns futures (B, M, 25, 2) in the agent frame and probabilities (B, M).
        """
        w = self.w
        B = hist.shape[0]
        hist = np.where(valid[..., None], hist, 0.0).astype(np.float32)
        nb = np.where(nb_valid[..., None], nb, 0.0).astype(np.float32)
        x = features(hist, valid, typ)
        e = _relu(x @ w["enc_w1"] + w["enc_b1"])
        e = _relu(e @ w["enc_w2"] + w["enc_b2"])
        K = nb.shape[1]
        if K:
            xn = features(nb, nb_valid, nb_type).reshape(B * K, -1)
            n = _relu(xn @ w["nb_w1"] + w["nb_b1"])
            n = _relu(n @ w["nb_w2"] + w["nb_b2"]).reshape(B, K, -1)
            present = (nb_type >= 0) & nb_valid[..., -1]
            n = np.where(present[..., None], n, 0.0).max(1)
        else:
            n = np.zeros((B, w["nb_w2"].shape[1]), np.float32)
        z = np.concatenate([e, n], 1)
        z = _relu(z @ w["dec_w1"] + w["dec_b1"])
        z = _relu(z @ w["dec_w2"] + w["dec_b2"])
        res = (z @ w["traj_w"] + w["traj_b"]).reshape(B, self.modes, FUT, 2) * OUT_SCALE
        logits = z @ w["cls_w"] + w["cls_b"]
        v = cv_velocity(hist, valid)
        prior = v[:, None, :] * TIMES[None, :, None]
        fut = prior[:, None] + res
        logits = logits - logits.max(1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(1, keepdims=True)
        return fut, p

    # ---- world-frame API for the planner ------------------------------------------------------
    def predict(self, hist_xy: np.ndarray, hist_valid: np.ndarray, kinds: list[str], cur_heading: np.ndarray,
                context_xy: np.ndarray | None = None, context_valid: np.ndarray | None = None,
                context_kinds: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Predict M=6 futures for N agents.

        hist_xy (N, 21, 2) world positions, oldest first at 10 Hz, last = now; hist_valid (N, 21) bool;
        kinds: "car"|"truck"|"bus"|"bike"|"ped"; cur_heading (N,) radians.
        Optional context_* (C, 21, 2)/(C, 21)/C kinds: extra agents (e.g. the ego) used only as
        neighbours. Every target also sees the other targets as neighbours (4 nearest within 50 m).
        Returns futures (N, M, 25, 2) world frame at t = 0.2 .. 5.0 s, probs (N, M) summing to 1.
        """
        hist_xy = np.asarray(hist_xy, np.float64)
        N = hist_xy.shape[0]
        if N == 0:
            return np.zeros((0, self.modes, FUT, 2)), np.zeros((0, self.modes))
        valid = np.asarray(hist_valid, bool).copy()
        valid[:, -1] = True  # the agent exists now
        typ = np.array([SIM_KIND.get(k, 0) for k in kinds], np.int64)
        h = np.asarray(cur_heading, np.float64)
        allx, allv, allt = hist_xy, valid, typ
        if context_xy is not None and len(context_xy):
            cv_ = np.asarray(context_valid, bool).copy()
            cv_[:, -1] = True
            allx = np.concatenate([hist_xy, np.asarray(context_xy, np.float64)], 0)
            allv = np.concatenate([valid, cv_], 0)
            allt = np.concatenate([typ, [SIM_KIND.get(k, 0) for k in context_kinds]])
        p0 = hist_xy[:, -1]  # (N, 2)
        c, s = np.cos(h), np.sin(h)

        def to_local(d, cc, ss):  # world offsets -> agent frame (x along heading)
            return np.stack([d[..., 0] * cc + d[..., 1] * ss, -d[..., 0] * ss + d[..., 1] * cc], -1)

        loc = to_local(hist_xy - p0[:, None], c[:, None], s[:, None])
        # neighbours: K nearest other agents (targets + context) present now within NB_RADIUS
        A = allx.shape[0]
        d = np.linalg.norm(allx[None, :, -1] - p0[:, None], axis=-1)  # (N, A)
        d[np.arange(N), np.arange(N)] = np.inf
        k = min(K_NB, A - 1)
        nb = np.zeros((N, K_NB, HIST, 2), np.float32)
        nbv = np.zeros((N, K_NB, HIST), bool)
        nbt = np.full((N, K_NB), -1, np.int64)
        if k > 0:
            order = np.argsort(d, 1)[:, :k]
            dk = np.take_along_axis(d, order, 1)
            ok = dk < NB_RADIUS
            rel = allx[order] - p0[:, None, None]  # (N, k, 21, 2)
            nloc = to_local(rel, c[:, None, None], s[:, None, None])
            nv = allv[order] & ok[..., None]
            nb[:, :k] = np.where(nv[..., None], nloc, 0.0)
            nbv[:, :k] = nv
            nbt[:, :k] = np.where(ok, allt[order], -1)
        fut, probs = self.forward_agent_frame(loc.astype(np.float32), valid, typ, nb, nbv, nbt)
        fx, fy = fut[..., 0].astype(np.float64), fut[..., 1].astype(np.float64)
        cc, ss = c[:, None, None], s[:, None, None]
        world = np.stack([fx * cc - fy * ss, fx * ss + fy * cc], -1) + p0[:, None, None]
        return world, probs.astype(np.float64)


def headings_from_xy(fut: np.ndarray, p0: np.ndarray, cur_heading: np.ndarray, min_step: float = 0.05):
    """Headings (N, M, 25) along predicted world-frame paths fut (N, M, 25, 2) starting from the current
    positions p0 (N, 2); keeps the previous heading where the agent moves less than min_step metres."""
    pts = np.concatenate([np.broadcast_to(np.asarray(p0, float)[:, None, None], fut[:, :, :1].shape), fut], 2)
    d = np.diff(pts, axis=2)
    step = np.linalg.norm(d, axis=-1)
    raw = np.arctan2(d[..., 1], d[..., 0])
    out = np.empty(fut.shape[:3])
    prev = np.broadcast_to(np.asarray(cur_heading, float)[:, None], fut.shape[:2])
    for t in range(fut.shape[2]):
        prev = np.where(step[:, :, t] > min_step, raw[:, :, t], prev)
        out[:, :, t] = prev
    return out


class HistoryBuffer:
    """10 Hz pose history per agent id, for LearnedPredictor.predict.

    Call push(t, ids, xy) every simulation step (any dt <= 0.1 s). Each 0.1 s tick keeps the first pose seen
    in it (the one closest to the tick boundary); the newest tick is overwritten by the latest pose, so
    get(ids, t)[0][:, -1] is the current position. get returns hist_xy (N, 21, 2), hist_valid (N, 21) ending at
    tick floor(t * 10).
    """

    def __init__(self, hz: float = 10.0, length: int = HIST):
        self.hz = hz
        self.length = length
        self.data: dict = {}  # id -> [ticks, pts, latest_tick, latest_xy]

    def _tick(self, t: float) -> int:
        return int(np.floor(t * self.hz + 1e-6))

    def push(self, t: float, ids, xy) -> None:
        tick = self._tick(t)
        xy = np.asarray(xy, float)
        for i, k in enumerate(ids):
            rec = self.data.setdefault(k, [[], [], None, None])
            ticks, pts = rec[0], rec[1]
            if not ticks or ticks[-1] != tick:
                ticks.append(tick)
                pts.append(xy[i].copy())
                if len(ticks) > self.length + 5:
                    del ticks[0], pts[0]
            rec[2], rec[3] = tick, xy[i].copy()

    def forget(self, alive_ids) -> None:
        alive = set(alive_ids)
        for k in [k for k in self.data if k not in alive]:
            del self.data[k]

    def get(self, ids, t: float):
        now = self._tick(t)
        n = len(ids)
        hist = np.zeros((n, self.length, 2))
        valid = np.zeros((n, self.length), bool)
        for i, k in enumerate(ids):
            if k not in self.data:
                continue
            ticks, pts, lt, lxy = self.data[k]
            for tk, p in zip(ticks, pts):
                j = tk - now + self.length - 1
                if 0 <= j < self.length:
                    hist[i, j] = p
                    valid[i, j] = True
            if lt == now:
                hist[i, -1] = lxy
        return hist, valid
