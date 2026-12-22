"""Torch twin of learn/predictor.py (training only). Keep the two in lock-step: the parity test in
tests/test_learn.py runs both on the same inputs."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from learn.common import FUT, HIST, MODES, N_TYPES
from learn.predictor import OUT_SCALE, POS_SCALE

IN_DIM = HIST * 2 + HIST + (HIST - 1) * 2 + N_TYPES  # 108


def features_t(hist, valid, typ):
    v = valid.float()
    pos = hist * (v[..., None] / POS_SCALE)
    vm = v[..., 1:] * v[..., :-1]
    vel = (hist[..., 1:, :] - hist[..., :-1, :]) * (vm[..., None] * (10.0 / POS_SCALE))
    oh = (typ[..., None] == torch.arange(N_TYPES, device=typ.device)).float()
    lead = hist.shape[:-2]
    return torch.cat([pos.reshape(*lead, -1), v, vel.reshape(*lead, -1), oh], -1)


def cv_velocity_t(hist, valid):
    B = hist.shape[0]
    ar = torch.arange(HIST - 6, HIST, device=hist.device)
    idx = torch.where(valid[:, HIST - 6:], ar[None, :], torch.full_like(ar, HIST - 1)[None, :])
    j0 = idx.min(1).values
    dt = torch.clamp((HIST - 1 - j0).float() * 0.1, min=0.1)
    v = (hist[:, -1] - hist[torch.arange(B, device=hist.device), j0]) / dt[:, None]
    return torch.where((j0 < HIST - 1)[:, None], v, torch.zeros_like(v))


class Forecaster(nn.Module):
    def __init__(self, enc=256, nb=128, dec=512, modes=MODES, dropout=0.0):
        super().__init__()
        self.modes = modes
        self.drop = nn.Dropout(dropout)  # training only; identity at inference (numpy path has none)
        self.enc1, self.enc2 = nn.Linear(IN_DIM, enc), nn.Linear(enc, enc)
        self.nb1, self.nb2 = nn.Linear(IN_DIM, nb), nn.Linear(nb, nb)
        self.dec1, self.dec2 = nn.Linear(enc + nb, dec), nn.Linear(dec, dec)
        self.traj = nn.Linear(dec, modes * FUT * 2)
        self.cls = nn.Linear(dec, modes)
        self.register_buffer("times", 0.2 * torch.arange(1, FUT + 1, dtype=torch.float32))

    def forward(self, hist, valid, typ, nb, nb_valid, nb_type):
        B, K = hist.shape[0], nb.shape[1]
        hist = hist * valid[..., None].float()
        nb = nb * nb_valid[..., None].float()
        e = F.relu(self.enc2(F.relu(self.enc1(features_t(hist, valid, typ)))))
        xn = features_t(nb, nb_valid, nb_type).reshape(B * K, -1)
        n = F.relu(self.nb2(F.relu(self.nb1(xn)))).reshape(B, K, -1)
        present = (nb_type >= 0) & nb_valid[..., -1]
        n = (n * present[..., None].float()).max(1).values
        z = self.drop(F.relu(self.dec2(self.drop(F.relu(self.dec1(torch.cat([e, n], 1)))))))
        res = self.traj(z).reshape(B, self.modes, FUT, 2) * OUT_SCALE
        prior = cv_velocity_t(hist, valid)[:, None, :] * self.times[None, :, None]
        return prior[:, None] + res, self.cls(z)

    def export_npz(self, path, meta: dict):
        w = {}
        for name, lin in [("enc_w1", self.enc1), ("enc_w2", self.enc2), ("nb_w1", self.nb1), ("nb_w2", self.nb2),
                          ("dec_w1", self.dec1), ("dec_w2", self.dec2)]:
            w[name] = lin.weight.detach().cpu().numpy().T.astype(np.float32)
            w[name.replace("_w", "_b")] = lin.bias.detach().cpu().numpy().astype(np.float32)
        w["traj_w"] = self.traj.weight.detach().cpu().numpy().T.astype(np.float32)
        w["traj_b"] = self.traj.bias.detach().cpu().numpy().astype(np.float32)
        w["cls_w"] = self.cls.weight.detach().cpu().numpy().T.astype(np.float32)
        w["cls_b"] = self.cls.bias.detach().cpu().numpy().astype(np.float32)
        for k, v in meta.items():
            w["meta_" + k] = np.asarray(v)
        np.savez(path, **w)


def wta_loss(pred, logits, gt):
    """Winner-takes-all: Huber on the best mode (by ADE) + cross-entropy on choosing it."""
    err = torch.linalg.norm(pred - gt[:, None], dim=-1)  # (B, M, T)
    best = err.mean(-1).argmin(1)
    pb = pred[torch.arange(pred.shape[0], device=pred.device), best]
    reg = F.smooth_l1_loss(pb, gt, reduction="none").sum(-1).mean(-1)
    cls = F.cross_entropy(logits, best, reduction="none")
    return reg, cls
