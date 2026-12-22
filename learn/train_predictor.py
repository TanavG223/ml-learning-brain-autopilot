"""Train the multi-modal forecaster and export numpy weights.

    uv run --group learn python -m learn.extract              # once: builds runs/learn_cache
    uv run --group learn python -m learn.train_predictor      # ~8 min on an M5 Pro (MPS); shipped config
    uv run --group learn python -m learn.evaluate             # metrics on the held-out test split

Writes checkpoints/predictor.pt (torch state) and checkpoints/predictor.npz (numpy inference),
plus runs/predictor_train/<run>/log.jsonl.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

from learn.common import N_TYPES, TYPE_NAMES
from learn.model import Forecaster, wta_loss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "runs", "learn_cache")
KEYS = ["hist", "hist_valid", "fut", "type", "nb", "nb_valid", "nb_type"]
SOURCE_W = {"av2_val": 1.0, "ngsim": 0.5, "tgsim": 0.6}
CLASS_W = np.array([1.0, 3.0, 8.0, 3.0, 4.0])  # vehicle, large, cyclist, pedestrian, motorcycle


def load_split(split_code: int, sources=("av2_val", "ngsim", "tgsim"), max_per_source=None, seed=0):
    rng = np.random.default_rng(seed)
    parts = {k: [] for k in KEYS + ["source", "focal", "scen_hash", "speed0"]}
    for si, src in enumerate(sources):
        files = sorted(glob.glob(os.path.join(CACHE, src, "*.npz")))
        for f in files:
            with np.load(f) as z:
                m = z["split"] == split_code
                for k in KEYS + ["focal", "scen_hash", "speed0"]:
                    parts[k].append(z[k][m])
                parts["source"].append(np.full(m.sum(), si, np.int8))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    if max_per_source:
        keep = []
        for si in range(len(sources)):
            idx = np.flatnonzero(out["source"] == si)
            if len(idx) > max_per_source:
                idx = rng.choice(idx, max_per_source, replace=False)
            keep.append(idx)
        keep = np.sort(np.concatenate(keep))
        out = {k: v[keep] for k, v in out.items()}
    out["sources"] = list(sources)
    return out


def to_dev(d, dev):
    t = {}
    for k in KEYS:
        a = d[k]
        if a.dtype == np.int8:
            a = a.astype(np.int64)
        t[k] = torch.from_numpy(a).to(dev)
    return t


@torch.no_grad()
def evaluate_t(model, T, bs=8192):
    model.eval()
    n = T["fut"].shape[0]
    ade, fde = [], []
    for i in range(0, n, bs):
        sl = slice(i, i + bs)
        pred, _ = model(T["hist"][sl], T["hist_valid"][sl], T["type"][sl], T["nb"][sl], T["nb_valid"][sl],
                        T["nb_type"][sl])
        err = torch.linalg.norm(pred - T["fut"][sl][:, None], dim=-1)
        f = err[..., -1]
        b = f.argmin(1)
        r = torch.arange(len(b), device=b.device)
        ade.append(err.mean(-1)[r, b].cpu())
        fde.append(f[r, b].cpu())
    model.train()
    ade, fde = torch.cat(ade).numpy(), torch.cat(fde).numpy()
    typ = T["type"].cpu().numpy()
    res = {}
    for c in range(N_TYPES):
        m = typ == c
        if m.any():
            res[TYPE_NAMES[c]] = (float(ade[m].mean()), float(fde[m].mean()), float((fde[m] > 2).mean()))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--epoch-size", type=int, default=600_000)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--budget-min", type=float, default=35.0, help="stop training after this many minutes")
    ap.add_argument("--out", default=os.path.join(ROOT, "checkpoints", "predictor"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--cyc-w", type=float, default=4.0, help="sampling weight multiplier for cyclists")
    ap.add_argument("--mirror", type=float, default=0.3,
                    help="probability of mirroring a training sample left/right (y -> -y)")
    ap.add_argument("--width", type=int, nargs=3, default=[384, 192, 1024], metavar=("ENC", "NB", "DEC"))
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    t0 = time.time()
    tr = load_split(0)
    va = load_split(1, max_per_source=40_000)
    print(f"[train] loaded train {len(tr['type'])} val {len(va['type'])} in {time.time() - t0:.0f}s", flush=True)
    for si, s in enumerate(tr["sources"]):
        print(f"  {s}: train per class {np.bincount(tr['type'][tr['source'] == si], minlength=N_TYPES)}")
    cw = CLASS_W.copy()
    cw[2] = a.cyc_w
    w = cw[tr["type"]] * np.array([SOURCE_W[s] for s in tr["sources"]])[tr["source"]]
    w = w / w.sum()
    T, V = to_dev(tr, dev), to_dev(va, dev)
    model = Forecaster(*a.width, dropout=a.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = a.epoch_size // a.bs
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))
    run_dir = os.path.join(ROOT, "runs", "predictor_train", os.path.basename(os.path.dirname(a.out + ".x"))
                           + "_" + os.path.basename(a.out))
    os.makedirs(run_dir, exist_ok=True)
    log = open(os.path.join(run_dir, "log.jsonl"), "w")
    json.dump(vars(a), open(os.path.join(run_dir, "args.json"), "w"), indent=1)
    best, best_state, step = float("inf"), None, 0
    for ep in range(a.epochs):
        te = time.time()
        idx = torch.from_numpy(rng.choice(len(w), size=steps_per_epoch * a.bs, p=w)).to(dev)
        tot_reg = tot_cls = 0.0
        for b in range(steps_per_epoch):
            bi = idx[b * a.bs:(b + 1) * a.bs]
            hist, nb, fut = T["hist"][bi], T["nb"][bi], T["fut"][bi]
            if a.mirror > 0:
                sgn = torch.where(torch.rand(len(bi), device=dev) < a.mirror, -1.0, 1.0)
                flip = torch.stack([torch.ones_like(sgn), sgn], -1)  # (B, 2)
                hist, fut = hist * flip[:, None], fut * flip[:, None]
                nb = nb * flip[:, None, None]
            pred, logits = model(hist, T["hist_valid"][bi], T["type"][bi], nb, T["nb_valid"][bi], T["nb_type"][bi])
            reg, cls = wta_loss(pred, logits, fut)
            loss = reg.mean() + 0.5 * cls.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            if b % 100 == 0:
                tot_reg += float(reg.mean().detach())
                tot_cls += float(cls.mean().detach())
        res = evaluate_t(model, V)
        # selection score: class-balanced minFDE6 over the three classes the task cares about
        score = float(np.mean([res[c][1] for c in ("vehicle", "pedestrian", "cyclist") if c in res]))
        n_log = max(1, steps_per_epoch // 100 + (steps_per_epoch % 100 > 0))
        rec = {"epoch": ep, "reg": tot_reg / n_log, "cls": tot_cls / n_log, "val": res, "score": score,
               "lr": sched.get_last_lr()[0], "epoch_s": time.time() - te, "elapsed_min": (time.time() - t0) / 60}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[train] ep {ep} reg {rec['reg']:.3f} cls {rec['cls']:.3f} score {score:.3f} "
              + " ".join(f"{k}:{v[0]:.2f}/{v[1]:.2f}" for k, v in res.items())
              + f" ({rec['epoch_s']:.0f}s)", flush=True)
        if score < best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (time.time() - t0) / 60 > a.budget_min:
            print("[train] time budget reached", flush=True)
            break
    model.load_state_dict(best_state)
    model = model.cpu()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(model.state_dict(), a.out + ".pt")
    meta = {"version": 1, "trained": time.strftime("%Y-%m-%d"), "val_score_minFDE6": best,
            "sources": ",".join(tr["sources"]), "n_train": int(len(tr["type"])), "epochs_run": ep + 1,
            "width": ",".join(map(str, a.width)), "dropout": a.dropout, "cyc_w": a.cyc_w, "mirror": a.mirror}
    model.export_npz(a.out + ".npz", meta)
    print(f"[train] best val score {best:.3f}; wrote {a.out}.npz in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
