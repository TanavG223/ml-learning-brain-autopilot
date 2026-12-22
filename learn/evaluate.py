"""Evaluate checkpoints/predictor.npz (numpy inference path) against constant-velocity and
constant-acceleration baselines on the held-out test split.

    uv run --group learn python -m learn.evaluate [--ckpt checkpoints/predictor.npz] [--split test]

Writes runs/predictor_eval/metrics.json and metrics.md. Also benchmarks predict() for N=40.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from learn.baselines import constant_acceleration, constant_velocity, forecast_metrics
from learn.common import N_TYPES, TYPE_NAMES
from learn.predictor import LearnedPredictor
from learn.train_predictor import load_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASS_ROWS = [("vehicle", [0]), ("large (bus/truck)", [1]), ("cyclist", [2]), ("pedestrian", [3]),
              ("motorcycle", [4])]


def run_model(pred: LearnedPredictor, d, bs=4096):
    n = len(d["type"])
    F, P = [], []
    for i in range(0, n, bs):
        sl = slice(i, i + bs)
        f, p = pred.forward_agent_frame(d["hist"][sl], d["hist_valid"][sl], d["type"][sl].astype(np.int64),
                                        d["nb"][sl], d["nb_valid"][sl], d["nb_type"][sl].astype(np.int64))
        F.append(f.astype(np.float32))
        P.append(p.astype(np.float32))
    return np.concatenate(F), np.concatenate(P)


def cluster_bootstrap_diff(a, b, groups, n_boot=300, seed=0):
    """95% CI of mean(a) - mean(b), resampling whole scenarios."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    sa = np.bincount(inv, weights=a, minlength=len(ug))
    sb = np.bincount(inv, weights=b, minlength=len(ug))
    cnt = np.bincount(inv, minlength=len(ug)).astype(float)
    diffs = []
    for _ in range(n_boot):
        k = rng.integers(0, len(ug), len(ug))
        diffs.append(sa[k].sum() / cnt[k].sum() - sb[k].sum() / cnt[k].sum())
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def table(d, mets, subset_mask, title, ci=False):
    rows = []
    md = [f"\n#### {title}\n",
          "| class | n | model minADE6 | model minFDE6 | model MR6 | model top-1 ADE / FDE | CV ADE / FDE / MR | "
          "CA ADE / FDE / MR |" + (" minFDE6 - CV FDE, 95% CI |" if ci else ""),
          "|---|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if ci else "")]
    for name, cls in CLASS_ROWS:
        m = subset_mask & np.isin(d["type"], cls)
        n = int(m.sum())
        if n == 0:
            continue
        r = {"class": name, "n": n}
        for meth in ("model", "cv", "ca"):
            for k, v in mets[meth].items():
                r[f"{meth}_{k}"] = float(v[m].mean())
        line = (f"| {name} | {n} | {r['model_minADE']:.2f} | {r['model_minFDE']:.2f} | {r['model_MR']:.3f} | "
                f"{r['model_top1ADE']:.2f} / {r['model_top1FDE']:.2f} | "
                f"{r['cv_minADE']:.2f} / {r['cv_minFDE']:.2f} / {r['cv_MR']:.3f} | "
                f"{r['ca_minADE']:.2f} / {r['ca_minFDE']:.2f} / {r['ca_MR']:.3f} |")
        if ci:
            lo, hi = cluster_bootstrap_diff(mets["model"]["minFDE"][m], mets["cv"]["minFDE"][m], d["scen_hash"][m])
            r["minFDE_minus_cv_ci95"] = [lo, hi]
            line += f" {lo:+.2f} .. {hi:+.2f} |"
        md.append(line)
        rows.append(r)
    return rows, md


def bench(pred: LearnedPredictor, n=40, reps=300):
    rng = np.random.default_rng(0)
    h = rng.uniform(-np.pi, np.pi, n)
    sp = rng.uniform(0, 15, n)
    t = (np.arange(21) - 20) * 0.1
    p0 = rng.uniform(-60, 60, (n, 2))
    hist = p0[:, None] + (sp * t[:, None]).T[..., None] * np.stack([np.cos(h), np.sin(h)], -1)[:, None]
    valid = np.ones((n, 21), bool)
    valid[: n // 4, :8] = False
    kinds = (["car"] * 30 + ["truck"] * 3 + ["bike"] * 3 + ["ped"] * 4)[:n]
    for _ in range(20):
        pred.predict(hist, valid, kinds, h)
    ts = []
    for _ in range(reps):
        a = time.perf_counter()
        pred.predict(hist, valid, kinds, h)
        ts.append(time.perf_counter() - a)
    ts = np.array(ts) * 1e3
    return {"N": n, "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)),
            "max_ms": float(ts.max())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "predictor.npz"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "predictor_eval"))
    a = ap.parse_args(argv)
    pred = LearnedPredictor.load(a.ckpt)
    assert pred is not None, f"no checkpoint at {a.ckpt}"
    d = load_split({"val": 1, "test": 2}[a.split])
    t0 = time.time()
    F, P = run_model(pred, d)
    print(f"[eval] model forward on {len(F)} samples in {time.time() - t0:.1f}s", flush=True)
    mets = {
        "model": forecast_metrics(F, P, d["fut"]),
        "cv": forecast_metrics(constant_velocity(d["hist"], d["hist_valid"]), None, d["fut"]),
        "ca": forecast_metrics(constant_acceleration(d["hist"], d["hist_valid"]), None, d["fut"]),
    }
    moving = np.linalg.norm(d["fut"][:, -1], axis=-1) >= 2.0
    out = {"checkpoint": os.path.relpath(a.ckpt, ROOT), "meta": pred.meta, "split": a.split, "tables": {}}
    md = [f"### Forecasting metrics ({a.split} split, scenario-level hold-out)\n",
          "minADE6/minFDE6 in metres over 5 s (25 points at 0.2 s); minADE is taken on the minFDE mode (AV2 "
          "convention); MR6 = share of samples whose best-of-6 endpoint is more than 2 m off. CV and CA are "
          "single-hypothesis, so their 'min-of-6' equals their plain ADE/FDE; compare them with the model's "
          "top-1 columns as well. 'moving' = the agent really travels >= 2 m in the 5 s future."]
    for si, src in enumerate(d["sources"]):
        sm = d["source"] == si
        for sub_name, sub in [("all", sm), ("moving", sm & moving), ("stationary", sm & ~moving)]:
            if sub.sum() == 0:
                continue
            rows, lines = table(d, mets, sub, f"{src} - {sub_name}", ci=(src == "av2_val" and sub_name != "stationary"))
            out["tables"][f"{src}/{sub_name}"] = rows
            md += lines
        if src == "av2_val":
            rows, lines = table(d, mets, sm & d["focal"], f"{src} - focal agents only (AV2 scored focal track)")
            out["tables"][f"{src}/focal"] = rows
            md += lines
    out["timing"] = bench(pred)
    md.append(f"\n**Inference** (numpy, `predict()` with N={out['timing']['N']} agents incl. neighbour search, "
              f"this machine's CPU): median {out['timing']['median_ms']:.2f} ms, p95 {out['timing']['p95_ms']:.2f} ms.")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(a.out, "metrics.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
