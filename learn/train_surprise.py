"""Collect self-supervised "surprise" data from simulated driving and train learn.surprise.SurpriseModel.

    uv run python -m learn.train_surprise --episodes 96 --workers 8

Only TRAIN seeds (20000+) are used — never the held-out exam seeds (>= 500000) nor the regression seeds.
Each sample: observation-only features of one agent at time t, label = did none of the brain's own
2 s predictions land within a few metres of where the agent actually was 2 s later.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from learn.surprise import CKPT, FEATS, HORIZON_K, KINDS, features, miss_threshold

MAPS = ["city", "highway", "metro", "osm:manhattan_lower_midtown", "osm:sf_downtown", "osm:chicago_loop",
        "osm:miami_downtown", "osm:la_downtown", "osm:seattle_capitol_hill"]
SEED0 = 20000


def run(job):
    from planner.predict import predict
    from harness.session import Session
    seed, mp, stress, wild, dur = job["seed"], job["map"], job["stress"], job["wild"], job["dur"]
    try:
        s = Session(mp, stress, seed)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{mp}: {e}"}
    if mp == "metro" or mp.startswith("osm:"):
        s.command({"cmd": "tour", "on": True})
    w = s.world
    if wild:
        from eval.exam import Wildcard
        w.scenario_hook = Wildcard(w, seed)
    pending = []  # (due_tick, id, kind, feat, pts)
    X, Y, KI = [], [], []
    lag = int(round(2.0 / 0.05))
    while w.t < dur:
        s.step()
        tick = w.tick
        # resolve samples whose 2 s are up
        keep = []
        for due, oid, kind, f, pts in pending:
            if tick < due:
                keep.append((due, oid, kind, f, pts))
                continue
            o = w.vehicles.get(oid) or w.actors.get(oid) or w.peds.get(oid)
            if o is None or getattr(o, "dead", False):
                continue
            err = min(math.hypot(o.x - px, o.y - py) for px, py in pts)
            X.append(f)
            Y.append(1.0 if err > miss_threshold(kind) else 0.0)
            KI.append(KINDS.index(kind) if kind in KINDS else len(KINDS))
        pending = keep
        if tick % 4 or w.t < 3.0:
            continue
        bw = s.brain._b.world  # what the brain was last sent (the car's sensor frame), never the sim itself
        ego = bw.ego
        tracks = s.planner.agents.tracks
        hyps = predict(bw, ego, model=None)
        by = {}
        for h in hyps:
            if h.valid[HORIZON_K]:
                by.setdefault(h.obj.id, []).append((float(h.x[HORIZON_K]), float(h.y[HORIZON_K])))
        for o in bw.objs:
            if o is ego or o.id not in by or o.id not in tracks:
                continue
            if math.hypot(o.x - ego.x, o.y - ego.y) > 60.0:
                continue
            kind = getattr(o, "kind", "ped") or "ped"
            pending.append((tick + lag, o.id, kind, features(tracks[o.id], o, ego), by[o.id]))
    return {"job": job, "X": np.array(X, np.float32).reshape(-1, len(FEATS)), "Y": np.array(Y, np.float32),
            "K": np.array(KI, np.int16)}


def train(X, Y, Kidx, ep_id, hidden=32, epochs=40, lr=3e-3, seed=0, wd=1e-4):
    rng = np.random.default_rng(seed)
    eps = np.unique(ep_id)
    val_eps = set(rng.choice(eps, max(1, len(eps) // 5), replace=False).tolist())
    va = np.array([e in val_eps for e in ep_id])
    Xtr, Ytr, Xva, Yva = X[~va], Y[~va], X[va], Y[va]
    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-3
    n_in = X.shape[1]
    P = {"W1": rng.normal(0, math.sqrt(2 / n_in), (n_in, hidden)), "b1": np.zeros(hidden),
         "W2": rng.normal(0, math.sqrt(2 / hidden), (hidden, hidden)), "b2": np.zeros(hidden),
         "W3": rng.normal(0, math.sqrt(1 / hidden), (hidden, 1)), "b3": np.zeros(1)}
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v2 = {k: np.zeros_like(v) for k, v in P.items()}
    pos = max(Ytr.mean(), 1e-3)
    wpos = min(5.0, (1 - pos) / pos)  # moderate re-weighting of the rare 'surprise' class
    Ztr = (Xtr - mu) / sd
    step = 0
    for ep in range(epochs):
        order = rng.permutation(len(Ztr))
        for b in range(0, len(order), 512):
            idx = order[b:b + 512]
            x, y = Ztr[idx], Ytr[idx]
            a1 = x @ P["W1"] + P["b1"]; h1 = np.maximum(0, a1)
            a2 = h1 @ P["W2"] + P["b2"]; h2 = np.maximum(0, a2)
            z = (h2 @ P["W3"] + P["b3"])[:, 0]
            p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
            wt = np.where(y > 0.5, wpos, 1.0)
            g = (wt * (p - y) / len(idx))[:, None]
            G = {"W3": h2.T @ g, "b3": g.sum(0)}
            d2 = (g @ P["W3"].T) * (a2 > 0)
            G["W2"], G["b2"] = h1.T @ d2, d2.sum(0)
            d1 = (d2 @ P["W2"].T) * (a1 > 0)
            G["W1"], G["b1"] = x.T @ d1, d1.sum(0)
            step += 1
            for k in P:
                G[k] = G[k] + (wd * P[k] if k.startswith("W") else 0)
                m[k] = 0.9 * m[k] + 0.1 * G[k]
                v2[k] = 0.999 * v2[k] + 0.001 * G[k] ** 2
                P[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8)
    params = {**{k: v.astype(np.float32) for k, v in P.items()}, "mu": mu.astype(np.float32),
              "sd": sd.astype(np.float32)}
    from learn.surprise import SurpriseModel
    sm = SurpriseModel({**params, "base": np.zeros(len(KINDS) + 1, np.float32)})
    pva = sm.prob(Xva) if len(Xva) else np.zeros(0)
    ptr = sm.prob(Xtr)
    # per-kind typical (median) predicted surprise on training data = 'ordinary agent' level
    base = np.array([float(np.median(ptr[Kidx[~va] == k])) if (Kidx[~va] == k).any() else 0.5
                     for k in range(len(KINDS) + 1)], np.float32)
    params["base"] = base
    # calibration: per kind, where the top ~5 % (q_lo) and top 0.5 % (q_hi) of predicted surprise start
    q_lo = np.array([float(np.quantile(ptr[Kidx[~va] == k], 0.95)) if (Kidx[~va] == k).sum() > 50 else 0.9
                     for k in range(len(KINDS) + 1)], np.float32)
    q_hi = np.array([float(np.quantile(ptr[Kidx[~va] == k], 0.995)) if (Kidx[~va] == k).sum() > 50 else 0.99
                     for k in range(len(KINDS) + 1)], np.float32)
    params["q_lo"], params["q_hi"] = q_lo, np.maximum(q_hi, q_lo + 0.02)
    # how much more often do flagged moments really surprise us? (validation episodes)
    if len(Xva):
        kv = Kidx[va]
        flag = pva > params["q_lo"][kv]
        lift = float(Yva[flag].mean() / max(Yva.mean(), 1e-6)) if flag.any() else float("nan")
    else:
        lift = float("nan")
    return params, {"auc_val": auc(Yva, pva), "auc_train": auc(Ytr, ptr), "n_train": int(len(Ytr)),
                    "n_val": int(len(Yva)), "pos_rate": float(Y.mean()),
                    "base_by_kind": {k: round(float(b), 3) for k, b in zip((*KINDS, "other"), base)},
                    "val_flagged_surprise_lift": round(lift, 2)}


def auc(y, p):
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    order = np.argsort(p)
    r = np.empty(len(p)); r[order] = np.arange(1, len(p) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y > 0.5].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=96)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="runs/surprise_data.npz", help="dataset cache (reused with --reuse)")
    ap.add_argument("--reuse", action="store_true", help="train on the cached dataset, no new sims")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--wd", type=float, default=1e-4)
    a = ap.parse_args()
    if a.reuse:
        z = np.load(a.cache)
        X, Y, Kd, ep = z["X"], z["Y"], z["K"], z["ep"]
        print(f"reusing {len(Y)} samples")
        return _fit_and_save(X, Y, Kd, ep, a, int(ep.max()) + 1)
    jobs = []
    for i in range(a.episodes):
        mp = MAPS[i % len(MAPS)]
        stress = ["normal", "extreme"][(i // len(MAPS)) % 2]
        jobs.append({"seed": SEED0 + i, "map": mp, "stress": stress, "wild": i % 2 == 0, "dur": a.duration})
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(run, jobs, chunksize=1)
    errs = [r["error"] for r in res if "error" in r]
    res = [r for r in res if "error" not in r and len(r["Y"])]
    X = np.concatenate([r["X"] for r in res])
    Y = np.concatenate([r["Y"] for r in res])
    Kd = np.concatenate([r["K"] for r in res])
    ep = np.concatenate([np.full(len(r["Y"]), i) for i, r in enumerate(res)])
    print(f"collected {len(Y)} samples from {len(res)} episodes in {time.time() - t0:.0f}s "
          f"(surprise rate {Y.mean():.3f}); errors: {errs[:3]}")
    np.savez_compressed(a.cache, X=X, Y=Y, K=Kd, ep=ep)
    _fit_and_save(X, Y, Kd, ep, a, len(res))


def _fit_and_save(X, Y, Kd, ep, a, n_eps):
    params, info = train(X, Y, Kd, ep, hidden=a.hidden, epochs=a.epochs, wd=a.wd)
    CKPT.parent.mkdir(exist_ok=True)
    np.savez(CKPT, **params)
    info["feats"] = FEATS
    info["episodes"] = n_eps
    info["hparams"] = {"hidden": a.hidden, "epochs": a.epochs, "wd": a.wd}
    out = Path("runs") / "surprise_train.json"
    out.write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "feats"}, indent=1))
    print("saved", CKPT)


if __name__ == "__main__":
    main()
