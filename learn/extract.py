"""Cut agent-centric training samples out of the common trajectory Parquet files.

    uv run --group learn python -m learn.extract            # all sources, parallel
    uv run --group learn python -m learn.extract --sources av2_val --limit 2

Each sample is one road user at one anchor time t0 (10 Hz data):
  hist   (21, 2)  positions t0-2.0s .. t0, agent frame (origin = position at t0, +x = heading at t0)
  fut    (25, 2)  positions t0+0.2s .. t0+5.0s, agent frame (every sample requires all 25)
  nb     (K, 21, 2) the K nearest other road users' histories, in the same frame
plus validity masks, type classes, the scenario split and a few tags for evaluation.
Output: runs/learn_cache/<source>/<file>.npz (gitignored).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from learn.common import DATA_TYPE, FUT, FUT_STRIDE, HIST, K_NB, NB_RADIUS, split_of

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAJ = os.path.join(ROOT, "datasets", "processed", "trajectories")
CACHE = os.path.join(ROOT, "runs", "learn_cache")
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}

SOURCES = {
    # name: (glob under TRAJ, eval anchors or None = same anchors as train: every 1.3 s)
    "av2_val": ("av2_val/*.parquet", None),
    "ngsim": ("ngsim/*.parquet", None),
    "tgsim": ("tgsim/*.parquet", None),
}


def _dense(path):
    import pyarrow.parquet as pq

    cols = ["scenario_id", "track_id", "agent_type", "timestamp_s", "x_m", "y_m", "heading_rad", "vx_mps",
            "vy_mps"]
    tb = pq.read_table(path, columns=cols + (["is_focal"] if "av2" in path else []))
    scen = tb.column("scenario_id").to_numpy(zero_copy_only=False)
    trk = tb.column("track_id").to_numpy(zero_copy_only=False)
    n = len(scen)
    new = np.ones(n, bool)
    new[1:] = (scen[1:] != scen[:-1]) | (trk[1:] != trk[:-1])
    tid = np.cumsum(new) - 1
    ntr = int(tid[-1]) + 1
    ti = np.rint(tb.column("timestamp_s").to_numpy() * 10).astype(np.int64)
    T = int(ti.max()) + 1
    X = np.full((ntr, T), np.nan)
    Y = np.full((ntr, T), np.nan)
    H = np.full((ntr, T), np.nan)
    X[tid, ti] = tb.column("x_m").to_numpy()
    Y[tid, ti] = tb.column("y_m").to_numpy()
    h = tb.column("heading_rad").to_numpy()
    vx = tb.column("vx_mps").to_numpy()
    vy = tb.column("vy_mps").to_numpy()
    # heading NaN (never moved) -> velocity direction -> 0
    h = np.where(np.isnan(h), np.arctan2(vy, vx), h)
    h = np.where(np.isnan(h), 0.0, h)
    H[tid, ti] = h
    first = np.flatnonzero(new)
    tr_scen = scen[first]
    at = tb.column("agent_type").to_numpy(zero_copy_only=False)[first]
    tr_type = np.array([DATA_TYPE.get(a, -1) for a in at], np.int8)
    tr_focal = (tb.column("is_focal").to_numpy(zero_copy_only=False)[first].astype(bool)
                if "is_focal" in tb.column_names else np.zeros(ntr, bool))
    return X, Y, H, tr_scen, tr_type, tr_focal, T


def _rot(dx, dy, c, s):
    return dx * c + dy * s, -dx * s + dy * c


def extract_file(args):
    path, source, eval_anchors, seed = args
    t_start = time.time()
    rng = np.random.default_rng(seed)
    X, Y, H, tr_scen, tr_type, tr_focal, T = _dense(path)
    V = ~np.isnan(X)
    road = tr_type >= 0
    fut_idx = FUT_STRIDE * np.arange(1, FUT + 1)
    train_anchors = np.arange(HIST - 1, T - FUT * FUT_STRIDE, 13)
    if eval_anchors is None:
        eval_anchors = train_anchors
    # scenario -> track index ranges (tracks are sorted by scenario)
    sc_change = np.ones(len(tr_scen), bool)
    sc_change[1:] = tr_scen[1:] != tr_scen[:-1]
    starts = np.flatnonzero(sc_change)
    ends = np.append(starts[1:], len(tr_scen))
    out = {k: [] for k in ["hist", "hist_valid", "fut", "type", "nb", "nb_valid", "nb_type", "split", "focal",
                           "scen_hash", "anchor", "speed0"]}
    for a, b in zip(starts, ends):
        sid = str(tr_scen[a])
        split = split_of(sid)
        anchors = train_anchors if split == "train" else eval_anchors
        idx = np.arange(a, b)
        for t0 in anchors:
            hs = slice(t0 - HIST + 1, t0 + 1)
            present = idx[road[idx] & V[idx, t0]]
            if len(present) == 0:
                continue
            ok = present[V[present][:, t0 + fut_idx].all(1) & (V[present, hs].sum(1) >= 2)]
            if len(ok) == 0:
                continue
            n_ok = len(ok)
            x0, y0, h0 = X[ok, t0][:, None], Y[ok, t0][:, None], H[ok, t0][:, None]
            c, s = np.cos(h0), np.sin(h0)
            hx, hy = _rot(X[ok, hs] - x0, Y[ok, hs] - y0, c, s)
            fx, fy = _rot(X[ok][:, t0 + fut_idx] - x0, Y[ok][:, t0 + fut_idx] - y0, c, s)
            hv = V[ok, hs]
            first_v = np.argmax(hv, 1)
            r = np.arange(n_ok)
            disp_h = np.hypot(hx[r, first_v], hy[r, first_v])
            disp_f = np.hypot(fx[:, -1], fy[:, -1])
            keep = np.ones(n_ok, bool)
            if split == "train":
                stat = np.isin(tr_type[ok], (0, 1)) & (disp_h < 0.5) & (disp_f < 0.5)
                keep &= ~stat | (rng.random(n_ok) < 0.15)
            # neighbours: K nearest road users present at t0 within NB_RADIUS
            px, py = X[present, t0], Y[present, t0]
            d = np.hypot(px[None, :] - x0, py[None, :] - y0)
            d[ok[:, None] == present[None, :]] = np.inf
            order = np.argsort(d, 1)[:, :K_NB]
            dk = np.take_along_axis(d, order, 1)
            if order.shape[1] < K_NB:
                pad = K_NB - order.shape[1]
                order = np.pad(order, ((0, 0), (0, pad)))
                dk = np.pad(dk, ((0, 0), (0, pad)), constant_values=np.inf)
            nb_ok = dk < NB_RADIUS
            j = present[order]  # (n_ok, K)
            jx, jy = _rot(X[j][:, :, hs] - x0[:, :, None], Y[j][:, :, hs] - y0[:, :, None],
                          c[:, :, None], s[:, :, None])
            jv = V[j][:, :, hs] & nb_ok[:, :, None]
            nb = np.stack([np.where(jv, jx, 0.0), np.where(jv, jy, 0.0)], -1)
            nbt = np.where(nb_ok, tr_type[j], -1)
            # speed at t0 from the last 0.5 s of valid history
            cnt = hv[:, HIST - 6:].sum(1)
            last5 = np.where(hv[:, HIST - 6:], np.arange(HIST - 6, HIST)[None, :], HIST)
            j0 = np.where(cnt >= 2, last5.min(1), HIST - 1)
            sp = np.hypot(hx[:, -1] - hx[r, j0], hy[:, -1] - hy[r, j0]) / np.maximum((HIST - 1 - j0) * 0.1, 0.1)
            k = keep
            out["hist"].append(np.stack([np.where(hv, hx, 0.0), np.where(hv, hy, 0.0)], -1)[k])
            out["hist_valid"].append(hv[k])
            out["fut"].append(np.stack([fx, fy], -1)[k])
            out["type"].append(tr_type[ok][k])
            out["nb"].append(nb[k])
            out["nb_valid"].append(jv[k])
            out["nb_type"].append(nbt[k])
            out["split"].append(np.full(k.sum(), SPLIT_CODE[split]))
            out["focal"].append(tr_focal[ok][k])
            out["scen_hash"].append(np.full(k.sum(), zlib.crc32(sid.encode())))
            out["anchor"].append(np.full(k.sum(), t0))
            out["speed0"].append(sp[k])
    cat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}
    res = {
        "hist": cat["hist"].astype(np.float32).reshape(-1, HIST, 2),
        "hist_valid": cat["hist_valid"].astype(bool).reshape(-1, HIST),
        "fut": cat["fut"].astype(np.float32).reshape(-1, FUT, 2),
        "type": cat["type"].astype(np.int8),
        "nb": cat["nb"].astype(np.float32).reshape(-1, K_NB, HIST, 2),
        "nb_valid": cat["nb_valid"].astype(bool).reshape(-1, K_NB, HIST),
        "nb_type": cat["nb_type"].astype(np.int8).reshape(-1, K_NB),
        "split": cat["split"].astype(np.int8),
        "focal": cat["focal"].astype(bool),
        "scen_hash": cat["scen_hash"].astype(np.uint32),
        "anchor": cat["anchor"].astype(np.int16),
        "speed0": cat["speed0"].astype(np.float32),
    }
    name = os.path.splitext(os.path.basename(path))[0]
    od = os.path.join(CACHE, source)
    os.makedirs(od, exist_ok=True)
    np.savez(os.path.join(od, name + ".npz"), **res)
    return path, len(res["type"]), time.time() - t_start


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=list(SOURCES))
    ap.add_argument("--limit", type=int, default=0, help="max files per source (0 = all)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    jobs = []
    for src in a.sources:
        pat, ev = SOURCES[src]
        files = sorted(glob.glob(os.path.join(TRAJ, pat)))
        if a.limit:
            files = files[: a.limit]
        if not files:
            print(f"[extract] no files for {src} ({pat}) - skipped", flush=True)
        jobs += [(f, src, ev, i) for i, f in enumerate(files)]
    with ProcessPoolExecutor(a.workers) as ex:
        for path, n, dt in ex.map(extract_file, jobs):
            print(f"[extract] {os.path.relpath(path, ROOT)}: {n} samples in {dt:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
