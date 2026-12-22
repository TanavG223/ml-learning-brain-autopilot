"""Calibrate simulated drivers from real traffic -> learn/calibration.json.

    uv run --group learn python -m learn.calibrate              # ~5-10 min
    uv run --group learn python -m learn.calibrate --quick      # subsample, for a smoke test

What it measures:
  * IDM parameters (v0, T, s0, a, b) per car-following segment, least squares on acceleration,
    NGSIM freeway (US-101, I-80) and arterial (Lankershim, Peachtree); plus AV2 urban segments where a
    leader can be found geometrically (no lane map, nominal vehicle lengths: rougher).
  * time headway (net time gap and front-to-front headway) in steady car following,
  * accepted lane-change gaps (front/rear, metres and seconds) on the NGSIM freeways,
  * pedestrian and cyclist speed distributions (AV2 val + TGSIM Foggy Bottom).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NGSIM_RAW = os.path.join(ROOT, "datasets", "ngsim", "ngsim_raw.parquet")
TRAJ = os.path.join(ROOT, "datasets", "processed", "trajectories")
OUT = os.path.join(ROOT, "learn", "calibration.json")
FT = 0.3048
QLEVELS = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
FACILITY = {"us-101": "freeway", "i-80": "freeway", "lankershim": "arterial", "peachtree": "arterial"}
# through lanes used for car following / lane changes
MAINLINE = {"us-101": {1, 2, 3, 4, 5}, "i-80": {1, 2, 3, 4, 5, 6}, "lankershim": {1, 2, 3, 4},
            "peachtree": {1, 2}}
RAMP = {"us-101": {6, 7, 8}, "i-80": {7}}
IDM_NAMES = ["v0_mps", "T_s", "s0_m", "a_mps2", "b_mps2"]
IDM_LO = np.array([3.0, 0.1, 0.1, 0.1, 0.1])
IDM_HI = np.array([45.0, 4.0, 8.0, 5.0, 6.0])


def log(*a):
    print(f"[calib {time.strftime('%H:%M:%S')}]", *a, flush=True)


def dist(x, levels=QLEVELS, ndigits=3):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    q = np.quantile(x, levels)
    return {"n": int(len(x)), "mean": round(float(x.mean()), ndigits), "median": round(float(np.median(x)), ndigits),
            "iqr": [round(float(q[levels.index(0.25)]), ndigits), round(float(q[levels.index(0.75)]), ndigits)],
            "quantiles": {f"{lv:g}": round(float(v), ndigits) for lv, v in zip(levels, q)}}


# ---------------------------------------------------------------------------------------------
# NGSIM loading + smoothing
# ---------------------------------------------------------------------------------------------
def load_ngsim():
    import pyarrow.parquet as pq
    from scipy.signal import savgol_filter

    cols = ["location", "vehicle_id", "global_time", "local_x", "local_y", "v_length", "lane_id", "preceding",
            "section_id", "int_id"]
    df = pq.read_table(NGSIM_RAW, columns=cols).to_pandas()
    n0 = len(df)
    df = df.drop_duplicates(["location", "vehicle_id", "global_time"]).sort_values(
        ["location", "vehicle_id", "global_time"], kind="stable").reset_index(drop=True)
    log(f"NGSIM raw rows {n0} -> {len(df)} after dropping duplicates")
    loc = df.location.to_numpy()
    vid = df.vehicle_id.to_numpy()
    gt = df.global_time.to_numpy()
    new = np.ones(len(df), bool)
    new[1:] = (loc[1:] != loc[:-1]) | (vid[1:] != vid[:-1]) | (gt[1:] - gt[:-1] != 100)
    trk = np.cumsum(new) - 1
    y = df.local_y.to_numpy() * FT
    x = df.local_x.to_numpy() * FT
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], len(df))
    s = np.full(len(df), np.nan)
    v = np.full(len(df), np.nan)
    acc = np.full(len(df), np.nan)
    sign = np.ones(len(df))
    W, EDGE = 21, 10
    for a, b in zip(starts, ends):
        if b - a < W + 2 * EDGE:
            continue
        sg = 1.0 if y[b - 1] - y[a] >= -10.0 else -1.0
        yy = sg * y[a:b]
        sm = savgol_filter(yy, W, 3)
        vv = savgol_filter(yy, W, 3, deriv=1, delta=0.1)
        aa = savgol_filter(yy, W, 3, deriv=2, delta=0.1)
        sign[a:b] = sg
        sl = slice(a + EDGE, b - EDGE)
        s[sl] = sm[EDGE:-EDGE]
        v[sl] = vv[EDGE:-EDGE]
        acc[sl] = aa[EDGE:-EDGE]
    df["trk"] = trk
    df["s"] = s
    df["sraw"] = sign * y
    df["x"] = x
    df["v"] = v
    df["a"] = acc
    df["sign"] = sign
    df["L"] = df.v_length * FT
    df["onroad"] = (df.section_id.fillna("NA") != "0") & df.int_id.fillna("0").isin(["0", "NA"])
    log(f"NGSIM tracks {trk[-1] + 1}, smoothed with Savitzky-Golay (2.1 s, cubic)")
    return df


def attach_leader(df):
    key = df[["location", "global_time", "vehicle_id"]].reset_index().rename(columns={"index": "li",
                                                                                      "vehicle_id": "preceding"})
    m = df[["location", "global_time", "preceding"]].reset_index().merge(
        key, on=["location", "global_time", "preceding"], how="left")
    li = np.full(len(df), -1, np.int64)
    ok = m["li"].notna().to_numpy()
    li[m["index"].to_numpy()[ok]] = m["li"].to_numpy()[ok].astype(np.int64)
    df["li"] = li
    return df


# ---------------------------------------------------------------------------------------------
# IDM
# ---------------------------------------------------------------------------------------------
def idm_acc(th, v, s, dv):
    v0, T, s0, a, b = th
    sstar = s0 + np.maximum(v * T + v * dv / (2 * np.sqrt(a * b)), 0.0)
    return a * (1 - (np.maximum(v, 0) / v0) ** 4 - (sstar / np.maximum(s, 0.1)) ** 2)


def fit_idm(v, s, dv, a_obs, v0_init):
    from scipy.optimize import least_squares

    best = None
    for init in ([v0_init, 1.2, 2.0, 1.0, 1.5], [v0_init * 1.3, 0.8, 1.0, 2.0, 3.0], [v0_init * 0.8, 1.8, 3.0, 0.6, 1.0]):
        init = np.clip(init, IDM_LO * 1.01, IDM_HI * 0.99)
        r = least_squares(lambda th: idm_acc(th, v, s, dv) - a_obs, init, bounds=(IDM_LO, IDM_HI),
                          loss="soft_l1", f_scale=0.5, max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def simulate_spacing(th, s_lead_rear, v_lead, s0_f, v0_f, dt=0.1):
    """Replay the follower with IDM behind the recorded leader (ballistic update); returns simulated gaps."""
    v0, T, s0, a, b = (float(t) for t in th)
    sab = 2.0 * (a * b) ** 0.5
    n = len(v_lead)
    pos, vel = float(s0_f), float(v0_f)
    gaps = np.empty(n)
    slr = s_lead_rear.tolist()
    vl = v_lead.tolist()
    for k in range(n):
        gap = slr[k] - pos
        gaps[k] = gap
        sstar = s0 + max(vel * T + vel * (vel - vl[k]) / sab, 0.0)
        acc = a * (1.0 - (vel / v0) ** 4 - (sstar / max(gap, 0.1)) ** 2)
        acc = max(acc, -9.0)
        nv = max(vel + acc * dt, 0.0)
        pos += 0.5 * (vel + nv) * dt
        vel = nv
    return gaps


def fit_one_segment(args):
    """Two estimators per segment: (1) least squares on acceleration (requested), (2) least squares on the
    gap obtained by replaying IDM behind the recorded leader (trajectory calibration, more robust)."""
    from scipy.optimize import least_squares

    v, gap, vl, a_obs, lead_rear, s_f0, v0_init = args
    dv = v - vl
    th_acc = fit_idm(v, gap, dv, a_obs, v0_init)
    rmse_acc = float(np.sqrt(np.mean((idm_acc(th_acc, v, gap, dv) - a_obs) ** 2)))
    g_acc = simulate_spacing(th_acc, lead_rear, vl, s_f0, v[0])
    scale = float(np.sqrt(np.mean(gap ** 2)))
    nrmse_acc = float(np.sqrt(np.mean((g_acc - gap) ** 2)) / scale)
    best = None
    for init in (th_acc, np.array([v0_init, 1.2, 2.0, 1.0, 1.5])):
        init = np.clip(init, IDM_LO * 1.01, IDM_HI * 0.99)
        r = least_squares(lambda th: (simulate_spacing(th, lead_rear, vl, s_f0, v[0]) - gap) / scale, init,
                          bounds=(IDM_LO, IDM_HI), diff_step=1e-3, max_nfev=150)
        if best is None or r.cost < best.cost:
            best = r
    th_gap = best.x
    g_gap = simulate_spacing(th_gap, lead_rear, vl, s_f0, v[0])
    nrmse_gap = float(np.sqrt(np.mean((g_gap - gap) ** 2)) / scale)
    rmse_acc_gapfit = float(np.sqrt(np.mean((idm_acc(th_gap, v, gap, dv) - a_obs) ** 2)))
    base = {"dur_s": len(v) * 0.1, "v_mean": float(v.mean()), "v_max": float(v.max())}
    return ({**base, "theta": th_acc, "rmse_acc": rmse_acc, "nrmse_gap": nrmse_acc, "crash": bool(g_acc.min() <= 0)},
            {**base, "theta": th_gap, "rmse_acc": rmse_acc_gapfit, "nrmse_gap": nrmse_gap,
             "crash": bool(g_gap.min() <= 0)})


def car_following_segments(df, min_len):
    """Contiguous runs where the follower follows the same leader in the same through lane."""
    li = df.li.to_numpy()
    ok = li >= 0
    L = np.where(ok, li, 0)
    lane = df.lane_id.to_numpy()
    loc = df.location.to_numpy()
    main = np.array([ln in MAINLINE[lc] for lc, ln in zip(loc, lane)])
    gap = df.s.to_numpy()[L] - df.L.to_numpy()[L] - df.s.to_numpy()
    ok &= main & (lane[L] == lane) & (df.sign.to_numpy()[L] == df.sign.to_numpy())
    ok &= np.isfinite(df.v.to_numpy()) & np.isfinite(df.v.to_numpy()[L]) & np.isfinite(gap)
    ok &= df.onroad.to_numpy() & df.onroad.to_numpy()[L] & (gap > 0.5) & (gap < 120)
    trk = df.trk.to_numpy()
    lead_id = df.preceding.to_numpy()
    brk = np.ones(len(df), bool)
    brk[1:] = (trk[1:] != trk[:-1]) | (lead_id[1:] != lead_id[:-1]) | ~ok[:-1]
    brk |= ~ok
    seg = np.cumsum(brk)
    segs = []
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return segs, gap, ok
    sid = seg[idx]
    cut = np.flatnonzero(np.diff(sid)) + 1
    for part in np.split(idx, cut):
        if len(part) >= min_len:
            segs.append(part)
    return segs, gap, ok


def fit_segments(df, segs, gap, v0_init, max_segments=None, rng=None, workers=10):
    """Longest segment per follower track; both estimators, in parallel."""
    from concurrent.futures import ProcessPoolExecutor

    trk = df.trk.to_numpy()
    best_per = {}
    for p in segs:
        t = trk[p[0]]
        if t not in best_per or len(p) > len(best_per[t]):
            best_per[t] = p
    chosen = list(best_per.values())
    if max_segments and len(chosen) > max_segments:
        chosen = [chosen[i] for i in rng.choice(len(chosen), max_segments, replace=False)]
    v_all, a_all, s_all, L_all = df.v.to_numpy(), df.a.to_numpy(), df.s.to_numpy(), df.L.to_numpy()
    li = df.li.to_numpy()
    jobs = [(v_all[p], gap[p], v_all[li[p]], a_all[p], s_all[li[p]] - L_all[li[p]], s_all[p[0]], v0_init)
            for p in chosen]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(fit_one_segment, jobs, chunksize=8))
    return [r[0] for r in res], [r[1] for r in res]


def summarize_idm(rows, label):
    th = np.array([r["theta"] for r in rows]).reshape(-1, 5)
    rm = np.array([r["rmse_acc"] for r in rows])
    nr = np.array([r["nrmse_gap"] for r in rows])
    crash = np.array([r["crash"] for r in rows])
    good = (rm < 1.5) & (nr < 0.3) & ~crash
    tg = th[good]
    at_lo = (np.abs(tg - IDM_LO) / IDM_LO < 0.02).mean(0) if len(tg) else np.zeros(5)
    at_hi = (np.abs(tg - IDM_HI) / IDM_HI < 0.02).mean(0) if len(tg) else np.zeros(5)
    params = {}
    for i, n in enumerate(IDM_NAMES):
        d = dist(tg[:, i])
        d["frac_at_lower_bound"] = round(float(at_lo[i]), 3)
        d["frac_at_upper_bound"] = round(float(at_hi[i]), 3)
        d["bounds"] = [float(IDM_LO[i]), float(IDM_HI[i])]
        params[n] = d
    corr = np.corrcoef(np.argsort(np.argsort(tg, 0), 0).T) if len(tg) > 3 else np.eye(5)
    rng = np.random.default_rng(0)
    samp = tg[rng.choice(len(tg), min(400, len(tg)), replace=False)] if len(tg) else tg
    log(f"IDM {label}: {len(rows)} segments fitted, {int(good.sum())} kept; medians "
        + ", ".join(f"{n}={params[n].get('median')}" for n in IDM_NAMES))
    return {
        "n_segments_fitted": int(len(rows)),
        "n_segments_kept": int(good.sum()),
        "keep_rule": "acceleration RMSE < 1.5 m/s^2, replayed-gap NRMSE < 0.3, no collision when replayed",
        "fit_quality": {"rmse_acc_mps2": dist(rm[good]), "nrmse_gap": dist(nr[good]),
                        "segment_duration_s": dist([r["dur_s"] for r, g in zip(rows, good) if g]),
                        "segment_mean_speed_mps": dist([r["v_mean"] for r, g in zip(rows, good) if g])},
        "params": params,
        "spearman_corr": {"order": IDM_NAMES, "matrix": np.round(corr, 3).tolist()},
        "joint_samples": {"order": IDM_NAMES, "rows": np.round(samp, 3).tolist()},
    }


# ---------------------------------------------------------------------------------------------
# headways, lane changes
# ---------------------------------------------------------------------------------------------
def headways(df, gap, ok, facility_mask, vmin):
    li = np.where(df.li.to_numpy() >= 0, df.li.to_numpy(), 0)
    v = df.v.to_numpy()
    a = df.a.to_numpy()
    dv = v - v[li]
    m = ok & facility_mask & (v > vmin)
    steady = m & (np.abs(dv) < 1.0) & (np.abs(a) < 0.5)
    out = {}
    for name, mm in [("all_following", m), ("steady_following", steady)]:
        idx = np.flatnonzero(mm)
        tg = gap[idx] / v[idx]
        hw = (gap[idx] + df.L.to_numpy()[li[idx]]) / v[idx]
        # one value per (follower track, leader): median over the pair, so long pairs do not dominate
        pair = df.trk.to_numpy()[idx].astype(np.int64) * 100000 + df.preceding.to_numpy()[idx]
        up, inv = np.unique(pair, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        cuts = np.flatnonzero(np.diff(inv[order])) + 1
        tg_pair = np.array([np.median(c) for c in np.split(tg[order], cuts)]) if len(idx) else np.array([])
        hw_pair = np.array([np.median(c) for c in np.split(hw[order], cuts)]) if len(idx) else np.array([])
        out[name] = {"time_gap_s (bumper to bumper / follower speed)": dist(tg_pair),
                     "headway_s (front to front / follower speed)": dist(hw_pair),
                     "n_pairs": int(len(up)), "n_frames": int(len(idx))}
    return out


def lane_change_gaps(df):
    loc = df.location.to_numpy()
    fw = np.isin(loc, ["us-101", "i-80"])
    lane = df.lane_id.to_numpy()
    trk = df.trk.to_numpy()
    gt = df.global_time.to_numpy()
    s = df.s.to_numpy()
    sraw = df.sraw.to_numpy()
    L = df.L.to_numpy()
    v = df.v.to_numpy()
    # composite (location, time) blocks for neighbour lookup
    lc_code = {l: i for i, l in enumerate(sorted(set(loc)))}
    code = np.array([lc_code[l] for l in loc], np.int64)
    key = code * 10 ** 13 + gt
    order = np.argsort(key, kind="stable")
    skey = key[order]
    events = {"mainline": [], "merge_from_ramp_or_aux": []}
    run_new = np.ones(len(df), bool)
    run_new[1:] = (trk[1:] != trk[:-1]) | (lane[1:] != lane[:-1])
    rstart = np.flatnonzero(run_new)
    rend = np.append(rstart[1:], len(df))
    for i in range(len(rstart) - 1):
        a0, a1, b0, b1 = rstart[i], rend[i], rstart[i + 1], rend[i + 1]
        if not fw[a0] or trk[a0] != trk[b0] or a1 - a0 < 10 or b1 - b0 < 10:
            continue
        l1, l2, lc = lane[a0], lane[b0], loc[a0]
        if l2 not in MAINLINE[lc] or abs(int(l2) - int(l1)) != 1 and l1 in MAINLINE[lc]:
            continue
        kind = "mainline" if l1 in MAINLINE[lc] else ("merge_from_ramp_or_aux" if l1 in RAMP[lc] else None)
        if kind is None:
            continue
        k = b0
        if not np.isfinite(v[k]):
            continue
        lo, hi = np.searchsorted(skey, key[k]), np.searchsorted(skey, key[k], "right")
        blk = order[lo:hi]
        blk = blk[(lane[blk] == l2) & (blk != k)]
        ss = np.where(np.isfinite(s[blk]), s[blk], sraw[blk])
        sk = s[k]
        ahead, behind = blk[ss > sk], blk[ss <= sk]
        rec = {"v": float(v[k])}
        if len(ahead):
            j = ahead[np.argmin(ss[ss > sk])]
            sj = s[j] if np.isfinite(s[j]) else sraw[j]
            rec["front_m"] = float(sj - L[j] - sk)
            rec["front_s"] = rec["front_m"] / max(v[k], 1.0)
        if len(behind):
            j = behind[np.argmax(ss[ss <= sk])]
            sj = s[j] if np.isfinite(s[j]) else sraw[j]
            vj = v[j] if np.isfinite(v[j]) else v[k]
            rec["rear_m"] = float(sk - L[k] - sj)
            rec["rear_s"] = rec["rear_m"] / max(vj, 1.0)
        events[kind].append(rec)
    out = {}
    for kind, ev in events.items():
        def col(c):
            return [e[c] for e in ev if c in e]
        out[kind] = {"n_events": len(ev),
                     "share_without_front_vehicle_in_view": round(1 - len(col("front_m")) / max(len(ev), 1), 3),
                     "share_without_rear_vehicle_in_view": round(1 - len(col("rear_m")) / max(len(ev), 1), 3),
                     "front_gap_m": dist(col("front_m")), "rear_gap_m": dist(col("rear_m")),
                     "front_gap_s": dist(col("front_s")), "rear_gap_s": dist(col("rear_s")),
                     "speed_at_change_mps": dist(col("v"))}
        log(f"lane changes {kind}: {len(ev)} events; front gap median {out[kind]['front_gap_m'].get('median')} m, "
            f"rear gap median {out[kind]['rear_gap_m'].get('median')} m")
    return out


# ---------------------------------------------------------------------------------------------
# AV2 urban car following (geometric leader) + VRU speeds
# ---------------------------------------------------------------------------------------------
def av2_dense(path, types):
    import pyarrow.parquet as pq

    tb = pq.read_table(path, columns=["scenario_id", "track_id", "agent_type", "timestamp_s", "x_m", "y_m",
                                      "heading_rad", "vx_mps", "vy_mps", "length_m"],
                       filters=[("agent_type", "in", types)])
    return tb


def vru_speeds(files, kind, moving_thresh, min_moving_frames=20):
    per_agent, frames, stationary_share = [], [], []
    for f in files:
        tb = av2_dense(f, [kind])
        if tb.num_rows == 0:
            continue
        sc = tb.column("scenario_id").to_numpy(zero_copy_only=False)
        tr = tb.column("track_id").to_numpy(zero_copy_only=False)
        sp = np.hypot(tb.column("vx_mps").to_numpy(), tb.column("vy_mps").to_numpy())
        new = np.ones(len(sc), bool)
        new[1:] = (sc[1:] != sc[:-1]) | (tr[1:] != tr[:-1])
        st = np.flatnonzero(new)
        en = np.append(st[1:], len(sc))
        for a, b in zip(st, en):
            x = sp[a:b]
            x = x[np.isfinite(x)]
            if len(x) < 20:
                continue
            mv = x[x > moving_thresh]
            stationary_share.append(1 - len(mv) / len(x))
            if len(mv) >= min_moving_frames:
                per_agent.append(np.median(mv))
                frames.append(mv[:: 5])
    return {"per_agent_median_moving_speed_mps": dist(per_agent),
            "moving_frame_speed_mps (1 frame in 5)": dist(np.concatenate(frames) if frames else []),
            "share_of_time_stationary_per_agent": dist(stationary_share),
            "moving_threshold_mps": moving_thresh, "min_moving_time_s": min_moving_frames / 10}


def av2_car_following(files, max_files):
    """Leader = nearest vehicle ahead within 1.2 m laterally and 25 deg of heading, kept for >= 6 s."""
    rows_gap, rows_v, rows_dv, rows_a, segs_out = [], [], [], [], []
    from scipy.signal import savgol_filter

    for f in files[:max_files]:
        tb = av2_dense(f, ["vehicle"])
        sc = tb.column("scenario_id").to_numpy(zero_copy_only=False)
        tr = tb.column("track_id").to_numpy(zero_copy_only=False)
        ti = np.rint(tb.column("timestamp_s").to_numpy() * 10).astype(int)
        new = np.ones(len(sc), bool)
        new[1:] = (sc[1:] != sc[:-1]) | (tr[1:] != tr[:-1])
        tid = np.cumsum(new) - 1
        ntr = tid[-1] + 1
        X = np.full((ntr, 110), np.nan)
        Y = np.full((ntr, 110), np.nan)
        H = np.full((ntr, 110), np.nan)
        X[tid, ti] = tb.column("x_m").to_numpy()
        Y[tid, ti] = tb.column("y_m").to_numpy()
        H[tid, ti] = tb.column("heading_rad").to_numpy()
        Ln = tb.column("length_m").to_numpy()[np.flatnonzero(new)]
        tsc = sc[np.flatnonzero(new)]
        st = np.flatnonzero(np.r_[True, tsc[1:] != tsc[:-1]])
        en = np.append(st[1:], ntr)
        for a, b in zip(st, en):
            n = b - a
            if n < 2:
                continue
            x, y, h = X[a:b], Y[a:b], H[a:b]
            full = np.isfinite(x).all(1)
            if full.sum() < 2:
                continue
            ids = np.flatnonzero(full)
            x, y, h = x[ids], y[ids], h[ids]
            # smoothed along-track speed / acceleration
            vx = savgol_filter(x, 15, 3, deriv=1, delta=0.1, axis=1)
            vy = savgol_filter(y, 15, 3, deriv=1, delta=0.1, axis=1)
            sp = np.hypot(vx, vy)
            ac = savgol_filter(sp, 15, 3, deriv=1, delta=0.1, axis=1)
            c, s = np.cos(h), np.sin(h)
            dx = x[None] - x[:, None]  # (follower, leader, t)
            dy = y[None] - y[:, None]
            lon = dx * c[:, None] + dy * s[:, None]
            lat = -dx * s[:, None] + dy * c[:, None]
            dh = np.abs((h[None] - h[:, None] + np.pi) % (2 * np.pi) - np.pi)
            cand = (lon > 0) & (lon < 60) & (np.abs(lat) < 1.2) & (dh < np.radians(25))
            lon_c = np.where(cand, lon, np.inf)
            lead = lon_c.argmin(1)  # (f, t)
            has = np.isfinite(lon_c.min(1))
            for fi in range(len(ids)):
                if sp[fi].mean() < 2.0:
                    continue
                ld = np.where(has[fi], lead[fi], -1)
                # longest run with the same leader
                best = (0, 0, -1)
                k = 0
                while k < 110:
                    if ld[k] < 0:
                        k += 1
                        continue
                    j = k
                    while j < 110 and ld[j] == ld[k]:
                        j += 1
                    if j - k > best[1] - best[0]:
                        best = (k, j, ld[k])
                    k = j
                k0, k1, li = best
                k0, k1 = max(k0, 7), min(k1, 103)  # drop smoothing edges
                if li < 0 or k1 - k0 < 60:
                    continue
                t = np.arange(k0, k1)
                gap = lon[fi, li, t] - 0.5 * (Ln[a + ids[fi]] + Ln[a + ids[li]])
                if gap.min() < 0.5:
                    continue
                segs_out.append((sp[fi, t], gap, sp[fi, t] - sp[li, t], ac[fi, t]))
    rows = []
    for v, g, dv, a in segs_out:
        th = fit_idm(v, g, dv, a, 15.0)
        rmse = float(np.sqrt(np.mean((idm_acc(th, v, g, dv) - a) ** 2)))
        rows.append({"theta": th, "rmse_acc": rmse, "nrmse_gap": 0.0, "crash": False, "dur_s": len(v) * 0.1,
                     "v_mean": float(v.mean()), "v_max": float(v.max())})
        rows_gap.append(np.median(g / np.maximum(v, 0.1)) if (v > 3).all() else np.nan)
    return rows, np.array(rows_gap)


# ---------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-segments", type=int, default=1500, help="per facility (random subset of followers)")
    ap.add_argument("--av2-files", type=int, default=8, help="AV2 parquet parts (1000 scenarios each)")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    t0 = time.time()
    res = {"schema_version": 1, "generated": time.strftime("%Y-%m-%d"),
           "units": "SI (m, s, m/s, m/s^2)",
           "distribution_format": "{n, mean, median, iqr:[q25,q75], quantiles:{level: value}}; sample by inverse CDF "
                                  "(see sim/calibration.py: sample_quantiles)",
           "sources": {}}
    df = load_ngsim()
    df = attach_leader(df)
    fac = df.location.map(FACILITY).to_numpy()
    res["sources"]["ngsim"] = ("NGSIM US-101 (3 x 15 min, 2005), I-80 (3 x 15 min, 2005), Lankershim Blvd (2 x 15 min, "
                               "2005), Peachtree St (2 x 15 min, 2006); raw Socrata export, duplicates dropped, "
                               "positions smoothed with a 2.1 s cubic Savitzky-Golay filter")
    idm, hw = {}, {}
    for facility, min_len, v0_init, vmin in [("freeway", 150, 30.0, 5.0), ("arterial", 100, 15.0, 3.0)]:
        sub = df
        segs, gap, ok = car_following_segments(sub, min_len)
        fm = fac == facility
        segs = [p for p in segs if fm[p[0]]]
        log(f"{facility}: {len(segs)} car-following segments >= {min_len / 10:.0f} s")
        rows_acc, rows_gap = fit_segments(df, segs, gap, v0_init, a.max_segments if not a.quick else 150, rng)
        data = ("NGSIM " + ("US-101 + I-80" if facility == "freeway" else "Lankershim + Peachtree")
                + f"; longest same-leader, same-lane segment >= {min_len / 10:.0f} s per follower")
        idm[facility] = {
            "recommended": "gap_replay_fit",
            "acceleration_ls_fit": {**summarize_idm(rows_acc, facility + "/acc-LS"), "data": data,
                                    "method": "least squares (soft-L1) on smoothed acceleration, 3 starts"},
            "gap_replay_fit": {**summarize_idm(rows_gap, facility + "/gap-replay"), "data": data,
                               "method": "least squares on the gap from replaying IDM behind the recorded leader, "
                                         "initialised from the acceleration fit"},
        }
        hw[facility] = headways(df, gap, ok, fm, vmin)
        hw[facility]["min_follower_speed_mps"] = vmin
        log(f"{facility} done ({time.time() - t0:.0f}s)")
    av2_files = sorted(glob.glob(os.path.join(TRAJ, "av2_val", "*.parquet")))
    rows, tg = av2_car_following(av2_files, 1 if a.quick else a.av2_files)
    idm["urban_av2"] = {"recommended": "acceleration_ls_fit",
                        "acceleration_ls_fit": summarize_idm(rows, "urban_av2/acc-LS")}
    idm["urban_av2"]["acceleration_ls_fit"]["data"] = ("AV2 val (6 US cities), leader found geometrically (ahead within 60 m, |lateral| < 1.2 m, "
                                "heading within 25 deg), >= 6 s same leader; AV2 sizes are per-type nominal, so gaps "
                                "are approximate; no replay check (keep rule uses acceleration RMSE only)")
    idm["urban_av2"]["acceleration_ls_fit"]["keep_rule"] = "acceleration RMSE < 1.5 m/s^2 (no replay: AV2 segments are too short)"
    hw["urban_av2"] = {"all_following": {"time_gap_s (bumper to bumper / follower speed)": dist(tg)},
                       "note": "per-segment median, follower speed > 3 m/s throughout, nominal vehicle lengths"}
    res["idm"] = idm
    res["time_headway"] = hw
    res["lane_change_gaps_freeway"] = lane_change_gaps(df)
    res["lane_change_gaps_freeway"]["definition"] = (
        "NGSIM US-101 + I-80. Event = lane_id change held >= 1 s on both sides, measured at the first frame in the "
        "new lane. front gap = new leader's rear bumper - subject's front bumper; rear gap = subject's rear bumper - "
        "new follower's front bumper (negative = overlap at the moment of crossing, i.e. tracking noise or "
        "very tight squeeze). Time gaps divide by the subject's (front) or the new follower's (rear) speed. "
        "Vehicles outside the ~500-640 m study area are not seen, so large gaps are censored.")
    log("lane changes done")
    del df
    tg_files = sorted(glob.glob(os.path.join(TRAJ, "tgsim", "foggy_bottom.parquet")))
    av2_vru_files = av2_files[: 3 if a.quick else len(av2_files)]
    res["pedestrian_speed"] = {"av2_urban": vru_speeds(av2_vru_files, "pedestrian", 0.5),
                               "tgsim_foggy_bottom": vru_speeds(tg_files, "pedestrian", 0.5)}
    res["cyclist_speed"] = {"av2_urban": vru_speeds(av2_vru_files, "cyclist", 1.0),
                            "tgsim_foggy_bottom (includes e-scooters)": vru_speeds(tg_files, "cyclist", 1.0)}
    log("VRU speeds done")
    res["how_to_sample"] = (
        "Per spawned driver: draw one row from idm.<facility>.joint_samples.rows (keeps the correlation between "
        "parameters), optionally jitter each value by +-5% and clip to the bounds. For a single scalar (e.g. a "
        "pedestrian's desired walking speed) draw u ~ U(0,1) and interpolate the quantiles table (inverse CDF), "
        "clamping to the 1%/99% levels. sim/calibration.py implements both: sample_idm(rng, facility) and "
        "sample_quantiles(dist, rng). Facilities: freeway (NGSIM US-101/I-80), arterial (NGSIM Lankershim/"
        "Peachtree), urban_av2 (AV2, rougher). Sim parameter names: v0->Vehicle.v0, T->T, s0->s0, a->amax, "
        "b->bcomf.")
    res["caveats"] = [
        "NGSIM freeway data is mostly congested/transitional flow, so v0 (desired speed) is weakly identified: "
        "check frac_at_upper_bound and prefer posted-limit-based v0 for free-flow traffic.",
        "Least squares on acceleration (as requested) is sensitive to derivative noise; the replayed-gap NRMSE "
        "filter removes fits that do not reproduce spacing.",
        "NGSIM is 2005-2006 California and Atlanta traffic; AV2 is 2020s urban traffic in 6 US cities.",
    ]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = OUT if not a.quick else os.path.join(ROOT, "runs", "calibration_quick.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    log(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
