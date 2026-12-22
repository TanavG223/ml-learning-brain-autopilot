"""Shadow mode: replay a recorded human drive, ask our planner at every tick what it would do in the human's place, and
report where the two disagree. Read-only; nothing is ever sent to a car.

    python -m control.shadow                               # every recorded comma2k19 minute in datasets/
    python -m control.shadow <segment> [...] --out runs/shadow

How it works: at each planning tick the planner is given the car exactly as the human had it (speed, place in the lane)
and the cars the radar saw; its acceleration and steering are written down next to what the human did in the same
moment; then the car moves on as the human drove it. So the two never drift apart, and every tick is its own question.

What this can not tell: the lane comes from where the human drove (smoothed over about 150 m), not from a map; the
radar sees only ahead; traffic lights, signs and lanes beside us are unknown to the planner here. Disagreements it could
not have avoided for that reason are counted on their own.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hardware.can_log import read_comma2k19, vehicle_state

from .frame import NEVER, corridor, ego_state, frame, observed_vehicle
from .intent import Steering, path_curvature

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "comma2k19" / "raw_sample"
MPH = 0.44704
HZ = 20.0
PLAN_EVERY = 2          # planning at 10 Hz
END_S = 3.0             # the lane beyond the end of the recording is a guess: the last seconds are not scored
A_DIFF, A_HOLD = 1.5, 0.5     # m/s², s: this far apart for this long is a disagreement
LAT_DIFF = 0.8                # m/s² of sideways acceleration between the two steering angles
COMMA_STEERING = (2665.0, 2.36)    # control/intent.py: gain, slip — fitted on all the drives of this car (rms 1.4°)
COMMA_RADAR_AIM = (0.0029, 0.0035)  # measured on the cars followed in all the drives of this car


@dataclass
class Drive:
    name: str
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    h: np.ndarray
    v: np.ndarray
    a: np.ndarray          # from the wheel speeds
    wheel: np.ndarray      # deg, + left
    gas: np.ndarray
    brake: np.ndarray
    cruise: np.ndarray
    lead: list = field(default_factory=list)   # per tick: [(track, forward m from the bumper, left m, closing speed m/s)]
    length: float = 4.7
    width: float = 1.85
    wheelbase: float = 2.65
    ratio: float = 16.0
    # where the radar points compared with where the car is going (rad, + left): a fixed part and one per m/s² of
    # sideways acceleration (a car in a bend points a little to one side of its own track)
    radar_aim: tuple = (0.0, 0.0)
    steering: tuple | None = None  # (gain, slip) when known


# ------------------------------------------------------------------------------------------------ reading a drive
def _enu(P):
    """Earth-centred positions -> metres east / north of the first one."""
    x, y, z = P[0]
    lon = math.atan2(y, x)
    lat = math.atan2(z, math.hypot(x, y) * (1 - 0.00669438))
    R = np.array([[-math.sin(lon), math.cos(lon), 0.0],
                  [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)]])
    return (P - P[0]) @ R.T


def _npy(p):
    with open(p, "rb") as f:
        return np.load(f, allow_pickle=False)


def radar_tracks(t_ticks, t, R):
    """Radar rows -> per tick the objects it holds. A number is reused for a new object: it starts over there."""
    out = [[] for _ in t_ticks]
    n = 0
    for adr in np.unique(R[:, 5]):
        idx = np.nonzero(R[:, 5] == adr)[0]
        tt, rr = t[idx], R[idx]
        cut = (np.diff(tt) > 0.35) | (np.abs(np.diff(rr[:, 0])) > 4.0) | (np.abs(np.diff(rr[:, 1])) > 1.5) | (rr[1:, 6] > 0.5)
        for part in np.split(np.arange(len(idx)), np.nonzero(cut)[0] + 1):
            if len(part) < 4:
                continue
            n += 1
            tp, q = tt[part], rr[part]
            i0, i1 = np.searchsorted(t_ticks, tp[0] + 0.15), np.searchsorted(t_ticks, tp[-1] + 0.1)
            for i in range(i0, i1):  # (only what had arrived by then)
                j = max(int(np.searchsorted(tp, t_ticks[i], "right")) - 1, 0)
                late = t_ticks[i] - tp[j]
                out[i].append((n, float(q[j, 0] + q[j, 2] * late), float(q[j, 1]), float(q[j, 2])))
    # this radar gives one car two numbers at times: keep the older one
    for i, lst in enumerate(out):
        keep = []
        for o in sorted(lst):
            if any(abs(o[1] - q[1]) < 2.5 and abs(o[2] - q[2]) < 1.0 and abs(o[3] - q[3]) < 1.0 for q in keep):
                continue
            keep.append(o)
        out[i] = keep
    return out


def load_comma2k19(segment) -> Drive:
    seg = Path(segment)
    st = vehicle_state(read_comma2k19(seg), hz=HZ)
    ft = _npy(seg / "global_pose" / "frame_times")
    P = _enu(_npy(seg / "global_pose" / "frame_positions"))
    t = st["t"]
    ok = (t >= ft[0]) & (t <= ft[-1])
    st = {k: v[ok] if isinstance(v, np.ndarray) else v for k, v in st.items()}
    t = st["t"]
    x, y = np.interp(t, ft, P[:, 0]), np.interp(t, ft, P[:, 1])
    # the way we point: along the track, over about a second; standing still it stays as it was
    k = int(0.5 * HZ)
    dx = np.interp(np.arange(len(t)) + k, np.arange(len(t)), x) - np.interp(np.arange(len(t)) - k, np.arange(len(t)), x)
    dy = np.interp(np.arange(len(t)) + k, np.arange(len(t)), y) - np.interp(np.arange(len(t)) - k, np.arange(len(t)), y)
    h = np.arctan2(dy, dx)
    good = np.hypot(dx, dy) > 0.8
    if not good.any():
        raise ValueError("the car never moves in this recording")
    h = np.unwrap(h[good])
    h = np.interp(np.arange(len(t)), np.nonzero(good)[0], h)
    rt, R = _npy(seg / "processed_log/CAN/radar/t"), _npy(seg / "processed_log/CAN/radar/value")
    zero = np.zeros(len(t))
    return Drive(f"{seg.parent.name}/{seg.name}", t - t[0], x, y, h, st["speed"], st["accel_wheels"], st["steer_deg"],
                 st.get("throttle", zero), st.get("brake", zero), st.get("cruise", zero), radar_tracks(t, rt, R),
                 radar_aim=COMMA_RADAR_AIM, steering=COMMA_STEERING)


def lane_line(d: Drive, step=2.5):
    """The middle of the lane as far as the drive shows it: the track, with wander shorter than about 150 m taken out
    (a local cubic, which leaves curves where they are). Where that would cut a corner — a turn at a junction — only a
    shorter stretch is smoothed."""
    ds = np.hypot(np.diff(d.x), np.diff(d.y))
    s = np.concatenate([[0.0], np.cumsum(np.where(ds > 0.01, ds, 0.0))])
    keep = np.concatenate([[True], np.diff(s) > 0])
    q = np.linspace(0.0, s[-1], max(int(s[-1] / step) + 1, 2))
    P = np.stack([np.interp(q, s[keep], d.x[keep]), np.interp(q, s[keep], d.y[keep])], 1)
    if len(P) < 12:
        return P
    out = _smooth(P, q, 14.0)
    for window, most in ((50.0, 0.4), (150.0, 1.0)):
        wide = _smooth(P, q, window)
        off = (np.linalg.norm(wide - P, axis=1) > most).astype(float)
        n = int(window / step / 2)
        off = np.convolve(np.pad(off, n), np.ones(2 * n + 1), "valid") > 0  # near a corner counts as in it
        w = np.convolve(np.pad(1.0 - off, 6, "edge"), np.ones(13) / 13, "valid")[:, None]
        out = w * wide + (1 - w) * out
    return out


def _smooth(P, q, window):
    out = np.empty_like(P)
    m = max(int(window / (q[1] - q[0]) / 2), 2)
    for i in range(len(P)):
        lo, hi = max(0, i - m), min(len(P), i + m + 1)
        u = (q[lo:hi] - q[i]) / window
        w = np.clip(1 - np.abs(u * 1.98) ** 3, 0.01, None)
        A = np.stack([u ** j for j in range(4 if hi - lo >= 8 else 2)], 1) * w[:, None]
        out[i] = np.linalg.lstsq(A, P[lo:hi] * w[:, None], rcond=None)[0][0]
    return out


def guess_limit(v):
    """Not known from the recording: the speed the human kept most, rounded up to a sign (25..75 mph)."""
    m = float(np.quantile(v, 0.9)) / MPH
    return min(max(5 * math.ceil((m - 3) / 5), 25), 75) * MPH


# ------------------------------------------------------------------------------------------------ riding along
def ride(d: Drive, limit=None, profile="normal", brain=None):
    """[row per planning tick]: what the human did and what our planner would have done."""
    from brain.driver import Brain
    from brain.hdmap import HDMap
    from perception.mapmatch import Matcher
    limit = limit or guess_limit(d.v)
    line = lane_line(d)
    data = corridor(line, limit, name=f"shadow:{d.name}")
    mp = HDMap(data)
    own, mm = mp.lanes["own"], Matcher(mp)
    brain = brain or Brain({"map": data})
    curv = np.gradient(np.unwrap(d.h), d.t) / np.maximum(d.v, 1.0)
    k = int(0.4 * HZ)
    curv = np.convolve(np.pad(curv, k, "edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    steer = Steering.fit(d.wheel, curv, d.v, d.wheelbase, d.ratio, d.steering)
    seen, rows = {}, []
    still = NEVER
    for i in range(0, len(d.t), PLAN_EVERY):
        t, x, y, h, v = (float(q[i]) for q in (d.t, d.x, d.y, d.h, d.v))
        still = (t if still < 0 else still) if v < 0.2 else NEVER
        s, dd = own.poly.project(x, y)
        hl = float(own.poly.at(s)[2])
        ch, sh = math.cos(h), math.sin(h)
        others, ahead = [], None
        for n, fwd, left, rel in d.lead[i]:
            tr = seen.setdefault(n, {"moved": False, "v": None, "t": t, "a": 0.0, "lane": None, "still": NEVER, "off": None})
            va = v + rel
            if va > 2.5:
                tr["moved"] = True
            if tr["v"] is not None and t > tr["t"]:
                tr["a"] += 0.25 * ((va - tr["v"]) / (t - tr["t"]) - tr["a"])
            tr["v"], tr["t"] = va, t
            if not tr["moved"]:
                continue  # (never seen moving: signs, bridges and rails look just like it to a radar)
            tr["still"] = (t if tr["still"] < 0 else tr["still"]) if va < 0.4 else NEVER
            lon = fwd + d.length / 2 + 2.3
            left += lon * (d.radar_aim[0] + d.radar_aim[1] * float(curv[i]) * v * v)
            px, py = x + lon * ch - left * sh, y + lon * sh + left * ch
            sp, off = own.poly.project(px, py)
            hr = float(own.poly.at(min(max(sp, 0.0), own.length))[2])
            # a radar knows distance and speed very well and direction badly (half a metre to and fro at 40 m):
            # what jitters is where the car is across the road
            tr["off"] = off if tr["off"] is None else tr["off"] + 0.2 * (off - tr["off"])
            px, py = px - (tr["off"] - off) * -math.sin(hr), py - (tr["off"] - off) * math.cos(hr)
            r = observed_vehicle(100 + n, mm, px, py, va * math.cos(hr), va * math.sin(hr), hr, min(max(tr["a"], -8.0), 4.0),
                                 tr["lane"], tr["still"])
            if r is None:
                continue
            tr["lane"] = r["o"]["lane"]
            others.append(r)
            if tr["lane"] == "own" and (ahead is None or fwd < ahead[0]):
                ahead = (fwd, va)
        ego = ego_state("own", float(s), float(dd), x, y, h, v, float(d.a[i]), limit, d.length, d.width,
                        d_dot=-v * math.sin((h - hl + math.pi) % (2 * math.pi) - math.pi), stopped_since=still)
        out = brain.tick({"frame": frame(t, ego, others), "dest": None, "profile": profile, "speed_offset": 0.0,
                          "manual_throttle": None})
        a_plan = float(out["control"]["a_cmd"])
        if v < 0.3 and a_plan < 0.0:
            a_plan = 0.0  # standing on the brake is standing
        path = out["plan"]["path"]
        kp = path_curvature(path, x, y, h, v) if v > 3.0 else None
        j = slice(i, min(i + int(0.5 * HZ), len(d.t)))
        row = {"t": t, "v": v, "a_human": float(np.mean(d.a[j])), "a_plan": a_plan, "gas": float(d.gas[i]), "brake": float(d.brake[i]),
               "cruise": float(d.cruise[i]), "wheel_human": float(d.wheel[i]), "wheel_plan": None if kp is None else float(steer.wheel(kp, v)),
               "lat_acc_diff": None if kp is None else float(v * v * (kp - steer.curvature(float(d.wheel[i]), v))),
               "gap": None if ahead is None else ahead[0], "v_ahead": None if ahead is None else ahead[1],
               "why": out["plan"]["reason"], "emergency": bool(out["plan"].get("emergency")), "fallback": out.get("fallback"),
               "scored": bool(t < d.t[-1] - END_S)}
        for sec in (1, 2, 3):  # where each is `sec` later (path points are 0.2 s apart)
            q = i + int(sec * HZ)
            if len(path) > sec * 5 and q < len(d.t):
                ex, ey = path[sec * 5][0] - d.x[q], path[sec * 5][1] - d.y[q]
                hq = float(d.h[q])
                row[f"side_{sec}s"] = float(-ex * math.sin(hq) + ey * math.cos(hq))
        rows.append(row)
    return rows, {"limit_mph": round(limit / MPH), "steering": steer.__dict__}


# ------------------------------------------------------------------------------------------------ where they disagree
def _runs(mask, t, hold):
    out, i = [], 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(mask) and (mask[j + 1] or (j + 2 < len(mask) and mask[j + 2])):
            j += 1
        if t[j] - t[i] >= hold:
            out.append((i, j))
        i = j + 1
    return out


def disagreements(rows):
    R = [r for r in rows if r["scored"]]
    if not R:
        return []
    t = np.array([r["t"] for r in R])
    dv = np.array([r["a_plan"] - r["a_human"] for r in R])
    lat = np.array([r["lat_acc_diff"] if r["lat_acc_diff"] is not None else 0.0 for r in R])
    out = []
    for sign, what in ((-1, "slower"), (1, "faster")):
        for i, j in _runs(sign * dv > A_DIFF, t, A_HOLD):
            seg = R[i:j + 1]
            m = max(seg, key=lambda r: sign * (r["a_plan"] - r["a_human"]))
            gaps = [r["gap"] for r in seg if r["gap"] is not None]
            if what == "slower":
                kind = "planner brakes, human does not" if m["a_plan"] < -1.0 and m["a_human"] > -0.7 else \
                    "planner brakes harder" if m["a_plan"] < -1.0 else "planner holds back"
            else:
                braking = m["a_human"] < -0.7
                kind = "human brakes, planner does not" if braking and m["a_plan"] > -0.7 else \
                    "human brakes harder" if braking else "planner would go faster"
                if not gaps:
                    kind += " (nothing ahead on radar)"
            out.append(_event("speed", kind, seg, m, gaps))
    for i, j in _runs(np.abs(lat) > LAT_DIFF, t, A_HOLD):
        seg = R[i:j + 1]
        m = max(seg, key=lambda r: abs(r["lat_acc_diff"] or 0.0))
        out.append(_event("steering", "planner steers more to the " + ("left" if m["lat_acc_diff"] > 0 else "right"), seg, m, []))
    return sorted(out, key=lambda e: e["t0"])


def _event(axis, kind, seg, m, gaps):
    f = lambda v, n=1: None if v is None else round(v, n)
    return {"axis": axis, "kind": kind, "t0": f(seg[0]["t"]), "t1": f(seg[-1]["t"]), "video_frame": int(seg[0]["t"] * 20),
            "v": f(m["v"]), "a_human": f(m["a_human"]), "a_plan": f(m["a_plan"]), "wheel_human": f(m["wheel_human"]),
            "wheel_plan": f(m["wheel_plan"]), "gap": f(min(gaps)) if gaps else None, "why": m["why"]}


def summary(rows):
    R = [r for r in rows if r["scored"]]
    a = np.array([[r["a_human"], r["a_plan"]] for r in R])
    st = np.array([[r["wheel_human"], r["wheel_plan"], r["lat_acc_diff"]] for r in R if r["wheel_plan"] is not None and r["v"] > 8.0])
    side = {k: np.array([r[k] for r in R if k in r and r["v"] > 8.0]) for k in ("side_1s", "side_2s", "side_3s")}
    f = lambda q: None if not len(q) else round(float(np.sqrt(np.mean(np.square(q)))), 3)
    return {"minutes": round(len(R) * PLAN_EVERY / HZ / 60, 2),
            "accel_rms_diff": f(a[:, 1] - a[:, 0]) if len(a) else None,
            "accel_same_within_1": round(float(np.mean(np.abs(a[:, 1] - a[:, 0]) < 1.0)), 3) if len(a) else None,
            "wheel_rms_diff_deg": f(st[:, 1] - st[:, 0]) if len(st) else None,
            "lat_acc_rms_diff": f(st[:, 2]) if len(st) else None,
            **{k + "_rms": f(v) for k, v in side.items()},
            "emergency_ticks": sum(r["emergency"] for r in R), "fallback_ticks": sum(r["fallback"] is not None for r in R)}


def _job(a):
    seg, profile, limit = a
    try:
        d = load_comma2k19(seg)
    except ValueError as e:
        return {"drive": f"{Path(seg).parent.name}/{Path(seg).name}", "skipped": str(e)}, []
    rows, info = ride(d, limit, profile)
    return {"drive": d.name, **info, **summary(rows), "events": disagreements(rows)}, rows


def markdown(res, rows):
    from collections import Counter
    done = [r for r in res if "skipped" not in r]
    tot = summary(rows)
    kinds = Counter(e["kind"] for r in done for e in r["events"])
    mins = tot["minutes"]
    L = ["# Shadow mode: our planner next to a human driver", "",
         f"{len(done)} recorded minutes ({mins:.0f} min scored) of a real car's CAN bus, radar and position. Nothing was sent to any car.", "",
         "| | |", "|---|---|",
         f"| Acceleration, rms difference | {tot['accel_rms_diff']:.2f} m/s² |",
         f"| Within 1 m/s² of the human | {100 * tot['accel_same_within_1']:.0f}% of the time |",
         f"| Steering wheel, rms difference (above 8 m/s) | {tot['wheel_rms_diff_deg']:.1f}° |",
         f"| Sideways distance after 1 / 2 / 3 s, rms | {tot['side_1s_rms']:.2f} / {tot['side_2s_rms']:.2f} / {tot['side_3s_rms']:.2f} m |",
         f"| Ticks the planner called an emergency | {tot['emergency_ticks']} of {sum(r['scored'] for r in rows)} |",
         f"| Ticks without a usable plan | {tot['fallback_ticks']} |", "",
         "## Disagreements", "", f"More than {A_DIFF} m/s² apart, or {LAT_DIFF} m/s² sideways, for at least {A_HOLD} s.", "",
         "| What | Times | Per 10 min |", "|---|---:|---:|"]
    L += [f"| {k} | {n} | {10 * n / max(mins, 1e-9):.1f} |" for k, n in kinds.most_common()]
    ev = sorted(((r["drive"], e) for r in done for e in r["events"]),
                key=lambda q: -abs((q[1]["a_plan"] or 0) - (q[1]["a_human"] or 0)) if q[1]["axis"] == "speed" else 0)
    L += ["", "## Largest differences in speed control", "", "| Drive | Time | Speed | Human | Planner | Gap ahead | Planner's reason |",
          "|---|---|---:|---:|---:|---:|---|"]
    for n, e in [q for q in ev if q[1]["axis"] == "speed"][:25]:
        L.append(f"| {n.split('|')[-1]} | {e['t0']}–{e['t1']} s | {e['v']} m/s | {e['a_human']} | {e['a_plan']} | "
                 f"{'–' if e['gap'] is None else str(e['gap']) + ' m'} | {e['why']} |")
    L += ["", "## What this does not show", "",
          "- The lane is the human's own track with short wander taken out, so steering differences are smaller than against a surveyed lane.",
          "- The other cars come from the car's radar, not from our cameras. The radar sees only ahead.",
          "- Traffic lights and stop signs are unknown to the planner here: \"nothing ahead on radar\" often means the human stopped for one.",
          "- The planner may not change lanes here, because the recording does not say which lanes exist.",
          "- Every tick starts from the human's state. It shows different choices, not where they would have led.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("segments", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "runs" / "shadow"))
    ap.add_argument("--profile", default="normal")
    ap.add_argument("--limit-mph", type=float)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 3)))
    a = ap.parse_args()
    segs = a.segments or sorted(str(p.parent.parent) for p in DATA.glob("*/*/*/global_pose/frame_times"))
    jobs = [(s, a.profile, a.limit_mph and a.limit_mph * MPH) for s in segs]
    if a.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            got = list(ex.map(_job, jobs))
    else:
        got = [_job(j) for j in jobs]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res, rows = [g[0] for g in got], [r for g in got for r in g[1]]
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    with open(out / "ticks.jsonl", "w") as f:
        for g in got:
            for r in g[1]:
                f.write(json.dumps({"drive": g[0]["drive"], **r}) + "\n")
    md = markdown(res, rows)
    (out / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
