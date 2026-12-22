"""What is each learned part worth? The same unseen drives with one part switched off at a time.

    python -m eval.ablation                        # 5 seed blocks x 24 drives x 6 settings
    python -m eval.ablation --blocks 8 --per 36

Drives are the exam's: maps and hazards put together at random from seeds >= 500,000, with kinds of hazard that never occur in
training. Every setting gets the same drives, so differences are taken drive by drive. Intervals are 95%, from a bootstrap that
draws seed blocks first and drives inside them second: with few blocks they are wide, and they are meant to be.

Results are totals only. Never look at a single drive from here to fix something: then it stops being an exam.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED0, BLOCK = 510_000, 10_000    # the exam's half of the seeds, away from the ones eval/exam.py sits
SWITCHES = ("FSD_BRAIN2_SNAPSHOT", "FSD_LEARNED_RISK", "FSD_LEARNED_PREDICTOR", "FSD_KNOBS")
METRICS = {  # what a drive is judged on -> how it is written down
    "crashes": "crashes per 100 drives", "at_fault": "at-fault crashes per 100 drives", "near_misses": "near misses per 100 drives",
    "law": "law violations per 100 drives", "km_h": "average speed (km/h)", "cost": "practice cost per drive (lower is better)"}
SCALE = {"crashes": 100, "at_fault": 100, "near_misses": 100, "law": 100, "km_h": 1, "cost": 1}


def knowledge() -> dict:
    """What the brain knows now, frozen, as settings."""
    from brain2.beliefs import current_values
    f = ROOT / "planner" / "tuned.json"
    return {"FSD_BRAIN2_SNAPSHOT": json.dumps(current_values()), "FSD_LEARNED_RISK": "1", "FSD_LEARNED_PREDICTOR": "1",
            "FSD_KNOBS": json.dumps(json.loads(f.read_text())["values"] if f.exists() else {})}


def settings(k: dict) -> dict:
    off = {"FSD_BRAIN2_SNAPSHOT": "{}", "FSD_LEARNED_RISK": "0", "FSD_LEARNED_PREDICTOR": "0", "FSD_KNOBS": "{}"}
    out = {"everything on": dict(k)}
    for name, key in (("no beliefs", "FSD_BRAIN2_SNAPSHOT"), ("no surprise model", "FSD_LEARNED_RISK"),
                      ("no motion forecaster", "FSD_LEARNED_PREDICTOR"), ("no practice (tuned.json)", "FSD_KNOBS")):
        out[name] = dict(k, **{key: off[key]})
    out["nothing learned"] = off
    return out


def drives(blocks, per, minutes, seed0=SEED0, maps=None, weathers=None, stress="surprise") -> list:
    from eval.exam import MAPS
    maps = maps or MAPS
    weathers = weathers or ["clear"] * 6 + ["rain", "heavy_rain", "fog", "snow"]
    out = []
    for b in range(blocks):
        for i in range(per):
            seed = seed0 + b * BLOCK + i
            out.append((b, (maps[i % len(maps)], stress, random.Random(seed).choice(weathers), seed, minutes, False)))
    return out


def one(a):
    """One drive under one setting -> its numbers."""
    env, job = a
    for k in SWITCHES:
        os.environ[k] = env[k]
    os.environ["FSD_BRAIN2_WRITE"] = "0"
    from brain2 import beliefs
    from eval.oversee import run_one
    from learn.practice import cost
    beliefs.reset_snapshot()
    r = run_one(job)
    if "error" in r:
        return None
    c = r["ego_collision_rows"]
    return {"crashes": float(bool(c)), "at_fault": float(any(x["category"] == "at_fault" for x in c[:1])),
            "near_misses": float(r["incidents"].get("near_miss", 0)), "law": float(sum(r["violations"].values())),
            "km_h": 3600.0 * r["ego_km"] / max(r["t"], 1.0), "cost": cost(r)}


def interval(D, B, n=4000, seed=0):
    """Mean of D (one number per drive) and its 95% interval: blocks drawn first, drives inside them second."""
    rng = np.random.default_rng(seed)
    groups = [D[B == b] for b in np.unique(B)]
    means = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        means[i] = np.mean([g[rng.integers(0, len(g), len(g))].mean() for g in (groups[k] for k in pick)])
    return float(np.mean([g.mean() for g in groups])), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(per_setting: dict, B) -> dict:
    """{setting: {metric: {"mean", "ci", "diff", "diff_ci"}}} against the first setting, drive by drive."""
    names = list(per_setting)
    ok = np.array([all(per_setting[n][i] is not None for n in names) for i in range(len(B))])
    B = np.asarray(B)[ok]
    A = {n: {m: np.array([r[m] for r, k in zip(per_setting[n], ok) if k]) * SCALE[m] for m in METRICS} for n in names}
    out = {}
    for n in names:
        out[n] = {}
        for m in METRICS:
            mean, lo, hi = interval(A[n][m], B)
            d, dlo, dhi = interval(A[n][m] - A[names[0]][m], B)
            out[n][m] = {"mean": mean, "ci": [lo, hi], "diff": d, "diff_ci": [dlo, dhi]}
    return out


def verdict(r, better_low=True):
    lo, hi = r["diff_ci"]
    if lo <= 0.0 <= hi:
        return "no measurable difference"
    return "worse" if (lo > 0) == better_low else "better"


def table(res: dict, title: str, notes) -> str:
    first = next(iter(res))
    L = [f"# {title}", "", *notes, "", "| Setting | " + " | ".join(METRICS.values()) + " |", "|---|" + "---:|" * len(METRICS)]
    for n, r in res.items():
        L.append(f"| {n} | " + " | ".join(f"{r[m]['mean']:.1f} [{r[m]['ci'][0]:.1f}, {r[m]['ci'][1]:.1f}]" for m in METRICS) + " |")
    L += ["", f"Difference to *{first}*, on the same drives. An interval that contains 0 means the difference was not measurable.", "",
          "| Setting | " + " | ".join(METRICS.values()) + " |", "|---|" + "---:|" * len(METRICS)]
    for n, r in res.items():
        if n != first:
            L.append(f"| {n} | " + " | ".join(
                f"{'**' if verdict(r[m]) != 'no measurable difference' else ''}{r[m]['diff']:+.1f} [{r[m]['diff_ci'][0]:+.1f}, {r[m]['diff_ci'][1]:+.1f}]"
                f"{'**' if verdict(r[m]) != 'no measurable difference' else ''}" for m in METRICS) + " |")
    return "\n".join(L) + "\n"


def run_settings(sets: dict, D, workers) -> dict:
    jobs = [(env, job) for env in sets.values() for _, job in D]
    with ProcessPoolExecutor(workers) as ex:
        got = list(ex.map(one, jobs, chunksize=1))
    return {n: got[i * len(D):(i + 1) * len(D)] for i, n in enumerate(sets)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--per", type=int, default=24, help="drives per block")
    ap.add_argument("--minutes", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "runs" / "ablation"))
    a = ap.parse_args()
    if a.blocks < 5:
        ap.error("fewer than 5 seed blocks says nothing about chance")
    t0 = time.time()
    k = knowledge()
    D = drives(a.blocks, a.per, a.minutes)
    res = compare(run_settings(settings(k), D, a.workers), [b for b, _ in D])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"knowledge": k, "blocks": a.blocks, "per_block": a.per, "minutes": a.minutes,
                                                    "at": time.strftime("%Y-%m-%d %H:%M"), "results": res}, indent=1))
    md = table(res, "What each learned part is worth", [
        f"{a.blocks} seed blocks of {a.per} unseen drives, {a.minutes:g} minutes each, the same drives for every setting. "
        "Mean and 95% interval (bootstrap over blocks, then drives).",
        *([] if k["FSD_KNOBS"] != "{}" else ["", "planner/tuned.json does not exist: \"no practice\" is the same as \"everything on\"."])])
    out.with_suffix(".md").write_text(md)
    print(md, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
