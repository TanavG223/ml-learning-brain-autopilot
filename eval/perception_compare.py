"""The same hazards driven with different eyes: what does it cost the brain to see through cameras?

    python -m eval.perception_compare                       # all scenarios x 2, 200 real crashes, three kinds of eyes
    python -m eval.perception_compare --modes truth,cameras,degraded,pixels -n 4 --real 400

    Ground truth        everything around, exactly. No car has this: it is the ceiling
    Geometric cameras   what four cameras could see (field of view, things hidden, range, weather), at exact positions
    Degraded cameras    the same, 80-120 ms late, with noise, misses and false alarms (perception/degrade.py)
    Pixel perception    four rendered pictures, 80-120 ms late -> ONNX detector -> tracker (perception/pixels.py)

Same scenarios, same seeds, same brain for each. The pictures are rendered by our own simulator and the detector was trained on
others of the same kind (other seeds): this shows that the loop closes on pixels, not how it would do on a real camera.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"truth": "Ground truth", "cameras": "Geometric cameras", "degraded": "Degraded cameras", "pixels": "Pixel perception"}
NEAR = 0.5  # m between the bodies, without touching: a near miss


def _job(a):
    suite, sid, seed, params, mode = a
    try:
        os.nice(8)
    except OSError:
        pass
    os.environ["FSD_BRAIN2_WRITE"] = "0"
    from eval.scenarios import failed
    from harness.session import Session
    s = Session(scenario=sid, driver="planner", seed=seed, params=params, weather="clear")
    s.perception = mode
    think, age, see = [], [], []
    tick = s.brain.tick

    def timed(msg):
        t = time.perf_counter()
        out = tick(msg)
        think.append((time.perf_counter() - t) * 1000)
        if mode == "pixels":
            if s.eyes.fed[2] is not None:
                age.append((msg["frame"]["t"] - s.eyes.fed[2]) * 1000)
                see.append(sum(s.eyes.ms.values()))
        return out
    s.brain.tick = timed
    while s.scenario.status == "running" and s.world.t < 45.0:
        s.step()
    r = s.scenario.summary()
    if mode == "degraded" and s.eyes._deg is not None:
        age = [s.eyes._deg.stats["latency_ms"] / max(s.eyes._deg.stats["messages"], 1)]
    return {"suite": suite, "id": sid, "mode": mode, "crash": bool(failed(r)), "touched": r["status"] == "collision",
            "at_fault": r["status"] == "collision" and r["collision"]["category"] == "at_fault", "gap": r["min_gap_m"],
            "reaction_s": r["reaction_s"], "age": age, "see": see, "think": think[2:]}


def jobs(n, real, modes, seed0=300):
    from eval.real_crashes import CASES, params_for
    from sim.scenarios import REGISTRY
    out = [("scenarios", sid, seed0 + k, None) for sid in sorted(REGISTRY) for k in range(n)]
    if real:
        by = {}
        for c in json.loads(CASES.read_text()):
            by.setdefault(c["sid"], []).append(c)
        rng, pick = random.Random(5), []
        for cs in by.values():
            rng.shuffle(cs)
        while len(pick) < real and any(by.values()):  # (every kind of crash, in turn: not only the commonest)
            pick += [by[k].pop() for k in sorted(by) if by[k]]
        for c in pick[:real]:
            p = params_for(c, random.Random(int(c["case"]) * 10 + int(c["veh"])))
            out.append(("real crashes", c["sid"], int(c["case"]) % 100000, p))
    return [(*j, m) for m in modes for j in out]


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(m - h, 0.0), min(m + h, 1.0)


def summarise(rows, modes):
    out = []
    for suite in dict.fromkeys(r["suite"] for r in rows):
        for m in modes:
            R = [r for r in rows if r["suite"] == suite and r["mode"] == m]
            n, k = len(R), sum(r["crash"] for r in R)
            q = lambda key, p: float(np.percentile(np.concatenate([r[key] for r in R if r[key]]), p)) if any(r[key] for r in R) else None
            rt = [r["reaction_s"] for r in R if r["reaction_s"] is not None]
            near = sum(not r["touched"] and r["gap"] is not None and r["gap"] < NEAR for r in R)
            out.append({"suite": suite, "mode": m, "runs": n, "crashes": k, "crash_rate": k / max(n, 1), "ci": wilson(k, n),
                        "at_fault": sum(r["at_fault"] for r in R), "near_misses": near, "near_rate": near / max(n, 1),
                        "reaction_s": float(np.median(rt)) if rt else None, "age_ms": q("age", 50),
                        "see_ms": [q("see", 50), q("see", 95)], "think_ms": [q("think", 50), q("think", 95)]})
    return out


def markdown(S, load):
    f = lambda v, d=0: "–" if v is None else f"{v:.{d}f}"
    L = ["# The same hazards, seen with different eyes", ""]
    for suite in dict.fromkeys(s["suite"] for s in S):
        L += [f"## {'Hazard scenarios (`eval/scenarios`)' if suite == 'scenarios' else 'Real crashes (`eval/real_crashes`)'}", "",
              "| Eyes | Runs | Crashes | Crash rate (95%) | At fault | Near misses | Reaction, median | Age of what it sees | Seeing, p50 / p95 | Thinking, p50 / p95 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for s in S:
            if s["suite"] == suite:
                L.append(f"| {NAMES[s['mode']]} | {s['runs']} | {s['crashes']} | {100 * s['crash_rate']:.1f}% ({100 * s['ci'][0]:.1f}–{100 * s['ci'][1]:.1f}) | "
                         f"{s['at_fault']} | {s['near_misses']} ({100 * s['near_rate']:.1f}%) | {f(s['reaction_s'], 2)} s | {f(s['age_ms'])}{' ms' if s['age_ms'] else ''} | "
                         f"{f(s['see_ms'][0])} / {f(s['see_ms'][1])} ms | {f(s['think_ms'][0])} / {f(s['think_ms'][1])} ms |")
        L.append("")
    L += [f"Near miss: bodies closer than {NEAR} m without touching. Reaction: from the moment the hazard can be seen. Seeing and thinking times "
          f"were taken with several drives running at once (load {load:.0f}), so they are higher than on a free machine: see `deploy/LATENCY.md`.", "",
          "Same scenarios, seeds and brain in every row. The pictures come from our own renderer and the detector was trained on synthetic "
          "pictures of the same kind (from other seeds). It has never seen a real photograph; these numbers say nothing about real cameras.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-n", type=int, default=2, help="draws per scenario")
    ap.add_argument("--real", type=int, default=200, help="real crashes")
    ap.add_argument("--modes", default="truth,cameras,pixels")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "runs" / "perception_compare"))
    a = ap.parse_args()
    modes = a.modes.split(",")
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs(a.n, a.real, modes), chunksize=2))
    S = summarise(rows, modes)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"table": S, "runs": [{k: v for k, v in r.items() if k not in ("age", "see", "think")}
                                                                       for r in rows]}, indent=0))
    md = markdown(S, os.getloadavg()[0])
    out.with_suffix(".md").write_text(md)
    print(md, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
