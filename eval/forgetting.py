"""Does learning something new cost it what it knew? Learn on world set A, then on set B, then go back to A.

    python -m eval.forgetting

    A   city streets in dry weather
    B   motorways, and heavy rain, snow and storms

Three states of the brain are compared, all starting from nothing but the priors: K0 (nothing learned), KA (after A) and KAB
(after A, then B). Learning is what it does for real: counting what it sees into its beliefs (brain2/), then practising on its own
mistakes (learn/practice.py). Everything is kept in a folder of its own; the brain's real memory is not touched. Learning uses
training seeds; the comparison uses unseen drives of A and of B (exam seeds), the same ones for each state.

    learned from A    KA  - K0   on A
    forgotten of A    KAB - KA   on A      (worse = forgetting)
    learned from B    KAB - KA   on B
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from eval.ablation import METRICS, ROOT, SEED0, compare, drives, run_settings, table

SETS = {"A": dict(maps=["city", "metro", "osm:chicago_loop", "osm:dc_downtown", "osm:phoenix_downtown", "osm:la_downtown"], weathers=["clear"]),
        "B": dict(maps=["highway", "highway", "city"], weathers=["heavy_rain", "snow", "storm"])}
LEARN_FROM = {"A": 300_000, "B": 350_000}  # training seeds; the drives compared are exam seeds


def _learn_drive(a):
    """One drive with its eyes open: what it sees is counted into the beliefs of `db`. Returns the case if it went wrong."""
    env, db, job = a
    os.environ.update(env, FSD_BRAIN2_DB=str(db), FSD_BRAIN2_WRITE="1")
    from brain2 import beliefs
    from eval.oversee import run_one
    from learn.practice import cost
    beliefs.reset_snapshot()
    r = run_one(job)
    beliefs.flush()
    if "error" in r:
        return None
    return {"map": job[0], "stress": job[1], "weather": job[2], "seed": job[3], "minutes": job[4], "profile": "normal", "cost": cost(r)}


def learn(name, folder, workers, per, minutes, tries) -> dict:
    """The brain in `folder` drives set `name` and learns from it. Returns what it then knows, as settings."""
    db, tuned = folder / "brain.sqlite", folder / "tuned.json"
    os.environ["FSD_BRAIN2_DB"] = str(db)
    from brain2 import beliefs
    from learn.practice import practise
    env = knows(folder)
    D = drives(1, per, minutes, seed0=LEARN_FROM[name], **SETS[name])
    with ProcessPoolExecutor(workers) as ex:
        got = [g for g in ex.map(_learn_drive, [(env, db, j) for _, j in D], chunksize=1) if g]
    beliefs.refresh(f"set {name}")
    worst = sorted(got, key=lambda c: -c["cost"])[:12]
    row = practise(worst, workers, tries, 12, seed=1, say=lambda *_: None, file=tuned) if tries else {}
    print(f"set {name}: {len(got)} drives, practice: {row.get('why', 'off')}", flush=True)
    return knows(folder)


def knows(folder) -> dict:
    from brain2 import beliefs
    os.environ["FSD_BRAIN2_DB"] = str(folder / "brain.sqlite")
    t = folder / "tuned.json"
    return {"FSD_BRAIN2_SNAPSHOT": json.dumps(beliefs.current_values()), "FSD_LEARNED_RISK": "1", "FSD_LEARNED_PREDICTOR": "1",
            "FSD_KNOBS": json.dumps(json.loads(t.read_text())["values"] if t.exists() else {})}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--per", type=int, default=12, help="unseen drives per block and set")
    ap.add_argument("--learn", type=int, default=36, help="drives it learns from in each set")
    ap.add_argument("--tries", type=int, default=5, help="practice: ways of judging tried (0: beliefs only)")
    ap.add_argument("--minutes", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "runs" / "forgetting"))
    a = ap.parse_args()
    t0 = time.time()
    folder = Path(a.out)
    shutil.rmtree(folder / "mind", ignore_errors=True)
    mind = folder / "mind"
    mind.mkdir(parents=True)
    states = {"K0: nothing learned": knows(mind)}
    states["KA: after A"] = learn("A", mind, a.workers, a.learn, a.minutes, a.tries)
    states["KAB: after A, then B"] = learn("B", mind, a.workers, a.learn, a.minutes, a.tries)
    res, md = {}, ["# Learning B after A: is A forgotten?", ""]
    for q, name in (("A", "A (city, dry)"), ("B", "B (motorway, bad weather)")):
        D = drives(a.blocks, a.per, a.minutes, seed0=SEED0 + (200_000 if q == "A" else 300_000), **SETS[q])
        got = run_settings(states, D, a.workers)
        B = [b for b, _ in D]
        after = dict(list(got.items())[1:])
        res[q] = {"against K0": compare(got, B), "against KA": compare(after, B)}
        md.append(table(res[q]["against K0"], f"Unseen drives of {name}", []).replace("# ", "## ", 1))
        k = res[q]["against KA"]["KAB: after A, then B"]
        md += [f"{'Forgotten of A' if q == 'A' else 'Learned from B'} (KAB - KA): " + "; ".join(
            f"{METRICS[m]} {k[m]['diff']:+.1f} [{k[m]['diff_ci'][0]:+.1f}, {k[m]['diff_ci'][1]:+.1f}]" for m in ("crashes", "near_misses", "cost")) + ".", ""]
    changed = {n: {k: v for k, v in s.items() if k in ("FSD_BRAIN2_SNAPSHOT", "FSD_KNOBS")} for n, s in states.items()}
    (folder / "result.json").write_text(json.dumps({"states": changed, "results": res, "at": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    md += ["The motion forecaster and the surprise model are trained offline and frozen on the car, so they can not forget between drives; "
           "they are the same in all three states.", ""]
    (folder / "report.md").write_text("\n".join(md))
    print("\n".join(md), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
