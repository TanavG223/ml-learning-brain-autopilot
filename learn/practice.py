"""Practice: learn from the brain's own mistakes.

1. Collect. Every drive that went wrong — on screen (runs/live_incidents.jsonl) or in a stress sweep
   (runs/worlds_*.jsonl) — becomes a case: the same world, traffic, weather and driving mode, up to just past
   the moment it went wrong. Crashes, near misses, missed turns, broken laws, standing about.
2. Practise. The cases are driven again with slightly different judgement (planner/knobs.py): a simple
   evolutionary search, each candidate judged on what a passenger would mind.
3. Prove. A candidate that does better on its mistakes is only kept if it is no worse on fresh random worlds
   it has never driven (new ones every time), so it cannot just memorise the replays. Then it is written to
   planner/tuned.json, which every new drive reads, with a line in learn/practice_log.jsonl.

The exam worlds are never used here.

    uv run python -m learn.practice                    # one round
    uv run python -m learn.practice --watch            # keep going: a round whenever there are new mistakes
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "learn" / "practice_cases.json"
LOG = ROOT / "learn" / "practice_log.jsonl"
LIVE = ROOT / "runs" / "live_incidents.jsonl"
FRESH_FROM, FRESH_TO = 100_000, 500_000     # worlds for the proof: not the sweeps' seeds, not the live ones, not the exam's
EXAM_SEED0 = 500_000                        # (eval/exam.py: hazards drawn from seeds from here on are exam material)

# what a passenger would mind, in the same currency
COST = {"crash_ours": 100.0, "crash_theirs": 45.0, "missed": 15.0, "law": 10.0, "near_miss": 3.0, "off_road": 5.0}


def cost(r: dict) -> float:
    """One number for a drive: lower is better."""
    if "error" in r:
        return 0.0
    c = 0.0
    for x in r["ego_collision_rows"][:1]:
        c += COST["crash_ours"] if x["category"] == "at_fault" else COST["crash_theirs"]
    inc = r["incidents"]
    c += COST["missed"] * min(r["missed_turns"], 3) + COST["law"] * min(sum(r["violations"].values()), 4)
    c += COST["near_miss"] * min(inc.get("near_miss", 0), 5) + COST["off_road"] * min(inc.get("off_road", 0), 3)
    c += min(max(r["longest_stop"][0] - 45.0, 0.0) / 5.0, 25.0)       # (standing longer than a long red light)
    # getting there: metres per second on average, so that sitting still is never the safe answer
    return c - 1.0 * r["ego_km"] * 1000.0 / max(r["t"], 1.0)


def _drive(args):
    case, knobs = args
    os.environ["FSD_KNOBS"] = json.dumps(knobs)
    from eval.oversee import run_one
    try:
        r = run_one((case["map"], case["stress"], case["weather"], case["seed"], case["minutes"], False,
                     case.get("profile", "normal")))
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    return {k: r[k] for k in ("error", "ego_collision_rows", "missed_turns", "violations", "incidents",
                              "longest_stop", "ego_km", "t") if k in r}


# ---------------------------------------------------------------- 1. the mistakes
def collect() -> list[dict]:
    """Every mistake on file as a case, newest first; one per world."""
    from sim.maps.worldgen import HOLDOUT, conditions
    out: dict = {}

    def add(world, t, kind, when, stress=None, weather=None, profile="normal"):
        if world >= HOLDOUT:
            return
        c = conditions(world)
        k = str(world)
        if k in out and out[k]["when"] >= when:
            return
        live = stress is None
        if (world % 1_000_000 if live else world) >= EXAM_SEED0:
            return            # its surprise hazards come from the exam's part of the seeds: hands off
        out[k] = {"map": f"osm:world_{world}", "seed": world % 1_000_000 if live else world,
                  "stress": stress or c["stress"], "weather": weather or c["weather"], "profile": profile,
                  "minutes": round(min(t + 10.0, 240.0) / 60.0, 2), "kind": kind, "when": when}

    for f in sorted(glob.glob(str(ROOT / "runs" / "worlds_*.jsonl"))):
        when = os.path.getmtime(f)
        for line in open(f):
            r = json.loads(line)
            if "error" in r or r.get("driver", "planner") != "planner":
                continue
            _, stress, weather, seed, *rest = r["job"]
            prof = rest[2] if len(rest) > 2 else "normal"
            bad = None
            if r["ego_collision_rows"]:
                bad = ("crash", r["ego_collision_rows"][0]["t"])
            elif r["missed_turns"]:
                bad = ("missed turn", r["t"])
            elif r["violations"]:
                bad = ("law", max(v.get("t", r["t"]) for v in r["broke"]))
            elif r["longest_stop"][0] > 75.0:
                bad = ("stood about", r["t"])
            elif r["incidents"].get("off_road"):
                bad = ("off the road", r["t"])
            if bad and re.fullmatch(r"osm:world_\d+", r["job"][0]):
                add(int(r["job"][0].split("_")[1]), bad[1], bad[0], when, stress, weather, prof)
    if LIVE.exists():
        when = os.path.getmtime(LIVE)
        for i, line in enumerate(LIVE.read_text().splitlines()):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            m = re.match(r"osm:world_(\d+):(\w+):", str(r.get("label", "")))
            if m and r.get("kind") in ("crash", "near_miss", "off_road") and r.get("t", 999.0) < 230.0:
                add(int(m[1]), r["t"], "live " + r["kind"], when - 1e-3 * i)
    return sorted(out.values(), key=lambda c: -c["when"])


# ---------------------------------------------------------------- 2. practise, 3. prove
def _total(pool, cases, knobs):
    rs = list(pool.map(_drive, [(c, knobs) for c in cases], chunksize=1))
    return [cost(r) for r in rs], rs


def _crashes(rs):
    return sum(bool(r.get("ego_collision_rows")) for r in rs)


def _vary(base, rng, size):
    from planner.knobs import KNOBS
    new = dict(base)
    for k in rng.sample(sorted(KNOBS), rng.choice((2, 3, 4))):
        lo, hi = KNOBS[k][3:]
        new[k] = round(min(max(new[k] + rng.gauss(0.0, size) * (hi - lo), lo), hi), 3)
    return new


def practise(cases, workers=4, tries=6, n_fresh=15, seed=None, say=print, file=None):
    """`file`: where what it learns is kept (and read from first), instead of planner/tuned.json (eval/forgetting.py)."""
    from planner import knobs as K
    if file is not None:
        K.FILE = Path(file)
    rng = random.Random(seed if seed is not None else int(time.time()))
    os.environ.pop("FSD_KNOBS", None)
    K.load()
    base = K.current()
    with ProcessPoolExecutor(workers) as pool:
        c0, r0 = _total(pool, cases, base)
        still = [i for i, r in enumerate(r0) if c0[i] > 3.0]
        say(f"{len(cases)} past mistakes driven again: {_crashes(r0)} still crash, {len(still)} still go wrong somehow")
        if not still:
            return {"kept": False, "why": "nothing left to learn from these", "cases": len(cases)}
        best, bc, br = base, c0, r0
        for k in range(tries):
            cand = _vary(best, rng, 0.25 if k < tries // 2 else 0.12)
            c, r = _total(pool, cases, cand)
            better = sum(c) < sum(bc) - 1.0 and _crashes(r) <= _crashes(br)
            say(f"  try {k + 1}: cost {sum(c):.0f} against {sum(bc):.0f}, crashes {_crashes(r)}{'  <- better' if better else ''}")
            if better:
                best, bc, br = cand, c, r
        moved = {k: [base[k], best[k]] for k in base if best[k] != base[k]}
        row = {"cases": len(cases), "cost": [round(sum(c0), 1), round(sum(bc), 1)],
               "crashes": [_crashes(r0), _crashes(br)], "moved": moved}
        if not moved:
            return {**row, "kept": False, "why": "no better judgement found"}
        # the proof: worlds nobody has practised on, the same ones for both
        from sim.maps.worldgen import conditions
        fresh = []
        for sd in rng.sample(range(FRESH_FROM, FRESH_TO), n_fresh):
            q = conditions(sd)
            fresh.append({"map": f"osm:world_{sd}", "seed": sd, "stress": q["stress"], "weather": q["weather"], "minutes": 3.0,
                          "profile": rng.choice(("chill", "normal", "normal", "hurry", "madmax"))})
        f0, g0 = _total(pool, fresh, base)
        f1, g1 = _total(pool, fresh, best)
    row["fresh"] = [round(sum(f0), 1), round(sum(f1), 1)]
    row["fresh_crashes"] = [_crashes(g0), _crashes(g1)]
    ok = _crashes(g1) <= _crashes(g0) and sum(f1) <= sum(f0) + 1.0
    say(f"fresh worlds: cost {sum(f1):.0f} against {sum(f0):.0f}, crashes {_crashes(g1)} against {_crashes(g0)} -> {'kept' if ok else 'not kept'}")
    if ok:
        tmp = K.FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"values": best, "learned": time.strftime("%Y-%m-%d %H:%M"), "from": row}, indent=1))
        tmp.replace(K.FILE)
    return {**row, "kept": ok, "why": "held up on fresh worlds" if ok else "did not hold up on fresh worlds"}


def round_(a, say=print):
    done = json.loads(CASES.read_text()) if CASES.exists() else {}
    cases = [c for c in collect() if not c["kind"].startswith("live") or a.live]
    new = [c for c in cases if done.get(c["map"], 0.0) < c["when"]]
    # the newest mistakes first, and a few old ones so that nothing learned is lost again
    rng = random.Random(int(time.time()))
    old = [c for c in cases if c not in new]
    pick = new[:a.cases] + rng.sample(old, min(len(old), max(a.cases // 3, a.cases - len(new))))
    if len(new) < a.least or not pick:
        return None
    row = practise(pick, a.workers, a.tries, a.fresh, say=say)
    row["at"] = time.strftime("%Y-%m-%d %H:%M")
    with open(LOG, "a") as f:
        f.write(json.dumps(row) + "\n")
    done.update({c["map"]: c["when"] for c in pick})
    CASES.write_text(json.dumps(done, indent=0))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cases", type=int, default=16)
    ap.add_argument("--tries", type=int, default=6)
    ap.add_argument("--fresh", type=int, default=15)
    ap.add_argument("--least", type=int, default=1, help="only when there are at least this many new mistakes")
    ap.add_argument("--no-live", dest="live", action="store_false")
    ap.add_argument("--list", action="store_true", help="only show what there is to learn from")
    ap.add_argument("--watch", action="store_true", help="keep going, a round whenever there are new mistakes")
    a = ap.parse_args()
    if a.list:
        from collections import Counter
        cs = collect()
        print(len(cs), "mistakes on file:", dict(Counter(c["kind"] for c in cs)))
        return
    while True:
        row = round_(a)
        if row:
            print(json.dumps(row), flush=True)
        if not a.watch:
            break
        time.sleep(600.0)


if __name__ == "__main__":
    main()
