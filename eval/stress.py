"""Headless stress test + regression gate.

    uv run python -m eval.stress --map city --stress extreme --episodes 20 --duration 180

Writes runs/stress_<timestamp>/report.json and report.md. Exit code 1 if the gate fails
(any at-fault collision or any law violation by the ego).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import time
from collections import Counter
from pathlib import Path

from harness.session import Session
from sim.world import DT

ROOT = Path(__file__).resolve().parent.parent


def run_episode(args):
    map_name, stress, seed, duration, profile = args
    t0 = time.time()
    s = Session(map_name, stress, seed)
    s.profile = profile
    if map_name == "metro":
        s.command({"cmd": "tour", "on": True})  # alternate city places and highway exits
    ticks = int(duration / DT)
    emergencies = 0
    min_ttc = None
    hard_brakes = 0
    prev_em = False
    speeds = []
    for i in range(ticks):
        s.step()
        p = s.plan or {}
        em = bool(p.get("emergency"))
        if em and not prev_em:
            emergencies += 1
        prev_em = em
        if p.get("min_ttc") is not None:
            min_ttc = p["min_ttc"] if min_ttc is None else min(min_ttc, p["min_ttc"])
        if s.world.ego.a < -4.0:
            hard_brakes += 1
        if i % 20 == 0:
            speeds.append(s.world.ego.v)
    w = s.world
    return {
        "map": map_name, "stress": stress, "seed": seed, "profile": profile, "duration_s": duration,
        "distance_m": round(s.distance_m, 1),
        "avg_speed_mph": round(statistics.mean(speeds) / 0.44704, 1) if speeds else 0.0,
        "arrivals": s.arrivals,
        "collisions": w.ego_collisions,
        "at_fault": sum(1 for c in w.ego_collisions if c["category"] == "at_fault"),
        "violations": s.laws.violations,
        "emergency_events": emergencies,
        "hard_brake_ticks": hard_brakes,
        "min_ttc_s": min_ttc,
        "npc_collisions": w.npc_collisions,
        "wall_s": round(time.time() - t0, 1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="city", choices=["city", "highway", "metro", "both", "all"])
    ap.add_argument("--stress", default="extreme", choices=["off", "normal", "extreme"])
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--profile", default="normal")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    a = ap.parse_args(argv)
    maps = {"both": ["city", "highway"], "all": ["city", "highway", "metro"]}.get(a.map, [a.map])
    jobs = [(m, a.stress, a.seed0 + i, a.duration, a.profile) for m in maps for i in range(a.episodes)]
    t0 = time.time()
    with mp.Pool(min(a.workers, len(jobs))) as pool:
        results = pool.map(run_episode, jobs)
    wall = time.time() - t0
    total_km = sum(r["distance_m"] for r in results) / 1000
    at_fault = sum(r["at_fault"] for r in results)
    collisions = sum(len(r["collisions"]) for r in results)
    violations = sum(len(r["violations"]) for r in results)
    cats = Counter(c["category"] for r in results for c in r["collisions"])
    vcats = Counter(v["rule"] for r in results for v in r["violations"])
    passed = at_fault == 0 and violations == 0
    summary = {
        "passed": passed, "episodes": len(results), "sim_hours": round(len(results) * a.duration / 3600, 2),
        "km": round(total_km, 2), "collisions": collisions, "at_fault": at_fault,
        "collision_categories": dict(cats), "violations": violations, "violation_rules": dict(vcats),
        "emergency_events": sum(r["emergency_events"] for r in results),
        "arrivals": sum(r["arrivals"] for r in results),
        "min_ttc_s": min((r["min_ttc_s"] for r in results if r["min_ttc_s"] is not None), default=None),
        "npc_collisions": sum(r["npc_collisions"] for r in results),
        "wall_s": round(wall, 1),
    }
    out = ROOT / "runs" / f"stress_{time.strftime('%Y%m%d_%H%M%S')}_{a.map}_{a.stress}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"args": vars(a), "summary": summary, "episodes": results}, indent=2))
    lines = [f"# Stress report — {a.map} / {a.stress}", "",
             f"**Gate: {'PASS' if passed else 'FAIL'}** (0 at-fault collisions and 0 violations required)", "",
             "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    lines += ["", "## Episodes", "", "| map | seed | km | mph | arrivals | collisions | at-fault | violations | emergencies |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['map']} | {r['seed']} | {r['distance_m'] / 1000:.2f} | {r['avg_speed_mph']} | {r['arrivals']} | "
                     f"{len(r['collisions'])} | {r['at_fault']} | {len(r['violations'])} | {r['emergency_events']} |")
    details = [(r["seed"], c) for r in results for c in r["collisions"]]
    if details:
        lines += ["", "## Collisions", ""] + [f"- seed {sd}: {json.dumps(c)}" for sd, c in details]
    vdet = [(r["seed"], v) for r in results for v in r["violations"]]
    if vdet:
        lines += ["", "## Violations", ""] + [f"- seed {sd}: {json.dumps(v)}" for sd, v in vdet]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"report: {out / 'report.md'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
