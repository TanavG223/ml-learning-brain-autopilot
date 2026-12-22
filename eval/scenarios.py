"""Hazard-scenario sweep: every scripted scenario × N randomised parameter draws × drivers.

    uv run python -m eval.scenarios                 # all scenarios, 12 draws each
    uv run python -m eval.scenarios -n 40 -s cut_in_close,brake_check_scam
    uv run python -m eval.scenarios --drivers planner,naive,oracle

For each draw the planner, a naive human baseline and (when the planner fails) an oracle
"instant full brake at hazard onset" driver are run on the *same* parameters.

Gate (exit 1 on failure): the planner must not collide in any draw that the oracle avoids,
and must never be at fault. Draws where even the oracle collides are reported as
"not avoidable by braking alone" — they still count against us if a swerve could have saved it,
so they are listed for review rather than hidden.
"""
from __future__ import annotations

import argparse
import os
import json
import multiprocessing as mp
import random
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REAR_END_OK = {"tailgater_lead_brake"}  # being hit from behind by a tailgater is not a planner failure


def _run(args):
    sid, seed, driver, params = args
    from sim.scenarios import REGISTRY, sample_params
    from harness.session import Session
    if params is None:
        # deterministic (hash() is salted per process); same draw as eval.scenario_trace / eval.torture
        params = sample_params(sid, random.Random(seed * 7919 + sum(map(ord, sid))))
    s = Session(scenario=sid, driver=driver, seed=seed, params=params,
                weather=os.environ.get("FSD_WEATHER", "clear"))
    t0 = time.time()
    while s.scenario.status == "running" and s.world.t < 45.0:
        s.step()
    out = s.scenario.summary()
    out.update(driver=driver, seed=seed, wall_s=round(time.time() - t0, 2),
               violations=[v.get("rule") for v in s.laws.violations] if driver == "planner" else [])
    del REGISTRY
    return out


def failed(r):
    if r["status"] != "collision":
        return False
    cat = r["collision"]["category"]
    if r["id"] in REAR_END_OK and cat == "rear_ended":
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=12, help="parameter draws per scenario")
    ap.add_argument("-s", "--scenarios", default="all")
    ap.add_argument("--drivers", default="planner,naive")
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("-j", type=int, default=max(1, mp.cpu_count() - 2))
    a = ap.parse_args()
    from sim.scenarios import REGISTRY, sample_params
    sids = list(REGISTRY) if a.scenarios == "all" else a.scenarios.split(",")
    drivers = a.drivers.split(",")
    jobs, plist = [], {}
    for sid in sids:
        for i in range(a.n):
            seed = a.seed0 + i
            p = sample_params(sid, random.Random(seed * 7919 + sum(map(ord, sid))))
            plist[(sid, seed)] = p
            for d in drivers:
                jobs.append((sid, seed, d, p))
    t0 = time.time()
    with mp.Pool(a.j) as pool:
        res = pool.map(_run, jobs, chunksize=1)
    # oracle reruns for planner failures
    need = [(r["id"], r["seed"], "oracle", plist[(r["id"], r["seed"])]) for r in res
            if r["driver"] == "planner" and failed(r)]
    if need:
        with mp.Pool(a.j) as pool:
            res += pool.map(_run, need, chunksize=1)
    by = {}
    for r in res:
        by.setdefault((r["id"], r["seed"]), {})[r["driver"]] = r

    rows, gate_fail = [], []
    for sid in sids:
        rs = [by[(sid, a.seed0 + i)] for i in range(a.n)]
        row = {"id": sid, "name": REGISTRY[sid]["name"], "road": REGISTRY[sid]["road"], "n": a.n}
        for d in drivers:
            dr = [x[d] for x in rs if d in x]
            rts = [x["reaction_s"] for x in dr if x["reaction_s"] is not None]
            gaps = [x["min_gap_m"] for x in dr if x["min_gap_m"] is not None and x["status"] != "collision"]
            row[d] = {"collisions": sum(1 for x in dr if failed(x)),
                      "any_contact": sum(1 for x in dr if x["status"] == "collision"),
                      "reaction_med_s": round(statistics.median(rts), 2) if rts else None,
                      "reaction_max_s": round(max(rts), 2) if rts else None,
                      "min_gap_m": round(min(gaps), 2) if gaps else None,
                      "max_decel": round(min(x["max_decel"] for x in dr), 2) if dr else None}
        for x in rs:
            pr = x.get("planner")
            if pr and failed(pr):
                orc = x.get("oracle")
                avoidable = orc is not None and orc["status"] != "collision"
                pr["oracle_avoids"] = avoidable
                gate_fail.append({"id": sid, "seed": pr["seed"], "params": pr["params"],
                                  "collision": pr["collision"], "oracle_avoids": avoidable,
                                  "note": pr["note"]})
        rows.append(row)
    must_fix = [g for g in gate_fail if g["oracle_avoids"] or g["collision"]["category"] == "at_fault"]
    report = {"passed": not must_fix, "draws_per_scenario": a.n, "scenarios": len(sids),
              "runs": len(res), "wall_s": round(time.time() - t0, 1),
              "planner_failures": gate_fail, "must_fix": len(must_fix), "rows": rows}
    out = ROOT / "runs" / f"scenarios_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    (out / "runs.json").write_text(json.dumps(res, default=str))
    lines = [f"# Hazard scenarios — {'PASS' if report['passed'] else 'FAIL'}", "",
             f"{len(sids)} scenarios × {a.n} randomised draws; drivers: {', '.join(drivers)}", "",
             "| scenario | road | planner crashes | naive crashes | planner reaction (median / max s) "
             "| naive reaction (median) | planner min gap m | planner max decel |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        P, N = r.get("planner", {}), r.get("naive", {})
        lines.append(f"| {r['name']} | {r['road']} | {P.get('collisions')}/{a.n} | {N.get('collisions')}/{a.n} | "
                     f"{P.get('reaction_med_s')} / {P.get('reaction_max_s')} | {N.get('reaction_med_s')} | "
                     f"{P.get('min_gap_m')} | {P.get('max_decel')} |")
    tot_p = sum(r.get("planner", {}).get("collisions", 0) for r in rows)
    tot_n = sum(r.get("naive", {}).get("collisions", 0) for r in rows)
    lines += ["", f"**Totals:** planner {tot_p} crashes, naive human baseline {tot_n} crashes "
              f"out of {len(sids) * a.n} draws each.", ""]
    if gate_fail:
        lines += ["## Planner failures", ""]
        for g in gate_fail:
            lines.append(f"- `{g['id']}` seed {g['seed']}: {g['note']} — oracle brake "
                         f"{'AVOIDS (must fix)' if g['oracle_avoids'] else 'also crashes'}; params {g['params']}")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report: {out / 'report.md'}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
