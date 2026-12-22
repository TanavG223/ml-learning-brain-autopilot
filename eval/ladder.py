"""Escalating stress ladder — push the brain until it breaks, to find its limit.

Levels L1 (= "extreme") .. L10 scale every hazard rate (jaywalkers, red-light runners, cut-ins,
brake-checkers, stalls, reckless drivers) and from L3 add the Chaos injector, firing hazards more and more often.
At each level we run a budget of episodes on city / highway / metro, then triage every crash with
counterfactual replays. The rungs:
  (b) brain at fault  -> this is a FAILURE: the brain's limit is the level below
  (a) sim bug         -> reported (the harness must be fixed, it is not the brain's limit)
  (c) unavoidable     -> fine (nothing, even 2.5 s earlier, avoids it once the cameras saw it)

Climbs until a level produces any at-fault crash (or --keep-going to map the whole curve). Every level's
run is ingested into the 2nd brain; the ladder summary becomes a note there too.

  uv run python -m eval.ladder --from 1 --to 10 --minutes 30 --duration 150
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_level(n, a, seed0):
    from eval import torture
    out = ROOT / "runs" / "ladder" / f"{a.tag}_L{n}"
    argv = ["--ladder", f"L{n}", "--ladder-maps", a.maps, "--hours", str(a.minutes / 60.0),
            "--duration", str(a.duration), "--scn-seeds", "0", "--seed0", str(seed0), "--workers", str(a.workers),
            "--out", str(out)]
    if getattr(a, "weather", ""):
        argv += ["--weather", a.weather]
    t0 = time.time()
    torture.main(argv)
    incs = json.loads((out / "incidents.json").read_text())
    eps = json.loads((out / "episodes.json").read_text())
    sim_s = sum(float(e.get("sim_s") or 0) for e in eps)
    cats = Counter(i["category"] for i in incs)
    km = sum(float(e.get("distance_m") or 0) for e in eps) / 1000.0
    fails = [i for i in incs if i["category"] == "b"]
    return {
        "level": n, "dir": str(out), "episodes": len(eps), "sim_min": round(sim_s / 60, 1), "km": round(km, 1),
        "categories": dict(cats), "at_fault": len(fails), "sim_bugs": cats.get("a", 0),
        "unavoidable": cats.get("c", 0), "unclear": cats.get("d", 0),
        "failures": [{"episode": i["episode"], "t": i["t"], "kind": i["kind"],
                      "why": (i.get("sim") or {}).get("category"), "repro": i.get("repro")} for i in fails][:12],
        "wall_s": round(time.time() - t0),
    }


def remember(summary, tag):
    try:
        from brain2.store import store
        s = store()
        lv = summary["levels"]
        top = summary["max_clean"]
        body = [f"Escalating stress ladder `{tag}` ({summary['maps']}). Highest level with **0 at-fault crashes**: "
                f"**L{top}**." if top else f"Escalating stress ladder `{tag}`: failed already at L1.", ""]
        for r in lv:
            body.append(f"- L{r['level']}: {r['episodes']} episodes, {r['sim_min']} sim-min, {r['km']} km → "
                        f"at fault {r['at_fault']}, unavoidable {r['unavoidable']}, sim bugs {r['sim_bugs']}, "
                        f"unclear {r['unclear']}")
        if summary.get("broke_at"):
            body += ["", f"Broke at L{summary['broke_at']}:"]
            for f in summary["levels"][-1]["failures"]:
                body.append(f"  - {f['episode']} t={f['t']} ({f['why']})")
        s.upsert(f"ladder:{tag}", "exam", f"Stress ladder {tag}: clean up to L{top}", "\n".join(body),
                 {"max_clean": top, "broke_at": summary.get("broke_at"), "tag": "ladder"},
                 confidence=min(1.0, top / 10.0))
        s.upsert("hub:ladder", "hub", "Stress ladder (find my limit)",
                 "How hard can traffic get before I make a mistake? Each run climbs hazard intensity L1..L10.")
        s.link(f"ladder:{tag}", "hub:ladder", "part_of")
        s.link("hub:ladder", "hub:exams", "related")
    except Exception as e:  # noqa: BLE001
        print("2nd brain note failed:", e)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="lo", type=int, default=1)
    ap.add_argument("--to", dest="hi", type=int, default=10)
    ap.add_argument("--minutes", type=float, default=30.0, help="sim-minutes per level (across maps)")
    ap.add_argument("--duration", type=float, default=150.0, help="seconds per episode")
    ap.add_argument("--maps", default="city,highway,metro")
    ap.add_argument("--seed0", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=4)  # (low load: the machine is in use)
    ap.add_argument("--keep-going", action="store_true", help="don't stop at the first failing level")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--weather", default="", help="'random' = every episode draws its own weather")
    a = ap.parse_args(argv)
    summary = {"tag": a.tag, "maps": a.maps, "levels": [], "max_clean": 0, "broke_at": None}
    path = ROOT / "runs" / "ladder" / f"{a.tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    seed = a.seed0
    for n in range(a.lo, a.hi + 1):
        print(f"\n===== ladder L{n} =====", flush=True)
        r = run_level(n, a, seed)
        seed += 1000
        summary["levels"].append(r)
        print(f"L{n}: {json.dumps({k: r[k] for k in ('episodes', 'sim_min', 'km', 'categories')})}", flush=True)
        if r["at_fault"] == 0:
            if summary["broke_at"] is None:
                summary["max_clean"] = n
        elif summary["broke_at"] is None:
            summary["broke_at"] = n
        path.write_text(json.dumps(summary, indent=1))
        if summary["broke_at"] is not None and not a.keep_going:
            break
    remember(summary, a.tag)
    print(json.dumps({"max_clean": summary["max_clean"], "broke_at": summary["broke_at"]}))
    print(f"ladder summary: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
