"""Real crashes, replayed at their real speeds.

NHTSA CISS (in-depth investigated police-reported tow-away crashes, 2020-2024) codes, for every vehicle,
the *critical pre-crash event*: what made the crash imminent from that driver's seat ("other vehicle
stopped in lane", "other vehicle from the crossing street across our path", ...). For the vehicle the
crash happened TO, that is the hazard our brain has to survive. Many vehicles also carry their event
data recorder's last 5 s (speed every 0.5 s, brake on/off). Each such real crash becomes one draw of
the matching scripted scenario, with its parameters set from the recording:

  * our speed        = the victim's recorded speed 5 s before impact
  * the other speed  = the other vehicle's recorded speed (when it has a recorder too)
  * the lead's decel = the other vehicle's hardest recorded deceleration (lead-braking crashes)
  * when the threat shows = when the real driver first braked + 1.5 s (a typical human perception-
                            reaction time), when they braked at all; otherwise the scenario's own draw
  * crossing crashes are put on a collision course (arrival-time difference near 0): they did collide

Every case is run with the planner, the naive-human baseline and (on a planner failure) the
'instant full brake at onset' oracle, like eval.scenarios. The human in the real car crashed in every
one of them by definition.

    uv run --project data python -I eval/real_crashes.py extract    # CISS parquet -> eval/real_crash_cases.json
    uv run python -m eval.real_crashes run [-j 4] [--per 40]        # replay through the brain
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "eval" / "real_crash_cases.json"
SRC = ROOT / "datasets" / "processed" / "nhtsa" / "ciss"
PRT = 1.5  # s: typical human perception-reaction time (threat visible -> first brake)

# CISS critical pre-crash event (GV.CRITEVENT) -> what happened to this vehicle. Meanings checked against
# the investigators' written summaries (CRASH.SUMMARY) of sample cases.
EVENTS = {
    "50": "other vehicle stopped in our lane",
    "51": "other vehicle slower in our lane",
    "52": "other vehicle decelerating in our lane",
    "54": "other vehicle in our lane, opposite direction",
    "60": "other vehicle from the adjacent lane, over the left line",
    "61": "other vehicle from the adjacent lane, over the right line",
    "62": "oncoming vehicle over the left line (turning left across our path)",
    "63": "oncoming vehicle over the right line",
    "64": "other vehicle from the parking lane / entering traffic",
    "65": "from the crossing street, turning into our direction",
    "66": "from the crossing street, straight across our path",
    "70": "from a driveway, turning into our direction",
    "72": "from a driveway, turning into the opposite direction",
    "80": "pedestrian in the roadway",
    "87": "animal in the roadway",
}


def _sid(ev, hw):
    return {
        "50": "lead_stopped_highway" if hw else "lead_stopped_city",
        "51": "slow_vehicle_highway" if hw else None,
        "52": "lead_hard_brake" if hw else "lead_brake_city",
        "54": "wrong_way_highway" if hw else "wrong_way_city",
        "60": "sideswipe_drift" if hw else None,
        "61": "sideswipe_drift" if hw else None,
        "62": None if hw else "left_turn_across_path",
        "63": None if hw else "head_on_crossover",
        "64": None if hw else "car_pulls_out",
        "65": None if hw else "rtor_into_ego",
        "66": None if hw else "red_light_runner",
        "70": None if hw else "driveway_pull_out",
        "72": None if hw else "driveway_pull_out",
        "80": None if hw else "ped_dart_midblock",
        "87": "animal_crossing" if hw else None,
    }.get(ev)


# ------------------------------------------------------------------------------------------- extract
def extract():
    import duckdb
    c = duckdb.connect()

    def T(name):
        return f"read_parquet('{SRC}/{name}/*/*.parquet', hive_partitioning=true, union_by_name=true)"

    gv = c.execute(f"""select CASEID, VEHNO, CRITEVENT, SPEEDLIMIT, cast(CASEWGT as double) w
                       from {T('GV')} where CRITEVENT in ({','.join(repr(k) for k in EVENTS)})""").fetchall()
    # speed (1010, km/h) and service brake (1040, 0/1) every 0.5 s before the first recorded event
    rows = c.execute(f"""select CASEID, VEHNO, PCODE, cast(PTIME as double) t, cast(PVALUE as double) v
                         from {T('EDRPRECRASH')} where PCODE in ('1010', '1040') and EDREVENTNO = '1'
                         and cast(PTIME as double) between -5.0 and 0.0 and cast(PVALUE as double) < 9000""").fetchall()
    edr = {}
    for cid, vn, code, t, v in rows:
        edr.setdefault((cid, vn), {}).setdefault(code, {})[round(t, 1)] = v
    nveh = dict(c.execute(f"select CASEID, count(*) from {T('GV')} group by 1").fetchall())
    out = []
    for cid, vn, ev, lim, w in gv:
        me = edr.get((cid, vn), {})
        spd = me.get("1010", {})
        if -5.0 not in spd or len(spd) < 8:
            continue  # no usable recording of our own speed
        limit = float(lim) if lim not in (None, "") and float(lim) < 200 else None
        v5 = spd[-5.0] / 3.6
        if v5 < 2.0:
            continue  # standing start: not the hazard-at-speed situation the scenarios build
        brake = me.get("1040", {})
        t_brake = None
        for t in sorted(spd):  # earliest braking: pedal on, or speed falling > 1.5 m/s per 0.5 s
            if t > -0.5:
                break
            on = brake.get(t, 0.0) >= 1.0
            drop = (spd.get(t, 0) - spd.get(round(t + 0.5, 1), spd.get(t, 0))) / 3.6 > 1.5 * 0.5 * 2
            if on or drop:
                t_brake = -t
                break
        other = None
        if nveh.get(cid) == 2:
            ovn = "2" if vn == "1" else "1"
            osp = edr.get((cid, ovn), {}).get("1010", {})
            if len(osp) >= 6:
                ts = sorted(osp)
                dec = max(((osp[a] - osp[b]) / 3.6 / (b - a) for a, b in zip(ts, ts[1:]) if b - a > 0), default=0.0)
                other = {"v_end": osp[ts[-1]] / 3.6, "v5": osp[ts[0]] / 3.6, "max_decel": dec}
        hw = (limit or 0) >= 80.0 or v5 > 22.0
        sid = _sid(ev, hw)
        if sid is None:
            continue
        out.append({"case": cid, "veh": vn, "event": ev, "what": EVENTS[ev], "sid": sid, "weight": w,
                    "limit_kmh": limit, "v5": round(v5, 2), "v0": round(spd.get(0.0, spd[max(spd)]) / 3.6, 2),
                    "t_brake": t_brake, "other": other})
    CASES.write_text(json.dumps(out, indent=0))
    by = {}
    for o in out:
        by[o["sid"]] = by.get(o["sid"], 0) + 1
    print(f"{len(out)} real crashes with a recorder -> {CASES}")
    for k, n in sorted(by.items(), key=lambda kv: -kv[1]):
        print(f"  {k:24s} {n}")


# ---------------------------------------------------------------------------------------------- run
def params_for(case, rng):
    """Scenario parameters for one real crash (the scenario's own draw for what the recording can't say)."""
    from sim.scenarios import REGISTRY, sample_params
    sid = case["sid"]
    spec = REGISTRY[sid]["params"]
    p = sample_params(sid, rng)
    p["_real"] = f"CISS case {case['case']} veh {case['veh']}: {case['what']}"

    def put(k, v):
        if k in spec:
            p[k] = float(v)
    put("v", case["v5"])
    o = case.get("other") or {}
    if o:
        for k in ("v_r", "v_t", "v_o", "v_ww", "actor_v", "v_c", "v_lead"):
            if k in spec:
                put(k, max(o["v_end"] if k != "v_lead" else o["v5"], 0.5))
        if "decel" in spec and o.get("max_decel", 0) > 1.0:
            put("decel", min(o["max_decel"], 10.0))
    if case.get("t_brake") is not None:
        for k in ("ttc",):
            if k in spec:
                lo, hi = spec[k]
                put(k, min(max(case["t_brake"] + PRT, 0.8), hi * 1.3))
    for k in ("delta", "dt"):
        if k in spec:
            put(k, rng.uniform(-0.3, 0.3))  # they did meet: on a collision course
    return p


def _job(args):
    case, driver = args
    from eval.scenarios import _run
    rng = random.Random(int(case["case"]) * 10 + int(case["veh"]))  # (same draw every run)
    p = params_for(case, rng)
    r = _run((case["sid"], int(case["case"]) % 100000, driver, p))
    r["case"], r["what"], r["weight"] = case["case"], case["what"], case["weight"]
    return r


def run(a):
    import multiprocessing as mp
    from eval.scenarios import failed
    cases = json.loads(CASES.read_text())
    rng = random.Random(a.seed)
    by = {}
    for c in cases:
        by.setdefault(c["sid"], []).append(c)
    pick = []
    for sid, cs in sorted(by.items()):
        rng.shuffle(cs)
        pick += cs[:a.per]
    if a.only:
        pick = [c for c in pick if c["sid"] in a.only.split(",")]
    t0 = time.time()
    jobs = [(c, d) for c in pick for d in ("planner", "naive")]
    with mp.Pool(a.j) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    fails = [r for r in res if r["driver"] == "planner" and failed(r)]
    key = {(c["case"], c["veh"]): c for c in pick}
    orc = []
    if fails:
        need = [(next(c for c in pick if c["case"] == r["case"] and c["sid"] == r["id"]), "oracle") for r in fails]
        with mp.Pool(a.j) as pool:
            orc = pool.map(_job, need, chunksize=1)
    o_by = {(r["case"], r["id"]): r for r in orc}
    rows = {}
    for r in res:
        row = rows.setdefault(r["id"], {"n": 0, "planner": 0, "naive": 0, "what": r["what"]})
        if r["driver"] == "planner":
            row["n"] += 1
        row[r["driver"]] += failed(r)
    lines = [f"# Real crashes replayed ({len(pick)} CISS crashes, {time.time() - t0:.0f} s)", "",
             "Every one of these crashes really happened to the human driver. Our speed, the other vehicle's "
             "speed and the moment the threat showed come from the cars' own recorders.", "",
             "| scenario | real event | cases | planner crashes | naive-human crashes |", "|---|---|---|---|---|"]
    for sid, row in sorted(rows.items()):
        lines.append(f"| {sid} | {row['what']} | {row['n']} | {row['planner']} | {row['naive']} |")
    tp = sum(r["planner"] for r in rows.values())
    tn = sum(r["naive"] for r in rows.values())
    lines += ["", f"**Totals:** planner {tp}, naive human {tn}, out of {len(pick)} real crashes.", ""]
    must = []
    if fails:
        lines += ["## Planner failures", ""]
        for r in fails:
            o = o_by.get((r["case"], r["id"]))
            av = o is not None and o["status"] != "collision"
            if av or r["collision"]["category"] == "at_fault":
                must.append(r)
            lines.append(f"- `{r['id']}` CISS {r['case']}: {r['note']} ({r['collision']['category']}) — oracle "
                         f"{'AVOIDS (must fix)' if av else 'also crashes'}; params "
                         f"{ {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r['params'].items()} }")
    out = ROOT / "runs" / f"real_crashes_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "runs.json").write_text(json.dumps(res + orc, default=str))
    print("\n".join(lines))
    print(f"must fix: {len(must)}   report: {out / 'report.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "run"])
    ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--per", type=int, default=40, help="cases per scenario")
    ap.add_argument("--only", default="")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "extract":
        extract()
    else:
        run(a)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
