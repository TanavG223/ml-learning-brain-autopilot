"""Headless sweep with the Overseer watching: every stress level x weather on a map, N sim-minutes each.

Reports, per run, what the overseer saw (overlaps, crashes between other road users, deadlocked queues,
pop-in / pop-out in the ego's view, off-road, peds on freeways, buried/floating bodies, teleports, stuck
peds / ego, missed turns), the crash auditor's ego incidents, and traffic health (mean NPC speed, share
of NPCs stopped, peds and cyclists alive). Repairs are OFF by default so every problem counts.

  python -m eval.oversee --map osm:charlotte_uptown --minutes 4 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

STRESS = ["normal", "rush_hour", "rush_hour_hard", "merge", "extreme"]  # levels the simulator defines
WEATHER = ["clear", "rain", "heavy_rain", "fog", "snow", "storm"]


def run_one(job):
    try:
        os.nice(10)
    except OSError:
        pass  # already niced by the caller
    from eval.overseer import Overseer
    from harness.session import Session
    mp, stress, weather, seed, minutes, repair, *rest = job
    profile = rest[0] if rest else "normal"
    driver = rest[1] if len(rest) > 1 else "planner"       # "planner" | "naive" | "oracle"
    brake_at = rest[2] if len(rest) > 2 else None          # oracle: full braking from this moment on
    st = {"merge": "rush_hour_hard", "surprise": "normal", "chaos": "extreme"}.get(stress, stress)
    t0 = time.time()
    try:
        s = Session(mp, st, seed=seed, weather=weather, driver="naive" if driver == "naive" else "planner")
    except Exception as e:  # stress level not available on this map type
        return {"job": job, "error": f"{type(e).__name__}: {e}"}
    s.brake_from = brake_at
    if stress == "merge":
        import random
        s.start_on_ramp(random.Random(seed))
    else:
        s.tour = True
    if profile != "normal":
        s.command({"cmd": "profile", "value": profile})
    if stress == "surprise":
        from eval.exam import Wildcard
        s.world.scenario_hook = Wildcard(s.world, seed)
    elif stress == "chaos":
        from eval.torture import Chaos
        s.world.scenario_hook = Chaos(s.world, seed)
    ov = Overseer(s, label=f"{stress}/{weather}/{seed}", repair=repair, log=True, emit=False)
    aud = None
    try:
        from eval.audit import Auditor
        aud = Auditor(s, label=f"{stress}/{weather}/{seed}")
    except Exception:
        pass
    w = s.world
    n = int(minutes * 60 / 0.05)
    vs, stopped, peds, bikes, cars = [], [], [], [], []
    ego_d = still = 0.0
    longest, at, why = 0.0, None, None  # the longest the car stood in one place, when, and what it said
    px, py = w.ego.x, w.ego.y
    for k in range(n):
        s.step()
        if brake_at is not None and w.t >= brake_at:
            if w.t > brake_at + 9.0:
                break
        ov.step()
        if aud is not None:
            try:
                aud.check()
            except Exception:
                aud = None
        if k % 100 == 0:
            V = [v for v in w.vehicles.values() if not v.is_ego and not v.dead]
            if V:
                vs.append(sum(v.v for v in V) / len(V))
                stopped.append(sum(v.v < 0.3 for v in V) / len(V))
            cars.append(len(V))
            bikes.append(sum(1 for v in V if v.kind == "bike"))
            peds.append(sum(1 for p in w.peds.values() if not p.dead))
        ego_d += ((w.ego.x - px) ** 2 + (w.ego.y - py) ** 2) ** 0.5
        px, py = w.ego.x, w.ego.y
        still = still + 0.05 if w.ego.v < 0.3 else 0.0
        if still > longest:
            longest, at, why = still, round(w.t - still, 1), (s.plan or {}).get("reason")
        if s.left_map or (w.ego_collisions and w.t - w.ego_collisions[0]["t"] > 5.0):
            break  # drove off the edge of the map / the drive is over
    inc = Counter(i.get("kind") for i in (aud.incidents if aud else []))
    return {"job": job, "driver": driver, "brake_at": brake_at, "wall_s": round(time.time() - t0, 1), "overseer": ov.summary(),
            "incidents": dict(inc), "ego_km": round(ego_d / 1000, 2),
            "t": round(w.t, 1), "arrivals": s.arrivals, "left_map": s.left_map, "longest_stop": [round(longest, 1), at, why],
            "npc_collisions": w.npc_collisions, "gridlock": getattr(w, "gridlock_count", 0),
            "gridlock_why": dict(Counter(g["why"] for g in getattr(w, "gridlock", []))),
            "missed_turns": getattr(s, "missed_turns", 0),
            "violations": dict(Counter(v["rule"] for v in s.laws.violations)), "broke": s.laws.violations[:12],
            "ego_collisions": dict(Counter(c["category"] for c in w.ego_collisions)),
            # what happened, not just how often: who, when, how fast, and what the brain said it was doing
            "ego_collision_rows": w.ego_collisions[:6],
            "incident_rows": [{k: v for k, v in i.items() if k != "ring"} for i in (aud.incidents if aud else [])[:6]],
            "npc_v": round(sum(vs) / max(len(vs), 1), 2), "npc_stopped": round(sum(stopped) / max(len(stopped), 1), 3),
            "cars": round(sum(cars) / max(len(cars), 1)), "bikes": round(sum(bikes) / max(len(bikes), 1), 1),
            "peds": round(sum(peds) / max(len(peds), 1)),
            "examples": ov.issues[:6]}


def compare(rows):
    """The same worlds, driven by us, by the human baseline and (where we crashed) by the braking oracle."""
    rows = [r for r in rows if "error" not in r]
    out = ["", "| driver | worlds | km | worlds with a crash | at fault | crashes per 100 km | missed turns |", "|---|---|---|---|---|---|---|"]
    for d in ("planner", "naive"):
        q = [r for r in rows if r.get("driver", "planner") == d]
        if q:
            k = sum(r["ego_km"] for r in q)
            hit = [r for r in q if r["ego_collision_rows"]]
            out.append(f"| {d} | {len(q)} | {k:.0f} | {len(hit)} | {sum(r['ego_collision_rows'][0]['category'] == 'at_fault' for r in hit)} "
                       f"| {100 * len(hit) / max(k, 0.1):.1f} | {sum(r['missed_turns'] for r in q)} |")
    orc = {}
    for r in rows:
        if r.get("driver") == "oracle":
            orc.setdefault(r["job"][3], []).append(not r["ego_collision_rows"])
    if orc:
        ok = sum(any(v) for v in orc.values())
        out.append(f"\nOracle: of the {len(orc)} worlds we crashed in, {ok} could have been saved by braking as hard as the car can, "
                   f"1-4 s earlier; {len(orc) - ok} could not (hit while already braking or standing).")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="osm:charlotte_uptown")
    ap.add_argument("--stress", default=",".join(STRESS))
    ap.add_argument("--weather", default=",".join(WEATHER))
    ap.add_argument("--minutes", type=float, default=4.0)
    ap.add_argument("--seed0", type=int, default=7000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--worlds", type=int, default=0, help="N random worlds (seeds from --seed0), each with its own weather and traffic")
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--profile", default="normal", help="driving mode, or 'mix': another one for each world")
    ap.add_argument("--baselines", default="", help="also drive the same worlds as: naive (the human baseline), oracle (where "
                    "we crashed: the same drive, then full braking 1-4 s before)")
    ap.add_argument("--out", default="runs/oversee.jsonl")
    a = ap.parse_args()
    jobs = []
    k = 0
    for st in a.stress.split(","):
        for wx in a.weather.split(","):
            jobs.append((a.map, st, wx, a.seed0 + k, a.minutes, a.repair,
                         "normal" if a.profile == "mix" else a.profile))
            k += 1
    if a.worlds:
        from sim.maps.worldgen import conditions
        jobs = []
        for sd in range(a.seed0, a.seed0 + a.worlds):
            c = conditions(sd)
            jobs.append((f"osm:world_{sd}", c["stress"], c["weather"], sd, a.minutes, a.repair,
                         ("chill", "normal", "hurry", "madmax")[sd % 4] if a.profile == "mix" else a.profile))
    base = [b for b in a.baselines.split(",") if b]
    if "naive" in base:
        jobs += [(*j, *(("normal",) if len(j) < 7 else ()), "naive") for j in jobs]
    tot = Counter()
    km = hours = 0.0
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(a.out, "w") as f:
        def results(js):
            for fu in as_completed([ex.submit(run_one, j) for j in js]):
                r = fu.result()
                rows.append(r)
                f.write(json.dumps(r, default=str) + "\n")
                f.flush()
                yield r
        for r in results(jobs):
            if "error" in r:
                print("ERR", r["job"][1:4], r["error"])
                continue
            if r["driver"] != "planner":
                continue
            c = r["overseer"]["counts"]
            km, hours = km + r["ego_km"], hours + r["t"] / 3600
            tot.update(c)
            tot.update({"inc_" + k: v for k, v in r["incidents"].items()})
            tot.update({"law_" + k: v for k, v in r["violations"].items()})
            if a.worlds:  # hundreds of drives: one line for each that has something to look at
                ls = r["longest_stop"]
                hit = [x for x in r["ego_collision_rows"]]
                if hit or r["missed_turns"] or ls[0] > 75.0 or any(k != "near_miss" for k in r["incidents"]) or c.get("ego_stuck") or c.get("off_road"):
                    print(f"{r['job'][0][4:]} {r['job'][1]}/{r['job'][2]} {r['t']:.0f}s {r['ego_km']}km missed {r['missed_turns']} "
                          f"stop {ls} inc {r['incidents']} ov {dict(c)}", flush=True)
                    for x in hit:
                        print(f"      EGO HIT t={x['t']}: {x['category']} {x['other_kind']} #{x['other_id']} ego {x['ego_v']} other {x['other_v']} {x.get('why') or ''}", flush=True)
                continue
            print(f"{r['job'][1]:>15}/{r['job'][2]:<10} ego {r['ego_km']:5.2f} km  npc v {r['npc_v']:5.2f} "
                  f"stopped {r['npc_stopped']:.2f}  cars {r['cars']:3d} bikes {r['bikes']:4.1f} peds {r['peds']:3d}  "
                  f"npc-crashes {r['npc_collisions']} gridlock {r['gridlock']} {r['gridlock_why']} "
                  f"missed turns {r['missed_turns']}  laws broken {r['violations']}  overseer {dict(c)}  ego-incidents {r['incidents']} "
                  f"ego-collisions {r['ego_collisions']}", flush=True)
            for row in r.get("ego_collision_rows", ()):
                print(f"      EGO HIT  seed {r['job'][3]} t={row['t']}: {row['category']} — {row['other_kind']} #{row['other_id']}, "
                      f"ego {row['ego_v']} m/s, other {row['other_v']} m/s {row.get('why') or ''} {row.get('other_flags') or ''}", flush=True)
            for row in r.get("incident_rows", ()):
                if row.get("kind") != "crash":
                    print(f"      {str(row.get('kind')).upper()}  seed {r['job'][3]} t={row.get('t')}: {str(row.get('reason'))[:110]}", flush=True)
        print("TOTAL", dict(tot), f"{km:.0f} km, {hours:.1f} h")
        if "oracle" in base:
            # every world we crashed in, driven again the same way and then braked as hard as the car can, 1 to 4 s
            # before the crash: could anybody have stopped it by braking alone?
            again = [(*r["job"][:6], r["job"][6] if len(r["job"]) > 6 else "normal", "oracle", r["ego_collision_rows"][0]["t"] - k)
                     for r in rows if r.get("driver") == "planner" and r.get("ego_collision_rows") for k in (1.0, 2.0, 3.0, 4.0)]
            for _ in results(again):
                pass
    if base:
        print(compare(rows))


if __name__ == "__main__":
    main()
