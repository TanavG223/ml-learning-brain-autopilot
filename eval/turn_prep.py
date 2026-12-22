"""Turn-prep exam: does the car get into the lane its route needs in time, or miss the turn?

Each case starts the ego in rush-hour traffic a few blocks before a turn / exit, in a lane that cannot
make it. It passes if the car is on the way to its destination once it is past the last place to change
lanes, and fails (a detour) if the way there has become much longer.

  uv run python -m eval.turn_prep gen 48 11 runs/turn_prep/cases.json     # make 48 cases (seed 11)
  uv run python -m eval.turn_prep run runs/turn_prep/cases.json            # drive them (4 workers)
  uv run python -m eval.turn_prep one clear 20 runs/turn_prep/cases.json 0 12 [trace,ids]

A/B: set FSD_LC_LEGACY=1 to drive the same cases with the lane logic from before 2026-12-18 (route
lane wanted only on the last block, no signal, full-distance gaps only).
Results are repeatable (PYTHONHASHSEED is pinned for the workers). `run` prints one summary line and
every case that was not made, with what the brain said it was doing near the end.
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
import re
import subprocess
import sys

MAP = "osm:charlotte_uptown"
DETOUR_M = 150.0  # the way got this much longer = the turn was missed


def gen(n: int, seed: int, out: str):
    from harness.session import Session
    s = Session(map_name=MAP, seed=seed, stress="rush_hour", weather="clear")
    m = s.world.map
    lanes = m.lanes
    rng = random.Random(seed * 7919 + 13)
    dests = list(m.destinations)
    drive = [ln for ln in lanes.values() if ln.kind == "drive" and (ln.left or ln.right)]
    cases = []
    while len(cases) < n:
        d = rng.choice(dests)
        r = s._route_for(d)
        a2 = rng.choice(drive)  # the lane where the route's lane change has to happen at the latest
        if r.cost(a2.id, 0.0) == float("inf") or not r.wanted_lane_change(a2.id, 0.0):
            continue
        lid, back = a2.id, 0.0
        want = rng.uniform(120.0, 400.0)  # start this far before the last chance
        ok = True
        while back + a2.lc_ok_until < want:
            preds = [p for p in lanes[lid].predecessors if r.best_successor(p) == lid]
            if not preds:
                ok = False
                break
            lid = rng.choice(preds)
            back += lanes[lid].length
            if lanes[lid].kind == "drive" and r.wanted_lane_change(lid, 0.0):
                ok = False  # an earlier forced change: a different case
                break
        ln = lanes[lid]
        if not ok or ln.kind != "drive" or lid == a2.id or ln.length < 14:
            continue
        s0 = min(max(8.0, ln.length * 0.15), ln.length - 5.0)
        need = r.lane_need(lid, s0)
        cases.append(dict(dest=d.id, lane=lid, s0=round(s0, 1), dlast=round(back - s0 + a2.lc_ok_until, 1),
                          room=round(a2.lc_ok_until, 1), fw=bool(ln.freeway), n=need[1] if need else 0))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(cases, open(out, "w"))
    print(f"{len(cases)} cases → {out} (freeway {sum(c['fw'] for c in cases)})")


def one(weather: str, seed: int, path: str, i0: int, n: int, trace: set):
    from sim.nav import Route  # the referee's own yardstick, not the brain's router
    from harness.session import Session
    cases = json.load(open(path))
    s = Session(map_name=MAP, seed=seed, stress="rush_hour", weather=weather)
    w = s.world
    m = w.map
    for ci, cs in enumerate(cases[i0:i0 + n]):
        d = next(x for x in m.destinations if x.id == cs["dest"])
        yard = Route(m, d)  # the yardstick for "how far is it from here"
        ln, dlast = m.lanes[cs["lane"]], cs["dlast"]
        ego = w.ego
        ego.lane, ego.s, ego.v, ego.d, ego.d_dot = ln, cs["s0"], min(6.0, ln.speed_limit * 0.5), 0.0, 0.0
        ego.lc_T, ego.lc_dir, ego.route = 0.0, None, []
        ego.update_pose()
        if getattr(w, "_bubble", None):  # traffic lives around the ego: re-seed it at the new start
            for vid in [k for k, v in w.vehicles.items() if not v.is_ego]:
                del w.vehicles[vid]
            w.peds.clear()
            w._bubble_update()
            w._populate()
            w._rebuild_arrays()
        s.set_destination(d.id)
        r = s.route
        col0, t0 = len(w.ego_collisions), w.t
        dist, prev, stopped, hard, lcs, was_lc = 0.0, (ego.x, ego.y), 0, 0, 0, False
        reasons = collections.Counter()
        est0 = est = yard.follow_cost(ego.lane.id, ego.s)
        out = "timeout"
        for k in range(3600):
            s.step()
            e = w.ego
            dist += math.hypot(e.x - prev[0], e.y - prev[1])
            prev = (e.x, e.y)
            stopped += e.v < 0.3
            hard += e.a < -4.0
            lcs += e.in_lane_change and not was_lc
            was_lc = e.in_lane_change
            plan = s.plan or {}
            if dist > dlast - 80:
                reasons[re.sub(r"#\d+", "#", str(plan.get("reason") or ""))[:64]] += 1
            if (i0 + ci) in trace and k % 10 == 0:
                lw = getattr(s.planner, "_lane_want", (None, 0.0, None))
                cd = plan.get("candidates") or []
                whys = collections.Counter(re.sub(r"#\d+", "#", c["why"])[:60] for c in cd
                                           if c["name"].startswith("Change") and not c["ok"])
                print(f"  t{k * 0.05:5.1f} d{dist:4.0f}/{dlast:.0f} {e.lane.id[-16:]} s{e.s:4.0f}/{e.lane.lc_ok_until:.0f} "
                      f"v{e.v:4.1f} want={lw[0]} urg={lw[1]:.2f} need={lw[2][:3] if lw[2] else None} "
                      f"signal={e.blinker} | {dict(whys.most_common(2))} | {str(plan.get('reason'))[:56]}", flush=True)
            if len(w.ego_collisions) > col0:
                out = "CRASH"
                break
            if s.route is not r:
                out = "made"  # arrived
                break
            if dist > dlast + 25.0 and not e.in_lane_change:
                est = dist + yard.follow_cost(e.lane.id, e.s)
                out = "MISSED" if est - est0 > DETOUR_M else "made"
                break
        row = dict(i=i0 + ci, out=out, t=round(w.t - t0, 1), dlast=round(dlast), dist=round(dist), fw=cs["fw"],
                   added=round(est - est0), stopped_s=round(stopped * 0.05, 1), hard_s=round(hard * 0.05, 1), lcs=int(lcs),
                   top=[f"{c}x {x}" for x, c in reasons.most_common(4)] if out != "made" else [])
        if out == "CRASH":
            row["crash"] = str(w.ego_collisions[-1])[:300]
        print(json.dumps(row), flush=True)


def run(path: str, workers: int = 4):
    cases = json.load(open(path))
    per = math.ceil(len(cases) / workers)
    env = dict(os.environ, PYTHONHASHSEED="0")
    procs = []
    for p in range(workers):
        wx = "rain" if p % 2 else "clear"
        procs.append(subprocess.Popen(
            ["nice", "-n", "10", sys.executable, "-m", "eval.turn_prep", "one", wx, str(20 + p), path, str(p * per), str(per)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env))
    rows, errs = [], []
    for pr in procs:
        txt, _ = pr.communicate()
        rows += [json.loads(ln) for ln in txt.splitlines() if ln.startswith("{")]
        if pr.returncode:
            errs.append(txt[-1500:])
    c = collections.Counter(r["out"] for r in rows)
    print(f"{len(rows)} cases: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
          + f" · detour metres {sum(max(r['added'], 0) for r in rows if r['out'] == 'MISSED')}"
          + f" · mean time {sum(r['t'] for r in rows) / max(len(rows), 1):.0f} s"
          + f" · hard braking {sum(r['hard_s'] for r in rows):.0f} s · lane changes {sum(r['lcs'] for r in rows)}")
    for r in sorted(rows, key=lambda r: r["i"]):
        if r["out"] != "made":
            print(f"  #{r['i']} {r['out']} t={r['t']} freeway={r['fw']} lane changes={r['lcs']} | "
                  + "; ".join(r["top"])[:220] + r.get("crash", ""))
    for e in errs:
        print("WORKER FAILED:\n" + e)
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "gen":
        gen(int(a[1]), int(a[2]), a[3])
    elif a and a[0] == "one":
        one(a[1], int(a[2]), a[3], int(a[4]), int(a[5]), {int(x) for x in a[6].split(",")} if len(a) > 6 else set())
    elif a and a[0] == "run":
        run(a[1], int(a[2]) if len(a) > 2 else 4)
    else:
        print(__doc__)
