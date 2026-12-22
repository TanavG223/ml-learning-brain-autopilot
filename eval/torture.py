"""Sped-up headless torture test with the independent Auditor (eval/audit.py) wired into every episode.

    uv run python -m eval.torture --hours 8                    # full run, ~8 sim-hours of stress
    uv run python -m eval.torture --hours 0.5 --scn-seeds 2    # smoke run
    uv run python -m eval.torture --repro '<job json>' --at 123.4      # replay + trace one incident
    uv run python -m eval.torture --triage runs/torture_<ts>           # (re)run counterfactual triage only

Job families
  stress    every map (city, highway, metro, all osm: maps) at stress "extreme"
  mayhem    custom stress levels far beyond "extreme" (jaywalk/reckless/cutin/hardbrake/stall rates ×2-5)
  chaos     "extreme" + an injector that keeps throwing scripted hazards at the ego: children / adults darting
            out mid-block, crowds rushing a crosswalk, bikes swerving in, wrong-way drivers in the ego lane,
            stalled trucks / debris ahead (highway too)
  scenario  every scenario in sim.scenarios.REGISTRY × N seeds (planner), run 2 s past the outcome

Every crash is triaged with counterfactual branches (deep-copied session at the right instant):
full -8 m/s² brake and swerves left / right started 0.5, 1.0, 1.5, 2.5 s before contact. See report.md.
Writes runs/torture_<ts>/{report.md, incidents.json, episodes.json}.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEADS = (0.5, 1.0, 1.5, 2.5)
CF_MODES = ("brake", "left", "right", "brake_left", "brake_right")
SIM_BUG_KINDS = {"missed_collision", "late_collision", "tunnel", "phantom_collision", "npc_missed",
                 "export_mismatch", "nan", "teleport", "spawn_overlap"}
CRASH_KINDS = {"crash", "missed_collision", "late_collision", "tunnel"}


def code_hash():
    """Hash of the stack's source, to detect edits between the episodes and their triage replays."""
    import hashlib
    h = hashlib.sha1()
    for d in ("sim", "planner", "laws", "nav", "safety", "learn"):
        for f in sorted((ROOT / d).rglob("*.py")):
            h.update(f.read_bytes())
    return h.hexdigest()[:12]


# ------------------------------------------------------------------------------------------ configs
def register_levels():
    """Custom stress levels beyond "extreme" (patched into sim.world.STRESS in-process; file untouched)."""
    from sim.world import STRESS
    c, h = STRESS["city"]["extreme"], STRESS["highway"]["extreme"]
    STRESS["city"]["mayhem"] = {**c, "cars": 130, "bikes": 45, "peds": 220, "jaywalk": 0.5, "late": 0.5,
                                "reckless": 0.15, "runner_late": 0.15, "runner_reckless": 0.06, "cutin": 0.6,
                                "hardbrake": 5.0, "stall": 20.0}
    STRESS["highway"]["mayhem"] = {**h, "cars": 230, "cutin": 0.7, "hardbrake": 5.0, "stall": 20.0}
    STRESS["metro"]["mayhem"] = {**STRESS["city"]["mayhem"], "cars": 230, "cutin": 0.7}
    # crowds: lots of slow, reckless pedestrians, few cars
    STRESS["city"]["crowd"] = {**c, "cars": 60, "bikes": 40, "peds": 400, "jaywalk": 0.6, "late": 0.6,
                               "reckless": 0.3, "hardbrake": None, "stall": None}
    STRESS["metro"]["crowd"] = {**STRESS["city"]["crowd"], "cars": 120}
    # rush hour: dense, impatient traffic (stop-and-go waves, constant merging/cut-ins, brake lights)
    STRESS["highway"]["rush"] = {**h, "cars": 340, "cutin": 0.5, "hardbrake": 7.0, "stall": 40.0}
    STRESS["city"]["rush"] = {**c, "cars": 190, "bikes": 55, "peds": 260, "jaywalk": 0.3, "late": 0.35,
                              "reckless": 0.06, "runner_late": 0.1, "runner_reckless": 0.02, "cutin": 0.4,
                              "hardbrake": 8.0, "stall": 40.0}
    STRESS["metro"]["rush"] = {**STRESS["city"]["rush"], "cars": 330, "cutin": 0.5}
    # "real life, but busy": dense traffic that constantly makes you react — red-light runners
    # (T-bone threats), cut-ins, sudden braking, stalls, jaywalkers
    STRESS["city"]["tbone"] = {**STRESS["city"]["rush"], "cars": 210, "runner_late": 0.25,
                               "runner_reckless": 0.08, "late": 0.45, "reckless": 0.1, "cutin": 0.55,
                               "hardbrake": 5.0, "stall": 30.0, "jaywalk": 0.4}
    STRESS["metro"]["tbone"] = {**STRESS["city"]["tbone"], "cars": 340, "cutin": 0.6}
    STRESS["highway"]["tbone"] = {**h, "cars": 320, "cutin": 0.65, "hardbrake": 4.5, "stall": 30.0}
    # escalating ladder L1..L10 ("find its max"): every hazard rate scales with the level; traffic
    # density saturates (an endless jam isn't harder, just slower). L1 == extreme.
    for m in ("city", "highway", "metro"):
        e = STRESS[m]["extreme"]
        for n in range(1, LADDER_TOP + 1):
            f = 1.0 + 0.5 * (n - 1)  # 1.0 .. 5.5
            lv = dict(e)
            lv["cars"] = int(e["cars"] * min(1.0 + 0.15 * (n - 1), 1.9))
            for k, cap in (("jaywalk", 0.9), ("late", 0.9), ("reckless", 0.5), ("runner_late", 0.4),
                           ("runner_reckless", 0.25), ("cutin", 0.95)):
                if e.get(k):
                    lv[k] = min(e[k] * f, cap)
            for k, floor in (("hardbrake", 2.0), ("stall", 8.0)):
                if e.get(k):
                    lv[k] = max(e[k] / f, floor)
            if e.get("peds"):
                lv["peds"] = int(e["peds"] * min(1.0 + 0.2 * (n - 1), 2.5))
            if e.get("bikes"):
                lv["bikes"] = int(e["bikes"] * min(1.0 + 0.15 * (n - 1), 2.0))
            STRESS[m][f"L{n}"] = lv


LADDER_TOP = 10


def ladder_chaos_every(n):
    """Chaos injector period for ladder level n (none below L3; down to every ~2-4 s at the top)."""
    if n < 3:
        return None
    k = 1.0 + 0.35 * (n - 3)
    return (6.0 / k, 14.0 / k)


# ------------------------------------------------------------------------------------------ chaos
class Chaos:
    """Scenario hook for stress worlds: every few seconds, script a hazard in front of the ego.

    Uses only public helpers from sim.scenarios (add_actor / add_vehicle / chain_poly). Deterministic per seed."""

    def __init__(self, world, seed, every=(6.0, 14.0), kinds=None):
        self.rng = random.Random(seed * 7919 + 17)
        self.every = every
        self.next_t = world.t + self.rng.uniform(4.0, 8.0)
        self.active = []
        self.log = []
        self.kinds = kinds

    def _ego_path_ids(self, w, length):
        from sim.scenarios import straight_succ
        lanes = w.map.lanes
        ego = w.ego
        ids = [ego.lane.id] + [r for r in ego.route[:6]]
        acc = ego.lane.length - ego.s + sum(lanes[i].length for i in ids[1:])
        cur = lanes[ids[-1]]
        while acc < length:
            nxt = straight_succ(lanes, cur)
            if nxt is None:
                break
            ids.append(nxt)
            cur = lanes[nxt]
            acc += cur.length
        return ids

    def __call__(self, w):
        self.tick_actors(w)
        for ac in list(self.active):
            if getattr(ac, "dead", False) or (ac.id not in w.actors and ac.id not in w.vehicles):
                self.active.remove(ac)
        ego = w.ego
        if w.t < self.next_t or ego.v < 3.0 or self.active:
            return
        self.next_t = w.t + self.rng.uniform(*self.every)
        from sim.world import is_hw
        hw = is_hw(ego.lane)
        kinds = ["wrongway", "stall_truck", "debris", "cutin_bike"] if hw else \
            ["child", "ped", "ped", "crowd", "wrongway", "stall_truck", "bike_swerve", "debris"]
        if self.kinds:
            kinds = [k for k in kinds if k in self.kinds] or kinds
        kind = self.rng.choice(kinds)
        try:
            self._inject(w, kind, hw)
        except Exception as e:  # noqa: BLE001 - a map where the hazard does not fit; skip
            self.log.append({"t": round(w.t, 2), "kind": kind, "skipped": f"{type(e).__name__}: {e}"})

    def _inject(self, w, kind, hw):
        import numpy as np

        from sim.geometry import Polyline
        from sim.scenarios import add_actor, add_vehicle, chain_poly
        lanes = w.map.lanes
        ego = w.ego
        rng = self.rng
        ttc = rng.uniform(1.2, 4.0)
        ahead = max(12.0, ego.v * ttc)
        ids = self._ego_path_ids(w, ahead + 200)
        path = chain_poly(lanes, ids, ego.s)
        if path.length < ahead + 5:
            raise ValueError("path too short")
        x, y, h = (float(v) for v in path.at(ahead))
        nx, ny = math.sin(h), -math.cos(h)  # unit vector to the right of travel
        lw = lanes[ids[0]].width
        made = []
        if kind in ("child", "ped", "crowd"):
            n = 1 if kind != "crowd" else rng.randint(4, 9)
            side = rng.choice((1, -1))
            for k in range(n):
                off = lw / 2 + rng.uniform(0.8, 2.0)
                along = rng.uniform(-3, 3) if n > 1 else 0.0
                px, py = x + math.cos(h) * along, y + math.sin(h) * along
                p0 = (px + side * nx * off, py + side * ny * off)
                p1 = (px - side * nx * (off + 12), py - side * ny * (off + 12))
                ac = add_actor(w, "child" if kind == "child" else "ped", Polyline(np.array([p0, p1])), 0.0,
                               rng.uniform(1.4, 4.5) if kind != "crowd" else rng.uniform(1.0, 2.5),
                               flags=("darting", "chaos"))
                if rng.random() < 0.3:
                    ac.flags.add("freezes")
                made.append(ac)
        elif kind == "wrongway":
            dist = rng.uniform(70, 180) if not hw else rng.uniform(150, 300)
            fwd = chain_poly(lanes, ids, ego.s, length=dist + 40)
            rev = Polyline(fwd.pts[::-1])
            v = rng.uniform(6, 13) if not hw else rng.uniform(15, 30)
            made.append(add_actor(w, "car", rev, max(0.0, rev.length - min(dist, fwd.length - 5)), v,
                                  flags=("wrongway", "chaos")))
        elif kind == "stall_truck":
            from sim.scenarios import advance
            lid, s = advance(lanes, ego.lane.id, ego.s, rng.uniform(60, 160))
            if lanes[lid].signal is not None:
                raise ValueError("would stall inside an intersection")
            veh = add_vehicle(w, lid, s, 0.0, "truck" if rng.random() < 0.7 else "car", scripted=True)
            veh.a_cmd = 0.0
            veh.v0 = 0.1
            veh.flags.add("stalled")
            veh.flags.add("chaos")
            made.append(veh)
        elif kind == "debris":
            dist = rng.uniform(40, 120)
            dx, dy, dh = (float(v) for v in path.at(min(dist, path.length - 2)))
            seg = Polyline(np.array([(dx, dy), (dx + 0.01 * math.cos(dh), dy + 0.01 * math.sin(dh))]))
            made.append(add_actor(w, "debris", seg, 0.0, 0.0, flags=("debris", "chaos")))
        elif kind in ("bike_swerve", "cutin_bike"):
            # a bike riding at the right edge of the ego lane ahead, swerving across it
            start = rng.uniform(20, 50)
            sub = chain_poly(lanes, ids, ego.s + start, length=120, offset=lw / 2 + 0.6)
            ac = add_actor(w, "bike" if kind == "bike_swerve" else "car", sub, 0.0,
                           rng.uniform(3, 6) if kind == "bike_swerve" else max(5.0, ego.v * rng.uniform(0.5, 0.9)),
                           flags=("swerve", "chaos"))
            ac.d_rate = -rng.uniform(0.6, 1.5)  # drifts left into the lane
            made.append(ac)
        self.active.extend(made)
        self.log.append({"t": round(w.t, 2), "kind": kind, "ids": [m.id for m in made]})
        w.event("warn", f"Chaos: {kind} {[m.id for m in made]}")

    def tick_actors(self, w):
        """Per-tick extra behaviour for injected actors (freeze mid-lane, stop drifting)."""
        for ac in self.active:
            if "freezes" in getattr(ac, "flags", ()) and getattr(ac, "s", 0) > 4.0:
                ac.a_cmd = -8.0
            if "swerve" in getattr(ac, "flags", ()) and getattr(ac, "d", 0) < -3.0:
                ac.d_rate = 0.0


# ------------------------------------------------------------------------------------------ jobs
def scenario_params(sid, seed):
    """Same draw as eval.scenario_trace, so its command reproduces our run exactly."""
    from sim.scenarios import sample_params
    return sample_params(sid, random.Random(seed * 7919 + sum(map(ord, sid))))


def build(job):
    from harness.session import Session
    register_levels()
    if job["kind"] == "scenario":
        s = Session(scenario=job["sid"], driver=job.get("driver", "planner"), seed=job["seed"],
                    params=scenario_params(job["sid"], job["seed"]), weather=job.get("weather", "clear"))
        return s, None
    s = Session(job["map"], job["stress"], job["seed"], weather=job.get("weather", "clear"))
    if job["map"] in ("metro",) or job["map"].startswith("osm:") or job.get("tour"):
        s.command({"cmd": "tour", "on": True})
    if job.get("merge"):  # begin on a real on-ramp, routed onto the interstate
        s.start_on_ramp(random.Random(job["seed"] * 13 + 5))
    chaos = None
    if job.get("chaos"):
        w = s.world
        chaos = Chaos(w, job["seed"], every=tuple(job["chaos_every"])) if job.get("chaos_every") else Chaos(w, job["seed"])
        w.scenario_hook = chaos  # an object (not a closure) so copy.deepcopy(session) copies it too
    return s, chaos


def job_duration(job):
    return 45.0 if job["kind"] == "scenario" else job["duration"]


def job_name(job):
    if job["kind"] == "scenario":
        wx = job.get("weather", "clear")
        return f"scenario:{job['sid']}{':' + wx if wx != 'clear' else ''}:{job['seed']}"
    wx = job.get("weather", "clear")
    return (f"{job['kind']}:{job['map']}:{job['stress']}{':chaos' if job.get('chaos') else ''}"
            f"{':' + wx if wx != 'clear' else ''}:{job['seed']}")


def repro_cmd(job, t):
    j = json.dumps(job, separators=(",", ":"))
    cmd = f"uv run python -m eval.torture --repro '{j}' --at {t:.2f}"
    if job["kind"] == "scenario":
        cmd += f"   # or: uv run python -m eval.scenario_trace {job['sid']} {job['seed']} {job.get('driver', 'planner')} 1"
    return cmd


def run_episode(job):
    """Run one job with the auditor. Returns a JSON-able result."""
    from eval.audit import Auditor
    t0 = time.time()
    out = {"job": job, "name": job_name(job)}
    try:
        s, chaos = build(job)
    except Exception as e:  # noqa: BLE001
        out.update(error=f"build: {type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:], incidents=[
            {"kind": "exception", "t": 0.0, "where": "build", "error": f"{type(e).__name__}: {e}"}])
        return out
    try:  # the 2nd brain watches too: concept outcomes + beliefs learned from traffic (no per-thought notes)
        from brain2.journal import Journal
        s.journal = Journal(job_name(job), thoughts=False)
    except Exception:  # noqa: BLE001
        s.journal = None
    aud = Auditor(s, npc=True, export_every=40, label=job_name(job))
    dur = job_duration(job)
    w = s.world
    end_after = None
    try:
        while w.t < dur:
            aud.step()
            if s.scenario is not None and s.scenario.status != "running":
                end_after = w.t + 2.0 if end_after is None else end_after
                if w.t >= end_after:
                    break
    except Exception:  # noqa: BLE001 - recorded by the auditor
        pass
    if s.journal is not None:
        s.journal.close()
    for inc in aud.incidents:
        inc["repro"] = repro_cmd(job, inc["t"])
        if inc["kind"] not in CRASH_KINDS:
            inc.pop("ring", None)
    out.update(
        summary=aud.summary(), incidents=aud.incidents, sim_s=round(w.t, 2), wall_s=round(time.time() - t0, 1),
        distance_m=round(s.distance_m, 1), sim_collisions=w.ego_collisions, npc_collisions=w.npc_collisions,
        violations=len(s.laws.violations), chaos=chaos.log if chaos else None,
        scenario=s.scenario.summary() if s.scenario is not None else None)
    try:  # what the car's own tyres measured this drive → folded into learned grip beliefs by the parent
        out["slip_log"] = {k: [round(float(v), 3) for v in vs] for k, vs in s.planner.cond.slip_log.items()}
        out["cond"] = s.planner.cond.summary()
        out["cond"] = {k: (float(v) if not isinstance(v, str) else v) for k, v in out["cond"].items()}
    except Exception:  # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------------------------------------ triage
def _cf_branch(s, mode, other_id, t_end):
    """Continue a session (positioned at the intervention time) with an intervention."""
    from eval.audit import Auditor
    w = s.world
    ego = w.ego
    lanes = w.map.lanes
    orig = w.step
    st = {"lc": False}

    def step(dt=None, _o=orig):
        if mode.startswith("brake"):
            ego.a_cmd = -8.0
        if not st["lc"] and mode.endswith(("left", "right")):
            st["lc"] = True
            d = "left" if mode.endswith("left") else "right"
            if not ego.start_lane_change(d, lanes, 1.2):
                st["no_lane"] = True
        return _o() if dt is None else _o(dt)
    w.step = step
    aud = Auditor(s)
    hit = False
    try:
        while w.t < t_end:
            aud.step()
            if any(i["kind"] in CRASH_KINDS and i.get("other_id") == other_id for i in aud.incidents):
                hit = True
                break
    except Exception:  # noqa: BLE001
        pass
    others = [i for i in aud.incidents if i["kind"] in CRASH_KINDS and i.get("other_id") != other_id]
    return {"hit": hit, "other_crash": [(i["other_kind"], i["other_id"]) for i in others][:3],
            "no_lane": st.get("no_lane", False)}


def triage_crash(args):
    """Replay the job to just before contact, then branch counterfactuals."""
    job, inc = args
    t_c, oid = inc["t"], inc["other_id"]
    res = {"name": job_name(job), "t": t_c, "other_id": oid}
    try:
        s, _ = build(job)
        w = s.world
        snaps = {}
        want = sorted({round(t_c - L, 2) for L in LEADS})
        # scenario hooks are closures over the original actors: copy.deepcopy would share them, so
        # scenario branches are rebuilt by deterministic replay instead of copied
        replay = job["kind"] == "scenario"
        from eval.audit import Auditor
        aud = Auditor(s)
        while w.t < t_c + 0.3:
            for tw in want:
                if tw not in snaps and w.t >= tw - 1e-6:
                    snaps[tw] = "replay" if replay else copy.deepcopy(s)
            aud.step()
        rep = [i for i in aud.incidents if i["kind"] in CRASH_KINDS and i.get("other_id") == oid]
        res["reproduced"] = bool(rep) and abs(rep[0]["t"] - t_c) < 0.11
        if not res["reproduced"]:
            res["note"] = "replay did not reproduce the contact (non-deterministic run?)"
            return res
        cf = {}
        for L in LEADS:
            snap = snaps.get(round(t_c - L, 2))
            if snap is None:
                continue
            for mode in CF_MODES:
                if snap == "replay":
                    b, _ = build(job)
                    while b.world.t < t_c - L - 1e-6:
                        b.step()
                else:
                    b = copy.deepcopy(snap)
                cf[f"{mode}@{L}"] = _cf_branch(b, mode, oid, t_c + 3.0)
        res["cf"] = cf
        avoid = {L: [m for m in CF_MODES if f"{m}@{L}" in cf and not cf[f"{m}@{L}"]["hit"]
                     and not cf[f"{m}@{L}"]["no_lane"]] for L in LEADS}
        res["avoid_by_lead"] = avoid
        res["min_lead_avoid"] = min((L for L in LEADS if avoid.get(L)), default=None)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["tb"] = traceback.format_exc()[-1500:]
    return res


def classify(inc, tri):
    """(a) sim/auditor bug, (b) planner at fault, (c) unavoidable, (d) other, plus near_miss."""
    k = inc["kind"]
    if k in SIM_BUG_KINDS:
        return "a"
    if k == "exception":
        return "a" if "sim/" in inc.get("tb", "") or "sim." in inc.get("tb", "") else "d"
    if k in ("near_miss",):
        return "near_miss"
    if k == "freeze":
        return "f"  # stopped in a live lane for no legitimate reason (brain indecision)
    if k in ("off_road", "wrong_way"):
        return "b"
    if k != "crash":
        return "d"
    sim = inc.get("sim") or {}
    cat = sim.get("category", "")
    ego = inc["ego"]
    if cat == "rear_ended" and ego["a"] > -4.0:
        return "c"
    if tri is None or tri.get("error") or not tri.get("reproduced", True):
        return "d"
    # an avoiding manoeuvre only counts if the cameras were already tracking the other body when it started
    seen = inc.get("tracked_by_cameras")
    avoid = tri.get("avoid_by_lead") or {}
    leads = [float(L) for L, m in avoid.items() if m and (seen is None or float(L) <= seen + 0.1)]
    L = min(leads, default=None)
    inc["perception_limited"] = L is None and tri.get("min_lead_avoid") is not None
    if L is None:
        return "c"  # nothing (full brake / swerve up to 2.5 s early, once tracked) avoids it
    if L <= 1.0:
        return "b"
    # avoidable only with >= 1.5 s anticipation: planner at fault if the sim also calls it at_fault
    return "b" if cat == "at_fault" else "c"


# ------------------------------------------------------------------------------------------ main
def make_jobs(a):
    from sim.scenarios import REGISTRY
    try:
        from sim.maps.osm import available
        osm = [f"osm:{k}" for k in available()]
    except Exception:  # noqa: BLE001
        osm = []
    jobs = []
    seed = a.seed0
    budget = a.hours * 3600.0
    dur = a.duration
    fams = []
    for m in ("city", "highway", "metro"):
        fams.append(dict(kind="stress", map=m, stress="extreme"))
        fams.append(dict(kind="mayhem", map=m, stress="mayhem"))
        fams.append(dict(kind="chaos", map=m, stress="extreme", chaos=True))
    for m in ("city", "metro"):
        fams.append(dict(kind="crowd", map=m, stress="crowd"))
    for m in ("highway", "city", "metro"):
        fams.append(dict(kind="rush", map=m, stress="rush"))
        fams.append(dict(kind="rush_chaos", map=m, stress="rush", chaos=True))
    for m in osm:
        fams.append(dict(kind="osm", map=m, stress="extreme"))
        fams.append(dict(kind="osm_chaos", map=m, stress="extreme", chaos=True))
    if getattr(a, "charlotte_hard", False):
        # heavy traffic, crash scenarios, bad drivers, bad weather, merging onto the highway
        fams = [dict(kind="clt_merge", map="osm:charlotte_uptown", stress="rush_hour_hard", merge=True),
                dict(kind="clt_hard", map="osm:charlotte_uptown", stress="rush_hour_hard"),
                dict(kind="clt_merge_chaos", map="osm:charlotte_uptown", stress="rush_hour_hard", merge=True,
                     chaos=True),
                dict(kind="clt_hard_chaos", map="osm:charlotte_uptown", stress="rush_hour_hard", chaos=True)]
    elif getattr(a, "realworld", False):
        # real roads: Charlotte (whole Uptown + I-277 / I-77 / US-74, rush hour) and real recorded
        # freeway traffic (NGSIM US-101 / I-80)
        fams = [dict(kind="realcity", map="osm:charlotte_uptown", stress="rush_hour"),
                dict(kind="realtraffic", map="real:us101", stress="normal"),
                dict(kind="realcity_chaos", map="osm:charlotte_uptown", stress="rush_hour", chaos=True),
                dict(kind="realtraffic", map="real:i80", stress="normal")]
    wxs = [w for w in getattr(a, "weather", "").split(",") if w]
    rand_wx = wxs == ["random"]
    if getattr(a, "bad_weather", False):
        rand_wx = True
    if rand_wx and (getattr(a, "realworld", False) or getattr(a, "charlotte_hard", False)):
        wxs = []  # each job draws its weather below; no synthetic families mixed in
    elif rand_wx:  # every episode draws its own weather (seeded) — the brain never knows which
        wxs = []
        tb = []
        for m in ("highway", "city", "metro"):
            tb.append(dict(kind="tbone", map=m, stress="tbone"))
            tb.append(dict(kind="tbone_chaos", map=m, stress="tbone", chaos=True))
        # busy, react-all-the-time traffic first (and interleaved), then everything else
        rest = fams
        fams = []
        for i in range(max(len(rest), 1)):
            fams.append(tb[i % len(tb)])
            if i < len(rest):
                fams.append(rest[i])
    if wxs:
        # every family again under every weather; plus dense high-threat traffic in the bad stuff
        base = fams
        fams = []
        for wx in wxs:
            for f in base:
                fams.append({**f, "weather": wx})
            for m in ("highway", "city", "metro"):
                fams.append(dict(kind="tbone", map=m, stress="tbone", weather=wx))
                fams.append(dict(kind="tbone_chaos", map=m, stress="tbone", chaos=True, weather=wx))
    if getattr(a, "ladder", ""):
        fams = []
        maps = a.ladder_maps.split(",")
        for lv in a.ladder.split(","):
            n = int(lv.lstrip("L"))
            ce = ladder_chaos_every(n)
            for m in maps:
                f = dict(kind="ladder", map=m, stress=f"L{n}")
                if ce:
                    f.update(chaos=True, chaos_every=list(ce))
                for wx in (wxs or ["clear"]):
                    fams.append({**f, "weather": wx} if wx != "clear" else dict(f))
    if a.only:
        fams = [f for f in fams if any(o in json.dumps(f) for o in a.only.split(","))]
    # round-robin families until the sim-time budget is used
    used = 0.0
    i = 0
    while used < budget and fams:
        f = fams[i % len(fams)]
        j = {**f, "seed": seed, "duration": dur}
        if rand_wx:
            from sim.weather import KINDS
            wr = random.Random(seed * 31 + 7)
            bad = [k for k in KINDS if k != "clear"]
            j["weather"] = wr.choice(bad if getattr(a, "bad_weather", False) else bad + ["clear"] * 2)
        jobs.append(j)
        seed += 1
        used += dur
        i += 1
    if a.scn_seeds > 0:
        sids = list(REGISTRY) if a.scenarios == "all" else a.scenarios.split(",")
        for sid in sids:
            for k in range(a.scn_seeds):
                jobs.append({"kind": "scenario", "sid": sid, "seed": a.seed0 + k, "driver": "planner"})
    return jobs


def write_report(out, eps, tri_map, args, wall):
    incs = []
    for e in eps:
        for inc in e.get("incidents", []):
            inc = dict(inc)
            inc["episode"] = e["name"]
            inc["job"] = e["job"]
            tri = tri_map.get((e["name"], inc["t"], inc.get("other_id")))
            if tri is not None:
                inc["triage"] = tri
            inc["category"] = classify(inc, tri)
            incs.append(inc)
    (out / "incidents.json").write_text(json.dumps(incs, indent=1, default=str))
    slim = [{k: v for k, v in e.items() if k != "incidents"} for e in eps]
    (out / "episodes.json").write_text(json.dumps(slim, indent=1, default=str))
    sim_s = sum(e.get("sim_s", 0) for e in eps)
    km = sum(e.get("distance_m", 0) for e in eps) / 1000
    cats = Counter(i["category"] for i in incs)
    kinds = Counter(i["kind"] for i in incs)
    fam = Counter()
    fam_s = Counter()
    for e in eps:
        fk = e["job"]["kind"]
        fam_s[fk] += e.get("sim_s", 0)
        fam[fk] += 1
    L = [f"# Torture report — {time.strftime('%Y-%m-%d %H:%M')}", "",
         f"- episodes: {len(eps)}, sim time: {sim_s / 3600:.2f} h, distance: {km:.1f} km, wall: {wall / 60:.1f} min",
         f"- args: `{json.dumps(vars(args))}`", "",
         "## Incidents by triage category", "",
         "| category | count |", "|---|---|"]
    names = {"a": "(a) sim / auditor bug", "b": "(b) planner at fault", "c": "(c) unavoidable", "f": "(f) froze in the road (indecision)",
             "d": "(d) other", "near_miss": "near-miss (gap < 0.3 m, no contact)"}
    for c in ("a", "b", "f", "c", "d", "near_miss"):
        L.append(f"| {names[c]} | {cats.get(c, 0)} |")
    L += ["", "## Incidents by kind", "", "| kind | count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in kinds.most_common()]
    L += ["", "## Families", "", "| family | episodes | sim h |", "|---|---|---|"]
    L += [f"| {k} | {fam[k]} | {fam_s[k] / 3600:.2f} |" for k in fam]
    L += ["", "Triage rule: crashes are replayed and branched with a -8 m/s² brake and 1.2 s swerves (left/right, "
          "with or without braking) started 0.5/1.0/1.5/2.5 s before contact. Avoidable at <=1.0 s lead → (b). "
          "Not avoidable at any lead, or rear-ended while not braking hard → (c). Avoidable only with >=1.5 s "
          "lead → (b) if the sim says at_fault and the cameras had tracked the other body that long, else (c). "
          "Overlaps the sim did not record, tunnelling, NaN, teleports, export mismatches → (a).", ""]
    order = {"a": 0, "b": 1, "f": 2, "d": 3, "c": 4, "near_miss": 5}
    show = sorted([i for i in incs if i["category"] != "near_miss"], key=lambda i: (order[i["category"]], i["t"]))
    L += ["## Incidents (all except near-misses)", ""]
    for i in show[:300]:
        tri = i.get("triage") or {}
        L.append(f"### [{i['category']}] {i['kind']} — {i['episode']} t={i['t']}")
        bits = []
        if "other_kind" in i:
            bits.append(f"other: {i['other_kind']} #{i['other_id']} ({i.get('other_cls')}) "
                        f"flags={(i.get('other') or {}).get('flags', i.get('other_flags'))}")
        e = i["ego"]
        ring_a = [fr["ego"][4] for fr in (i.get("ring") or [])]
        bits.append(f"ego: v={e['v']} a={e['a']} cmd={e['a_cmd']} lane={e['lane']} lc={e['lc']}"
                    + (f", min a over prior 3 s={min(ring_a)}" if ring_a else ""))
        if i.get("sim"):
            bits.append(f"sim record: {i['sim'].get('category')}")
        if "pen_m" in i:
            bits.append(f"penetration {i['pen_m']} m, contact {i.get('contact_s')} s, max pen {i.get('max_pen_m')} m")
        if "tracked_by_cameras" in i:
            bits.append(f"tracked by cameras for {i['tracked_by_cameras']} s before contact")
        if tri:
            if tri.get("reproduced") is False:
                bits.append("triage: NOT reproduced on replay")
            elif "avoid_by_lead" in tri:
                bits.append("counterfactual avoids: " + "; ".join(f"{L}s→{','.join(m) or '-'}"
                                                                  for L, m in tri["avoid_by_lead"].items()))
        for k in ("jump_m", "what", "error", "lanes", "duration_s", "ids", "note"):
            if k in i:
                bits.append(f"{k}: {i[k]}")
        bits.append(f"planner: {i.get('reason', '')[:160]}")
        L += [f"- {b}" for b in bits]
        L.append(f"- repro: `{i['repro']}`" if "repro" in i else "")
        ring = i.get("ring") or []
        if ring:
            L.append("- trace (last 1.5 s, every 5 ticks):")
            L.append("```")
            for fr in ring[-30::5]:
                near = " ".join(f"{n[1]}#{n[0]}({n[2]:+.1f},{n[3]:+.1f} v{n[5]} gap{n[6]})" for n in fr["near"][:3])
                L.append(f"t={fr['t']:.2f} v={fr['ego'][3]} a={fr['ego'][4]} {fr['ego'][5]} | {near} | {fr['reason'][:90]}")
            L.append("```")
        L.append("")
    nm = [i for i in incs if i["category"] == "near_miss"]
    if nm:
        L += ["## Near-miss summary", "",
              f"{len(nm)} near-misses; by other kind: {dict(Counter(i['other_kind'] for i in nm))}", "",
              "Closest 15:", ""]
        for i in sorted(nm, key=lambda i: i["gap_m"])[:15]:
            L.append(f"- {i['episode']} t={i['t']} gap={i['gap_m']} m {i['other_kind']}#{i['other_id']} "
                     f"flags={i.get('other_flags')} ego v={i['ego']['v']} — `{i['repro']}`")
    errs = [e for e in eps if e.get("error")]
    if errs:
        L += ["", "## Episodes that failed to build", ""] + [f"- {e['name']}: {e['error']}" for e in errs]
    (out / "report.md").write_text("\n".join(L) + "\n")
    return cats, kinds, sim_s


def triage_all(eps, workers):
    todo = []
    for e in eps:
        for inc in e.get("incidents", []):
            if inc["kind"] == "crash" and not inc.get("continuation_of_prior"):
                todo.append((e["job"], {"t": inc["t"], "other_id": inc["other_id"]}))
    tri_map = {}
    if not todo:
        return tri_map
    print(f"triage: {len(todo)} crashes × {len(LEADS) * len(CF_MODES)} counterfactuals", flush=True)
    with mp.Pool(min(workers, len(todo))) as pool:
        for r in pool.imap_unordered(triage_crash, todo):
            tri_map[(r["name"], r["t"], r["other_id"])] = r
    return tri_map


def repro(job, at, window=4.0):
    """Replay a job and print a dense trace around t=at."""
    from eval.audit import Auditor
    s, chaos = build(job)
    w = s.world
    aud = Auditor(s, npc=True)
    n0 = 0
    while w.t < at + 1.0:
        aud.step()
        if w.t >= at - window:
            e = w.ego
            near = sorted(((o.x - e.x) ** 2 + (o.y - e.y) ** 2, o.id, o) for o in w.objs if o is not e)[:4]
            from eval.geom2d import gap_many
            nb = " ".join(
                f"{getattr(o, 'kind', 'ped')}#{o.id}({o.x - e.x:+.1f},{o.y - e.y:+.1f} v{o.v:.1f} "
                f"gap{gap_many((e.x, e.y, e.h, e.length, e.width), [[o.x, o.y, o.h, o.length, o.width]])[0]:.2f})"
                for _, _i, o in near)
            print(f"t={w.t:6.2f} v={e.v:5.2f} a={e.a:+.2f}/{e.a_cmd:+.2f} {e.lane.id} s={e.s:.1f} d={e.d:+.2f} | "
                  f"{(s.plan or {}).get('reason', '')[:80]} | {nb}")
            for ev in w.events[n0:]:
                print("    EVENT", ev)
        n0 = len(w.events)
        for inc in aud.incidents[getattr(repro, "_k", 0):]:
            if inc["kind"] != "near_miss" or w.t >= at - window:
                inc.pop("ring", None)
                print("    AUDIT", json.dumps(inc, default=str)[:400])
        repro._k = len(aud.incidents)
    print(json.dumps(aud.summary()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6.0, help="sim-hours of stress/mayhem/chaos episodes")
    ap.add_argument("--duration", type=float, default=300.0, help="seconds per stress episode")
    ap.add_argument("--scn-seeds", type=int, default=10)
    ap.add_argument("--scenarios", default="all")
    ap.add_argument("--only", default="", help="comma list: keep only families whose job json contains one")
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 3))
    ap.add_argument("--no-triage", action="store_true")
    ap.add_argument("--ladder", default="", help="comma list of ladder levels (L1..L10) to run instead of families")
    ap.add_argument("--ladder-maps", default="city,highway,metro")
    ap.add_argument("--weather", default="", help="comma list of weather presets: run every family in each")
    ap.add_argument("--charlotte-hard", action="store_true", help="Charlotte at its worst: heavy rush hour, bad drivers, chaos, merges")
    ap.add_argument("--bad-weather", action="store_true", help="every episode draws a random non-clear weather")
    ap.add_argument("--realworld", action="store_true", help="real-world families only (Charlotte rush hour + NGSIM)")
    ap.add_argument("--learn", action="store_true", help="fold measured grip into the learned beliefs after the run")
    ap.add_argument("--out", default=None, help="run directory (default runs/torture_<time>)")
    ap.add_argument("--repro", default=None)
    ap.add_argument("--at", type=float, default=None)
    ap.add_argument("--snapshot", default=None, help="brain2_snapshot.json of the run being replayed")
    ap.add_argument("--triage", default=None, help="re-triage an existing run dir")
    ap.add_argument("--rereport", default=None, help="re-classify + rewrite report.md of a run dir (no sims)")
    a = ap.parse_args(argv)
    if a.repro:
        if a.snapshot:
            os.environ["FSD_BRAIN2_SNAPSHOT"] = Path(a.snapshot).read_text()
        repro(json.loads(a.repro), a.at if a.at is not None else 30.0)
        return 0
    if a.rereport:
        out = Path(a.rereport)
        eps = json.loads((out / "episodes_full.json").read_text())
        tri = {}
        for i in json.loads((out / "incidents.json").read_text()):
            if i.get("triage"):
                tri[(i["episode"], i["t"], i.get("other_id"))] = i["triage"]
        cats, kinds, sim_s = write_report(out, eps, tri, a, 0.0)
        print(json.dumps({"sim_hours": round(sim_s / 3600, 2), "categories": dict(cats), "kinds": dict(kinds)}))
        return 0
    t0 = time.time()
    code_hash_start = code_hash()
    try:  # every worker drives with the same snapshot of the 2nd brain's beliefs (reproducible triage)
        from brain2.beliefs import current_values
        os.environ.setdefault("FSD_BRAIN2_SNAPSHOT", json.dumps(current_values()))
    except Exception:  # noqa: BLE001
        pass
    if a.triage:
        out = Path(a.triage)
        eps = json.loads((out / "episodes_full.json").read_text())
    else:
        jobs = make_jobs(a)
        # longest first for better packing
        jobs.sort(key=lambda j: -job_duration(j))
        print(f"{len(jobs)} jobs, {sum(job_duration(j) for j in jobs) / 3600:.1f} sim-h max, {a.workers} workers",
              flush=True)
        out = Path(a.out) if a.out else ROOT / "runs" / f"torture_{time.strftime('%Y%m%d_%H%M%S')}"
        out.mkdir(parents=True, exist_ok=True)
        # the exact knowledge every worker drove with — replays need it (the vault keeps learning)
        (out / "brain2_snapshot.json").write_text(os.environ.get("FSD_BRAIN2_SNAPSHOT", "{}"))
        eps = []
        with mp.Pool(min(a.workers, len(jobs))) as pool:
            for k, r in enumerate(pool.imap_unordered(run_episode, jobs), 1):
                eps.append(r)
                bad = [i for i in r.get("incidents", []) if i["kind"] != "near_miss"]
                if bad or r.get("error") or k % 25 == 0:
                    print(f"[{k}/{len(jobs)} {time.time() - t0:6.0f}s] {r['name']}: "
                          f"{dict(Counter(i['kind'] for i in r.get('incidents', [])))} {r.get('error', '')}",
                          flush=True)
        (out / "episodes_full.json").write_text(json.dumps(eps, default=str))
        (out / "code_hash.txt").write_text(code_hash_start)
    tri = {} if a.no_triage else triage_all(eps, a.workers)
    h_now = code_hash()
    h_ep = (out / "code_hash.txt").read_text() if (out / "code_hash.txt").exists() else "?"
    if h_now != h_ep:
        print(f"WARNING: source changed between episodes ({h_ep}) and triage ({h_now}); replays may not "
              "reproduce. Run from a frozen copy of the repo.", flush=True)
    a.code_hash = {"episodes": h_ep, "triage": h_now}
    cats, kinds, sim_s = write_report(out, eps, tri, a, time.time() - t0)
    print(json.dumps({"sim_hours": round(sim_s / 3600, 2), "categories": dict(cats), "kinds": dict(kinds)}))
    print(f"report: {out / 'report.md'}")
    if a.learn and not a.triage:
        try:  # experience → beliefs: what does a road that *looks* wet/snowy actually grip like?
            from planner.conditions import BELIEF_FILE, load_beliefs, save_beliefs
            before = load_beliefs()
            save_beliefs([r.get("slip_log") or {} for r in eps])
            after = load_beliefs()
            print("grip beliefs:", {k: f"{before.get(k, (0, 0, 0))[0]:.2f}->{v[0]:.2f}±{v[1]:.2f} n={v[2]}"
                                    for k, v in after.items()}, BELIEF_FILE, flush=True)
        except Exception as e:  # noqa: BLE001
            print("belief update failed:", e)
    try:  # remember it: every crash becomes a note in the 2nd brain
        from brain2.ingest import ingest_all
        ingest_all([str(out)])
    except Exception as e:  # noqa: BLE001
        print("2nd brain ingest failed:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
