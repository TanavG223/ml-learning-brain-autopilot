"""The unseen exam: procedurally generated hazards the brain was never tuned on.

The 98 named scenarios (sim/scenarios*.py) are a *training* set — every fix so far was made by looking
at them. A brain that only passes those may just have memorised them. The exam composes hazards at
random from independent parts, so nobody (the brain or the engineer) knows the case in advance:

    WHO     car · truck · motorbike · bike · adult · child · animal · debris
    WHERE   ahead same lane · ahead next lane · behind · beside · side street (crossing) · oncoming ·
            kerb / sidewalk
    WHAT    a random program of 1–3 moves at random times: cruise · brake (3–9 m/s²) · stop dead ·
            speed up · swerve into our lane · swerve away · drift and come back · freeze · dart ·
            hesitate (stop, then go)

Seeds are split: TRAIN seeds (< 500000) may be inspected and used to improve the brain; EXAM seeds
(>= 500000) are only ever reported in aggregate — never debug or tune on an individual exam case,
or the exam stops measuring adaptation.

    uv run python -m eval.exam                      # exam split, 48 episodes x 120 s, all cores
    uv run python -m eval.exam --split train -n 24  # train split (ok to inspect: --verbose)
"""
from __future__ import annotations

import argparse
import json
import os
import math
import multiprocessing as mp
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXAM_SEED0 = 500_000
MAPS = ["city", "highway", "metro", "osm:manhattan_lower_midtown", "osm:la_downtown", "osm:chicago_loop",
        "osm:ngsim_peachtree", "osm:seattle_capitol_hill", "osm:sf_downtown", "osm:miami_downtown",
        "osm:phoenix_downtown", "osm:dc_downtown"]

WHO = [("car", 0.30), ("truck", 0.10), ("moto", 0.08), ("bike", 0.14), ("ped", 0.15), ("child", 0.10),
       ("animal", 0.06), ("debris", 0.07)]
VEHICLE = {"car", "truck", "moto"}
MOVES = ["cruise", "brake", "stop", "speed_up", "swerve_in", "swerve_out", "drift_return", "freeze",
         "dart", "hesitate"]


def _pick(rng, table):
    r = rng.random() * sum(p for _, p in table)
    for k, p in table:
        r -= p
        if r <= 0:
            return k
    return table[-1][0]


class Wildcard:
    """Scenario hook: every few seconds compose and inject one random hazard near the ego."""

    def __init__(self, world, seed, every=(5.0, 11.0)):
        self.rng = random.Random(seed * 104729 + 3)
        # held-out hazard TYPES: only ever generated on exam seeds — never seen in training or while
        # debugging, so the exam also measures how the brain copes with a kind of event it has never met
        self.holdout = seed >= EXAM_SEED0
        self.every = every
        self.next_t = world.t + self.rng.uniform(3.0, 6.0)
        self.active: list = []  # (actor, program, t0, state)
        self.log: list = []

    # ---------------------------------------------------------------- geometry helpers
    def _ego_ids(self, w, length):
        from sim.scenarios import straight_succ
        lanes = w.map.lanes
        ego = w.ego
        ids = [ego.lane.id] + list(ego.route[:6])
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

    def _clear(self, w, x, y, r=6.0):
        for o in list(w.vehicles.values()) + list(w.actors.values()):
            if (o.x - x) ** 2 + (o.y - y) ** 2 < r * r:
                return False
        return True

    # ---------------------------------------------------------------- per tick
    def __call__(self, w):
        self._run_programs(w)
        ego = w.ego
        def relevant(a):
            ac = a[0]
            if ac.id not in w.actors or ac.dead:
                return False
            # done with it once it is far away or well behind us
            dx, dy = ac.x - ego.x, ac.y - ego.y
            lon = dx * math.cos(ego.h) + dy * math.sin(ego.h)
            return dx * dx + dy * dy < 45.0 ** 2 and lon > -10.0
        self.active = [a for a in self.active if relevant(a)]
        if w.t < self.next_t or ego.v < 1.0 or len(self.active) >= 3:
            return
        try:
            self._inject(w)
            self.next_t = w.t + self.rng.uniform(*self.every)
        except Exception as e:  # noqa: BLE001 — hazard does not fit this spot; try again shortly
            self.next_t = w.t + 0.5
            self.log.append({"t": round(w.t, 2), "skipped": f"{type(e).__name__}: {e}"})

    def _run_programs(self, w):
        for ac, prog, t0, st in self.active:
            if ac.crashed_at >= 0:
                continue
            tr = w.t - t0
            st["now"] = w.t
            while st["i"] < len(prog) and tr >= prog[st["i"]][0]:
                self._start_move(ac, prog[st["i"]][1], st)
                st["i"] += 1
            if st.get("d_lim") is not None and abs(ac.d - st["d_from"]) >= st["d_lim"]:
                ac.d_rate = 0.0
                st["d_lim"] = None
                if st.get("return"):
                    ac.d_rate = -st["return"]
                    st["d_from"], st["d_lim"], st["return"] = ac.d, abs(ac.d - st["d0"]), None
            if st.get("go_at") is not None and w.t >= st["go_at"]:
                ac.a_cmd = st["go_a"]
                st["go_at"] = None

    def _start_move(self, ac, mv, st):
        rng = self.rng
        name = mv["move"]
        side = st["toward_ego"]  # sign of d_rate that moves it towards the ego's lane centre
        if name == "cruise":
            ac.a_cmd = 0.0
        elif name == "brake":
            ac.a_cmd = -mv["a"]
        elif name == "stop":
            ac.a_cmd = -8.0
        elif name == "speed_up":
            ac.a_cmd = mv["a"]
        elif name in ("swerve_in", "swerve_out", "drift_return"):
            rate = mv["rate"] * (side if name != "swerve_out" else -side)
            ac.d_rate = rate
            st["d_from"], st["d0"], st["d_lim"] = ac.d, ac.d, mv["dist"]
            st["return"] = rate if name == "drift_return" else None
        elif name == "freeze":
            ac.a_cmd = -9.0
            ac.d_rate = 0.0
        elif name == "dart":
            ac.v = max(ac.v, mv["v"])
            ac.a_cmd = 0.0
        elif name == "hesitate":
            ac.a_cmd = -8.0
            st["go_at"], st["go_a"] = st.get("now", 0.0) + rng.uniform(0.5, 2.0), rng.uniform(1.5, 3.0)

    def _inject_holdout(self, w, ids, lw):
        """Exam-only events. 'spinout': a car on the other side of the road loses control and slides
        across into our side. 'pileup': a fresh multi-car wreck blocking lanes ahead."""
        from sim.geometry import Polyline
        from sim.scenarios import add_actor, chain_poly
        rng = self.rng
        lanes = w.map.lanes
        ego = w.ego
        if rng.random() < 0.5:
            dist = max(35.0, ego.v * rng.uniform(2.5, 5.0))
            fwd = chain_poly(lanes, ids, ego.s, length=dist + 60, offset=-lw * rng.choice((1.0, 2.0)))
            path = Polyline(fwd.pts[::-1])
            s0 = max(0.0, path.length - min(dist, fwd.length - 5))
            x, y, _ = (float(v) for v in path.at(s0))
            if not self._clear(w, x, y):
                raise ValueError("spot occupied")
            ac = add_actor(w, rng.choice(("car", "car", "truck")), path, s0, rng.uniform(8.0, 20.0))
            t_go = rng.uniform(0.3, 1.5)
            prog = [(t_go, {"move": "brake", "a": rng.uniform(4.0, 7.0)}),
                    (t_go + 0.05, {"move": "swerve_in", "rate": rng.uniform(2.5, 5.0),
                                   "dist": lw * rng.uniform(1.0, 2.2)})]
            ac.flags.add("wildcard")
            self.active.append((ac, prog, w.t, {"i": 0, "toward_ego": -1.0, "d_lim": None}))
            self.log.append({"t": round(w.t, 2), "who": "car", "where": "oncoming", "id": ac.id,
                             "moves": ["spinout"], "holdout": True})
            return
        ahead = max(45.0, ego.v * rng.uniform(3.0, 6.0))
        n = rng.choice((2, 3, 3, 4))
        placed = []
        for _ in range(n):
            off = rng.choice((-lw, 0.0, 0.0, lw)) + rng.uniform(-0.8, 0.8)
            path = chain_poly(lanes, ids, ego.s + ahead + rng.uniform(-6.0, 10.0), length=40, offset=off)
            x, y, _ = (float(v) for v in path.at(0.0))
            if not self._clear(w, x, y, 4.5) or any((x - px) ** 2 + (y - py) ** 2 < 4.5 ** 2 for px, py in placed):
                continue
            ac = add_actor(w, rng.choice(("car", "car", "truck")), path, 0.0, 0.0)
            ac.h += rng.uniform(-0.9, 0.9)  # wrecks sit at odd angles
            ac.crashed_at = w.t
            ac.flags.add("wildcard")
            placed.append((x, y))
            self.log.append({"t": round(w.t, 2), "who": "car", "where": "pileup", "id": ac.id,
                             "moves": ["wreck"], "holdout": True})
        if not placed:
            raise ValueError("no room for pileup")

    # ---------------------------------------------------------------- composition
    def _program(self, who, rel):
        rng = self.rng
        n = rng.choice((1, 1, 2, 2, 3))
        t = rng.uniform(0.3, 2.5)
        prog = []
        moves = MOVES if who in VEHICLE or who in ("bike",) else ["cruise", "stop", "freeze", "dart",
                                                                   "hesitate", "speed_up"]
        if who == "debris":
            return []
        for _ in range(n):
            m = rng.choice(moves)
            mv = {"move": m}
            if m == "brake":
                mv["a"] = rng.uniform(3.0, 9.0)
            elif m == "speed_up":
                mv["a"] = rng.uniform(1.0, 3.5)
            elif m in ("swerve_in", "swerve_out", "drift_return"):
                mv["rate"] = rng.uniform(0.4, 2.0)
                mv["dist"] = rng.uniform(0.8, 4.0)
            elif m == "dart":
                mv["v"] = rng.uniform(2.5, 5.0) if who in ("ped", "child", "animal") else rng.uniform(8, 20)
            prog.append((round(t, 2), mv))
            t += rng.uniform(0.5, 3.5)
        return prog

    def _inject(self, w):
        from sim.geometry import Polyline
        from sim.scenarios import add_actor, chain_poly
        lanes = w.map.lanes
        ego = w.ego
        rng = self.rng
        ids = self._ego_ids(w, 400)
        ln0 = lanes[ids[0]]
        lw = ln0.width
        if self.holdout and rng.random() < 0.15:
            return self._inject_holdout(w, ids, lw)
        who = _pick(rng, WHO)
        if who in VEHICLE:
            rel = rng.choice(["ahead_same", "ahead_adj", "behind_adj", "behind_same", "cross", "oncoming"])
        elif who == "bike":
            rel = rng.choice(["ahead_edge", "cross", "behind_edge"])
        elif who == "debris":
            rel = rng.choice(["ahead_same", "ahead_adj"])
        else:
            rel = rng.choice(["cross", "cross", "edge"])
        ttc = rng.uniform(1.0, 6.0)
        ahead = max(10.0, ego.v * ttc)
        spd = {"car": rng.uniform(0.6, 1.3) * max(ego.v, 6.0), "truck": rng.uniform(0.5, 1.1) * max(ego.v, 6.0),
               "moto": rng.uniform(0.8, 1.6) * max(ego.v, 6.0), "bike": rng.uniform(2.5, 8.0),
               "ped": rng.uniform(0.8, 2.5), "child": rng.uniform(1.0, 3.5), "animal": rng.uniform(1.5, 7.0),
               "debris": 0.0}[who]
        toward = 1.0
        if rel in ("ahead_same", "ahead_adj", "ahead_edge", "edge", "oncoming"):
            if rel == "ahead_adj":
                side = rng.choice((-1, 1))
                off = side * lw
                toward = -side
            elif rel in ("ahead_edge", "edge"):
                side = rng.choice((-1, 1)) if rel == "edge" else 1
                off = side * (lw / 2 + (0.6 if who == "bike" else rng.uniform(0.8, 2.0)))
                toward = -side
            elif rel == "oncoming":
                off = -lw  # next lane to our left, coming at us
                toward = 1.0
            else:
                off = 0.0
                toward = rng.choice((-1, 1))
            if rel == "oncoming":
                dist = max(40.0, ego.v * rng.uniform(3.0, 8.0))
                fwd = chain_poly(lanes, ids, ego.s, length=dist + 60, offset=off)
                path = Polyline(fwd.pts[::-1])
                s0 = max(0.0, path.length - min(dist, fwd.length - 5))
                toward = -1.0  # reversed path: our lane is to its left (negative d)
            else:
                path = chain_poly(lanes, ids, ego.s + ahead, length=300, offset=off)
                s0 = 0.0
            x, y, _ = (float(v) for v in path.at(s0))
            if not self._clear(w, x, y):
                raise ValueError("spot occupied")
            ac = add_actor(w, who, path, s0, spd)
        elif rel in ("behind_same", "behind_adj", "behind_edge"):
            from sim.scenarios import advance
            back = rng.uniform(15.0, 45.0)
            lid, sb = advance(lanes, ego.lane.id, ego.s, -back)
            side = rng.choice((-1, 1))
            off = 0.0 if rel == "behind_same" else (side * lw if rel == "behind_adj" else lw / 2 + 0.6)
            toward = 1.0 if rel == "behind_same" else -math.copysign(1.0, off)
            path = chain_poly(lanes, [lid] + ids[0 if lid != ids[0] else 1:], sb, length=back + 300, offset=off)
            x, y, _ = (float(v) for v in path.at(0.0))
            if not self._clear(w, x, y, 8.0):
                raise ValueError("spot occupied")
            # vehicles coming up from behind match/beat our speed; a bicycle can't do 30 m/s
            v0 = max(spd, ego.v * rng.uniform(1.0, 1.4))
            if who == "bike":
                v0 = min(v0, rng.uniform(6.0, 13.0))
            ac = add_actor(w, who, path, 0.0, v0)
        else:  # cross: perpendicular to our path, timed to arrive around when we do
            p_ego = chain_poly(lanes, ids, ego.s, length=ahead + 30)
            if p_ego.length < ahead + 5:
                raise ValueError("path too short")
            cx, cy, h = (float(v) for v in p_ego.at(ahead))
            nx, ny = math.sin(h), -math.cos(h)
            side = rng.choice((-1, 1))
            t_arr = ahead / max(ego.v, 1.0) + rng.uniform(-1.5, 1.0)
            L0 = max(3.0, spd * max(t_arr, 0.5))
            if who in ("ped", "child", "animal"):
                L0 = min(L0, lw * 1.5 + rng.uniform(1.0, 6.0))
            p0 = (cx + side * nx * L0, cy + side * ny * L0)
            p1 = (cx - side * nx * 25.0, cy - side * ny * 25.0)
            if not self._clear(w, *p0):
                raise ValueError("spot occupied")
            path = Polyline(np.array([p0, p1]))
            ac = add_actor(w, who, path, 0.0, spd)
            toward = 0.0
        ac.flags.add("wildcard")
        prog = self._program(who, rel)
        st = {"i": 0, "toward_ego": toward, "d_lim": None}
        self.active.append((ac, prog, w.t, st))
        self.log.append({"t": round(w.t, 2), "who": who, "where": rel, "id": ac.id,
                         "moves": [m["move"] for _, m in prog]})


# ------------------------------------------------------------------------------------------ runner
def run_episode(job):
    from harness.session import Session
    seed, mp_name, dur = job["seed"], job["map"], job["duration"]
    t0 = time.time()
    try:
        s = Session(mp_name, "normal", seed)
    except Exception as e:  # noqa: BLE001
        return {"job": job, "error": str(e)}
    if mp_name == "metro" or mp_name.startswith("osm:"):
        s.command({"cmd": "tour", "on": True})
    w = s.world
    wc = Wildcard(w, seed)
    w.scenario_hook = wc
    hazard_of = {}
    n_col = 0
    cols = []
    min_gap = math.inf
    while w.t < dur:
        s.step()
        for c in w.ego_collisions[n_col:]:
            src = next((e for e in reversed(wc.log) if e.get("id") == c["other_id"]), None)
            c = dict(c, hazard=src)
            cols.append(c)
        n_col = len(w.ego_collisions)
    injected = [e for e in wc.log if "who" in e]
    return {"job": job, "hazards": len(injected), "collisions": cols, "violations": [v.get("rule") for v in
            s.laws.violations], "log": injected, "km": round(s.distance_m / 1000, 2), "wall_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("exam", "train"), default="exam")
    ap.add_argument("-n", type=int, default=48)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--verbose", action="store_true", help="per-crash details (train split only)")
    a = ap.parse_args()
    seed0 = EXAM_SEED0 if a.split == "exam" else 1000
    # the exam is sat with what the 2nd brain knows *now* (frozen), and it does not learn from the exam
    try:
        from brain2.beliefs import current_values
        os.environ.setdefault("FSD_BRAIN2_SNAPSHOT", json.dumps(current_values()))
    except Exception:  # noqa: BLE001
        pass
    if a.split == "exam":
        os.environ["FSD_BRAIN2_WRITE"] = "0"
    jobs = [{"seed": seed0 + i, "map": MAPS[i % len(MAPS)], "duration": a.duration} for i in range(a.n)]
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        res = pool.map(run_episode, jobs, chunksize=1)
    hazards = sum(r.get("hazards", 0) for r in res)
    cols = [c for r in res for c in r.get("collisions", [])]
    cat = Counter(c["category"] for c in cols)
    at_fault = cat.get("at_fault", 0)
    by_who = Counter()
    seen_who = Counter()
    for r in res:
        for e in r.get("log", []):
            seen_who[e["who"]] += 1
    for c in cols:
        h = c.get("hazard")
        by_who[h["who"] if h else "traffic"] += 1
    summary = {"split": a.split, "episodes": len(res), "errors": sum(1 for r in res if r.get("error")),
               "sim_min": round(len(res) * a.duration / 60, 1), "hazards": hazards,
               "collisions": len(cols), "at_fault": at_fault, "categories": dict(cat),
               "crash_rate_per_100_hazards": round(100.0 * len(cols) / max(hazards, 1), 2),
               "at_fault_per_100_hazards": round(100.0 * at_fault / max(hazards, 1), 2),
               "violations": sum(len(r.get("violations", [])) for r in res),
               "crashes_by_who": dict(by_who), "hazards_by_who": dict(seen_who),
               "never_seen_hazards": sum(1 for r in res for e in r.get("log", []) if e.get("holdout")),
               "never_seen_crashes": sum(1 for c in cols if (c.get("hazard") or {}).get("holdout")),
               "never_seen_at_fault": sum(1 for c in cols if (c.get("hazard") or {}).get("holdout")
                                          and c["category"] == "at_fault"),
               "learned_model": os.environ.get("FSD_LEARNED_RISK", "1") != "0",
               "wall_s": round(time.time() - t0, 1)}
    out = ROOT / "runs" / f"exam_{a.split}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    keep = res if a.split == "train" else [{"job": r["job"], "hazards": r.get("hazards"),
                                            "n_collisions": len(r.get("collisions", []))} for r in res]
    out.write_text(json.dumps({"summary": summary, "episodes": keep}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    if a.verbose and a.split == "train":
        for r in res:
            for c in r.get("collisions", []):
                print(r["job"]["seed"], r["job"]["map"], c["category"], c["other_kind"], c.get("hazard"))
    print("written:", out)


if __name__ == "__main__":
    main()
