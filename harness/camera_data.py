"""Training pictures for the camera detector: drive the simulator, photograph it, write down what is there.

    uv run python -m harness.camera_data --sets 2400 --workers 4        # -> datasets/synth_cameras/*.npz

This sits in the plug because it is the one place allowed to hold both ends: the simulator's camera renderer and the
device's own calibration (which pixel looks where). Drives use their own seeds (scenario draws 20,000+, random worlds
200,000+): never the ones any test or exam uses.

Label row per thing in a picture: u, v (middle), class, distance, length, width, height, turn relative to the line of
sight, half width and half height in pixels, brake lamp, left indicator, right indicator, enough of it visible (1/0).
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets" / "synth_cameras"
CLASSES = ("vehicle", "person", "cyclist", "object", "sig_R", "sig_Y", "sig_G", "sig_FY")
KIND = {"car": 0, "truck": 0, "bus": 0, "ped": 1, "child": 1, "bike": 2, "moto": 2, "debris": 3, "animal": 3}
SIG = {"R": 4, "Y": 5, "G": 6, "FY": 7}
MIN_PX = 14


def specs(views):
    return [{"name": v.name, "rays": v.rays, "pos": v.cam.t} for v in views]


def _corners(x, y, z, l, w, H, h):
    c, s = math.cos(h), math.sin(h)
    P = np.array([(a * l / 2, b * w / 2, e * H / 2) for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)])
    return np.column_stack([x + P[:, 0] * c - P[:, 1] * s, y + P[:, 0] * s + P[:, 1] * c, z + P[:, 2]])


def labels(r, views):
    """{view: (n, 14) float32}"""
    out = {}
    for v in views:
        rows = []
        for i, (n, share) in r["seen"][v.name].items():
            o = r["objects"][i]
            P = np.array([o["x"], o["y"], o["z"]])
            u, vv, ok, dist = v.project(P)
            if not ok or dist < 0.8:
                continue
            cu, cv, cok, _ = v.project(_corners(*P, max(o["l"], 0.3), max(o["w"], 0.3), o["H"], o["h"]))
            if cok.sum() < 2:
                continue
            hw, hh = np.ptp(cu[cok]) / 2, np.ptp(cv[cok]) / 2
            ray = P - v.cam.t
            rel = o["h"] - math.atan2(ray[1], ray[0])
            rows.append((u, vv, KIND.get(o["kind"], 0), dist, o["l"], o["w"], o["H"],
                         (rel + math.pi) % (2 * math.pi) - math.pi, hw, hh, o["brake"], o["blink"] == "left",
                         o["blink"] == "right", n >= MIN_PX and share >= 0.25))
        for k, dx, dy, z, h, colour, arrow in r["signals"]:
            got = r["seen_sig"][v.name].get(k)
            if got is None:
                continue
            u, vv, ok, dist = v.project(np.array([dx, dy, z]))
            if not ok:
                continue
            n, lit = got
            f = v.fine[int(vv), int(u)]
            rows.append((u, vv, SIG.get(colour, 4), dist, 0.3, 0.7, 1.4, 0.0, 0.35 / dist / f, 0.75 / dist / f,
                         0, 0, 0, n >= 10 and lit))
        out[v.name] = np.array(rows, np.float32).reshape(-1, 14)
    return out


RARE = ("debris", "debris", "bike", "bike", "moto", "animal", "child")


def _strew(w, rng):
    """Put a few things a drive seldom shows on and beside the road ahead, for one picture. Returns what to clear away."""
    from sim.scenarios import add_actor
    from sim.geometry import Polyline
    xs, ys, hs, _ = w.path_ahead(w.ego, 75.0, step=2.0)
    ids = []
    for _ in range(rng.randint(2, 5)):
        i = min(int(rng.triangular(3, max(len(xs) - 1, 4), 6)), len(xs) - 1)
        h, side = float(hs[i]), rng.choice([rng.uniform(-1.5, 1.5), rng.uniform(-7.0, 7.0)])
        x, y = float(xs[i]) - side * math.sin(h), float(ys[i]) + side * math.cos(h)
        if math.hypot(x - w.ego.x, y - w.ego.y) < 5.0 or any(
                math.hypot(x - o.x, y - o.y) < 3.5 for o in [*w.vehicles.values(), *w.peds.values(), *w.actors.values()]):
            continue
        kind = rng.choice(RARE)
        g = h + (rng.choice([0.0, 0.0, math.pi, math.pi / 2, -math.pi / 2]) + rng.gauss(0, 0.25) if kind != "debris" else rng.uniform(-3, 3))
        ac = add_actor(w, kind, Polyline(np.array([[x, y], [x + 2 * math.cos(g), y + 2 * math.sin(g)]])), 0.0, 0.0,
                       flags=(kind,) if kind in ("debris", "animal") else ())
        if kind == "debris":
            ac.length, ac.width = rng.uniform(0.5, 2.4), rng.uniform(0.4, 1.6)
        ids.append(ac.id)
    w._rebuild_arrays()
    return ids


def _drive(job):
    """One drive's worth of pictures."""
    import os
    os.environ["FSD_BRAIN2_WRITE"] = "0"
    kind, name, seed, shots, path, *rare = job
    from harness.session import Session
    from perception.views import build
    from sim.camrender import CamRenderer
    rng = random.Random(seed)
    wx = rng.choice(["clear"] * 5 + ["rain", "heavy_rain", "fog", "snow", "storm"])
    views = build()
    cam = CamRenderer(specs(views), seed=seed)
    try:
        if kind == "scenario":
            s = Session(scenario=name, seed=seed, weather=wx, driver="naive")
        else:
            s = Session(name, rng.choice(["normal", "extreme", "rush_hour"]), seed, weather=wx, driver="naive")
    except Exception as e:
        return f"{name} {seed}: {e}"
    light = rng.choice(["day"] * 5 + ["dusk", "night", "night"])
    keep = {v.name: [] for v in views}
    labs = {v.name: [] for v in views}
    every = 12 if kind == "scenario" else 50
    k = 0
    while len(labs["front"]) < shots and k < 6000:
        try:
            s.step()
        except Exception:
            break
        k += 1
        if kind == "scenario" and s.scenario.status != "running":
            break
        if k % every or k < 40:
            continue
        extra = _strew(s.world, rng) if rare and kind == "drive" else []
        r = cam.render(s.world, light)
        lb = labels(r, views)
        for v in views:
            keep[v.name].append(r["images"][v.name])
            labs[v.name].append(lb[v.name])
        for q in extra:
            s.world.actors.pop(q, None)
        if extra:
            s.world._rebuild_arrays()
    if labs["front"]:
        d = {}
        for v in views:
            d[f"img_{v.name}"] = np.stack(keep[v.name])
            n = np.array([len(x) for x in labs[v.name]])
            d[f"n_{v.name}"] = n
            d[f"lab_{v.name}"] = np.concatenate(labs[v.name])
        np.savez(path, **d)
    return len(labs["front"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=int, default=2400, help="moments to photograph (5 pictures each)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--rare", action="store_true", help="debris, animals and two-wheelers: what ordinary drives seldom show")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    from sim.scenarios import REGISTRY
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed0)
    jobs, n, i = [], 0, a.seed0
    sids = [k for k in sorted(REGISTRY) if not a.rare or any(q in k for q in ("debris", "cycl", "moto", "deer", "animal", "scooter"))]
    while n < a.sets:
        i += 1
        if i % 5 < 3:
            job = ("scenario", sids[i % len(sids)] if i % 2 else rng.choice(sids), 20_000 + i, 8)
        else:
            job = ("drive", rng.choice(["city", "city", "highway", "metro", "osm:queen_city", f"osm:world_{200_000 + i}"]), 200_000 + i, 20)
        jobs.append((*job, str(out / f"{i:06d}.npz"), *(["rare"] if a.rare else [])))
        n += job[3] * (0.7 if job[0] == "scenario" else 1)
    t0, got = time.time(), 0
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=6) as pool:
        for k, r in enumerate(pool.imap_unordered(_drive, jobs)):
            if isinstance(r, str):
                print("skipped", r, flush=True)
            else:
                got += r
            if k % 25 == 0:
                print(f"{k}/{len(jobs)} drives, {got} moments, {time.time() - t0:.0f} s", flush=True)
    print(f"done: {got} moments in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
