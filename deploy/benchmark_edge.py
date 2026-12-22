"""How long each stage takes, from four pictures in memory to a command, on the computer this runs on.

    python -m deploy.benchmark_edge                                 # records a drive first if there is none
    python -m deploy.benchmark_edge --provider coreml --threads 4
    python -m deploy.benchmark_edge --provider tensorrt             # on the Jetson

The recording (deploy/recorder.py) is the same everywhere, so two computers can be compared. Stages:

    perception     five views of the four pictures -> detections (ONNX)
    tracking       detections -> tracks, lights, the message for the brain
    transport      that message and the answer as JSON over a pipe (brain/service.py), both ways
    brain/world    the brain's picture of the road, and each road user's history
    planner/ego    predictions, candidate paths, scoring, without the checks
    safety/checks  collision and gap checks of every candidate, and the check of the answer

Pictures come at 30 a second, so perception and tracking together must stay under 33.3 ms. Planning runs 10 times a second.
End to end must stay under 100 ms. The camera (exposure, transfer) and the car's own actuators are not in here: they add to it.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .recorder import Recording, dumps, record

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("perception", "tracking", "transport", "brain/world", "planner/ego", "safety/checks")
FRAME_MS, TOTAL_MS = 1000 / 30, 100.0
DRIVES = (("city", "extreme", 8, "clear"), ("highway", "extreme", 9, "clear"), ("osm:queen_city", "rush_hour", 10, "rain"))
WARM = 5  # ticks not counted at the start of each drive


class Clock:
    """Adds up the time spent inside wrapped functions (time in a wrapped function called by another counts once)."""

    def __init__(self):
        self.ms, self._in = {}, False

    def wrap(self, owner, name, stage):
        f = getattr(owner, name)

        def g(*a, **k):
            if self._in:
                return f(*a, **k)
            self._in = True
            t = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                self.ms[stage] = self.ms.get(stage, 0.0) + (time.perf_counter() - t) * 1000
                self._in = False
        setattr(owner, name, g)
        return lambda: setattr(owner, name, f)


def _instrument(brain, clock):
    import planner.around
    import planner.dodge
    import planner.ego
    import safety.checks as checks
    undo = []
    names = [n for n in dir(checks) if callable(getattr(checks, n)) and getattr(getattr(checks, n), "__module__", "") == "safety.checks"
             and not isinstance(getattr(checks, n), type)]
    mods = [m for k, m in list(sys.modules.items()) if k.split(".")[0] in ("planner", "brain") and m is not None]
    for m in mods:
        for n in names:
            if getattr(m, n, None) is getattr(checks, n):
                undo.append((m, n))
    undo = [clock.wrap(m, n, "safety/checks") for m, n in undo]
    undo.append(clock.wrap(checks, "plan_fault", "safety/checks"))
    undo.append(clock.wrap(brain.world, "update", "brain/world"))
    undo.append(clock.wrap(brain, "_push_history", "brain/world"))
    return undo


def agrees(a, b, tol=1e-3) -> bool:
    """The same message, numbers equal to within `tol` (metres, m/s, radians). Recordings are made with the
    detector on one thread; with more, the network sums in a different order and the last digits move
    (about 1e-6 m). Bit for bit therefore only holds with --threads 1; the brain's own replay
    (deploy/recorder.py replay) is exact."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(agrees(v, b[k], tol) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(agrees(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and (a != a and b != b or abs(a - b) <= tol)
    return a == b


def run(folder, provider="cpu", threads=1, repeats=1):
    """[{stage: ms}] per tick, and whether the messages came out as recorded."""
    from brain2 import beliefs
    from perception.detector import Detector
    from perception.pixels import PixelPerception
    rec = Recording(folder)
    os.environ.update(rec.environment())
    beliefs.reset_snapshot()
    from brain.driver import Brain
    rows, same, n = [], 0, 0
    for _ in range(repeats):
        pix = PixelPerception(rec.hello)
        pix.det = Detector(pix.views, provider=provider, threads=threads)
        brain, clock = Brain(rec.hello), Clock()
        undo = _instrument(brain, clock)
        try:
            for i, (r, (base, images, t_taken)) in enumerate(zip(rec.ticks(), rec.pictures())):
                clock.ms = {}
                t0 = time.perf_counter()
                frame = pix.step(base, images, t_taken)
                t1 = time.perf_counter()
                msg = dict(r["msg"], frame=frame)
                wire = json.loads(dumps(msg))
                t2 = time.perf_counter()
                out = brain.tick(wire)
                t3 = time.perf_counter()
                json.loads(dumps(out))
                t4 = time.perf_counter()
                n += 1
                same += agrees(json.loads(dumps(frame)), json.loads(dumps(r["msg"]["frame"])))
                if images is None or i < WARM:
                    continue
                det = pix.ms["detect"]
                row = {"perception": det, "tracking": (t1 - t0) * 1000 - det, "transport": (t2 - t1 + t4 - t3) * 1000,
                       "brain/world": clock.ms.get("brain/world", 0.0), "safety/checks": clock.ms.get("safety/checks", 0.0)}
                row["planner/ego"] = (t3 - t2) * 1000 - row["brain/world"] - row["safety/checks"]
                row["end to end"] = (t4 - t0) * 1000
                row["road users"] = len(frame["objects"]) - 1
                rows.append(row)
        finally:
            for u in undo:
                u()
    return rows, same / max(n, 1)


def networks(repeats=300):
    """The two small learned models on their own: as the brain runs them (numpy) and as ONNX."""
    import onnxruntime as ort

    from learn.predictor import LearnedPredictor
    from learn.surprise import FEATS, SurpriseModel

    from .export_onnx import CK, example_agents
    out = {}
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    x = example_agents(16, np.random.default_rng(0))
    X = np.random.default_rng(0).normal(0, 1, (16, len(FEATS))).astype(np.float32)
    lp, sm = LearnedPredictor.load(str(CK / "predictor.npz")), SurpriseModel(dict(np.load(CK / "surprise.npz")))
    jobs = {"predictor, numpy": lambda: lp.forward_agent_frame(*x), "surprise, numpy": lambda: sm.prob(X)}
    for name, feed in (("predictor", dict(zip(["hist", "valid", "type", "nb", "nb_valid", "nb_type"], x))), ("surprise", {"features": X})):
        if (CK / f"{name}.onnx").exists():
            s = ort.InferenceSession(str(CK / f"{name}.onnx"), o, providers=["CPUExecutionProvider"])
            jobs[f"{name}, ONNX"] = lambda s=s, feed=feed: s.run(None, feed)
    for name, f in jobs.items():
        ts = []
        for i in range(repeats + 10):
            t = time.perf_counter()
            f()
            if i >= 10:
                ts.append((time.perf_counter() - t) * 1000)
        out[name] = _pct(ts)
    return out


def _pct(a):
    a = np.asarray(a, float)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "worst": float(a.max())}


def machine() -> dict:
    name = platform.processor() or platform.machine()
    try:
        if sys.platform == "darwin":
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or name
        elif Path("/proc/device-tree/model").exists():
            name = Path("/proc/device-tree/model").read_text().strip("\0\n")
    except OSError:
        pass
    return {"computer": name, "cores": os.cpu_count(), "system": f"{platform.system()} {platform.machine()}", "load": round(os.getloadavg()[0], 1),
            "jetson": "jetson" in name.lower()}


def markdown(rows, info, nets) -> str:
    P = {k: _pct([r[k] for r in rows]) for k in (*STAGES, "end to end")}
    front = _pct([r["perception"] + r["tracking"] for r in rows])
    brain = _pct([r["end to end"] - r["perception"] - r["tracking"] for r in rows])
    ok = lambda v, lim: "yes" if v <= lim else "**no**"
    m = info["machine"]
    L = ["# Edge latency", "",
         f"Measured on **{m['computer']}** ({m['cores']} cores, {m['system']}), detector on `{info['provider']}` with {info['threads']} thread(s), "
         f"everything else on one core. {len(rows)} planning ticks from {info['drives']} recorded drives, "
         f"{np.mean([r['road users'] for r in rows]):.0f} road users tracked on average. System load was {m['load']} when it started.", ""]
    if not m["jetson"]:
        L += ["> This is **not** a Jetson. The target box is a Jetson AGX Orin with four cameras; nothing here has been measured on "
              "one. Run the same command there with `--provider tensorrt`.", ""]
    L += ["| Stage | p50 ms | p95 ms | p99 ms | worst ms |", "|---|---:|---:|---:|---:|"]
    L += [f"| {k} | {P[k]['p50']:.1f} | {P[k]['p95']:.1f} | {P[k]['p99']:.1f} | {P[k]['worst']:.1f} |" for k in STAGES]
    L += [f"| **end to end** | **{P['end to end']['p50']:.1f}** | **{P['end to end']['p95']:.1f}** | **{P['end to end']['p99']:.1f}** | {P['end to end']['worst']:.1f} |", "",
          "| Budget | Limit | p50 | p95 | p99 | Met at p99 |", "|---|---:|---:|---:|---:|---|",
          f"| Cameras at 30 fps: perception + tracking per picture | {FRAME_MS:.1f} ms | {front['p50']:.1f} | {front['p95']:.1f} | {front['p99']:.1f} | {ok(front['p99'], FRAME_MS)} |",
          f"| Planning at 10 Hz: transport + world + planner + checks | {TOTAL_MS:.0f} ms | {brain['p50']:.1f} | {brain['p95']:.1f} | {brain['p99']:.1f} | {ok(brain['p99'], TOTAL_MS)} |",
          f"| Pictures in memory to command | {TOTAL_MS:.0f} ms | {P['end to end']['p50']:.1f} | {P['end to end']['p95']:.1f} | {P['end to end']['p99']:.1f} | {ok(P['end to end']['p99'], TOTAL_MS)} |", "",
          "Not included: camera exposure and transfer, and the car's own steering and brake delay.", "",
          "Learned models on their own, 16 road users at once, one core:", "", "| Model | p50 ms | p95 ms | p99 ms |", "|---|---:|---:|---:|"]
    L += [f"| {k} | {v['p50']:.3f} | {v['p95']:.3f} | {v['p99']:.3f} |" for k, v in nets.items()]
    L += ["", f"The messages rebuilt from the recorded pictures agreed with the recorded ones to within 0.001 on {100 * info['same']:.0f}% of the ticks"
          + (" (the recording was made with the `cpu` provider; another one rounds differently)." if info["provider"] != "cpu" else "."
             ) + (" Recordings are made with the detector on one thread; with more, the network adds up in a different order and the last "
                  "digits move, so they agree but not bit for bit (with `--threads 1` they do)." if info["threads"] > 1 else ""), "",
          f"Made by `python -m deploy.benchmark_edge --provider {info['provider']} --threads {info['threads']}`.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--recordings", nargs="*", help="folders made by deploy.recorder with --pixels")
    ap.add_argument("--provider", default="cpu", choices=("cpu", "coreml", "cuda", "tensorrt"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=12.0, help="length of each drive when recording")
    ap.add_argument("--out", default=str(ROOT / "deploy" / "LATENCY.md"))
    a = ap.parse_args()
    folders = [Path(f) for f in a.recordings or ()]
    if not folders:
        for m, stress, seed, wx in DRIVES:
            f = ROOT / "runs" / "edge_recordings" / m.replace(":", "_")
            if not (f / "ticks.jsonl.gz").exists():
                print("recording", f, flush=True)
                record(f, m, stress, seed, a.seconds, pixels=True, weather=wx)
            folders.append(f)
    info = {"machine": machine(), "provider": a.provider, "threads": a.threads, "drives": len(folders)}
    rows, same = [], []
    for f in folders:
        r, s = run(f, a.provider, a.threads, a.repeats)
        rows += r
        same.append(s)
    info["same"] = float(np.mean(same))
    md = markdown(rows, info, networks())
    Path(a.out).write_text(md)
    Path(a.out).with_suffix(".json").write_text(json.dumps({"info": info, "stages": {
        k: _pct([r[k] for r in rows]) for k in (*STAGES, "end to end")}}, indent=1))
    print(md)


if __name__ == "__main__":
    main()
