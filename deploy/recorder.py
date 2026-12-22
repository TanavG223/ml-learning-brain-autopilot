"""Records everything the driving brain is given on a drive, and plays it back to the brain as its own process.

    python -m deploy.recorder record runs/rec/city --map city --seed 5 --seconds 20 [--pixels]
    python -m deploy.recorder replay runs/rec/city                   # python -m brain.service answers the same, bit for bit?

Any drive can be recorded by setting FSD_RECORD=<folder>. A recording holds the hello (map), what the brain had learned at the
time (beliefs, tuned numbers), every message and a fingerprint of every answer — and, with --pixels, the camera pictures. The
brain has no clock and no chance of its own, so the same messages must give the same answers: on another machine, after a
rebuild, or on the box in the car. The first tick that does not is reported.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("FSD_LEARNED_RISK", "FSD_LEARNED_PREDICTOR", "PYTHONHASHSEED")


def _plain(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not plain data: {type(o).__name__}")


def dumps(o) -> str:
    return json.dumps(o, default=_plain)


def fingerprint(out) -> str:
    """Of an answer, as it looks after crossing the wire."""
    return hashlib.sha1(json.dumps(json.loads(dumps(out)), sort_keys=True).encode()).hexdigest()[:20]


def _knowledge() -> dict:
    """What the brain has learned so far, as settings that give a new brain exactly this."""
    from brain2 import beliefs
    from planner import knobs
    return {"FSD_BRAIN2_SNAPSHOT": json.dumps(beliefs._load_snapshot()), "FSD_KNOBS": json.dumps(knobs.load())}


class Recorder:
    """Writes one recording. `tick(msg, out)` per planning tick; `picture(...)` before it when there are pictures."""

    def __init__(self, folder, hello):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "map.json").write_text(dumps(hello["map"]))
        meta = {"hello": {k: v for k, v in hello.items() if k != "map"}, "env": {**_knowledge(), **{
            k: os.environ[k] for k in SETTINGS if k in os.environ}}, "python": sys.version.split()[0], "numpy": np.__version__}
        (self.dir / "meta.json").write_text(dumps(meta))
        self.f = gzip.open(self.dir / "ticks.jsonl.gz", "wt", compresslevel=3)
        self.n = 0

    def tick(self, msg, out):
        self.f.write(dumps({"msg": msg, "out": fingerprint(out), "control": out["control"]}) + "\n")
        self.n += 1

    def picture(self, base, images, t_taken):
        d = self.dir / "pictures"
        d.mkdir(exist_ok=True)
        np.savez_compressed(d / f"{self.n:05d}.npz", base=np.array(dumps(base)), t_taken=np.array(-1.0 if t_taken is None else t_taken),
                            **(images or {}))

    def close(self):
        self.f.close()


class RecordedBrain:
    """A brain with a tape running (harness/link.py puts this round it when FSD_RECORD is set)."""

    def __init__(self, brain, hello, folder):
        self._brain, self.tape = brain, Recorder(folder, hello)

    def __getattr__(self, k):
        return getattr(self._brain, k)

    def tick(self, msg):
        sent = json.loads(dumps(msg))  # (as it was before the brain saw it)
        out = self._brain.tick(msg)
        self.tape.tick(sent, out)
        return out

    def close(self):
        self.tape.close()
        self._brain.close()


# ------------------------------------------------------------------------------------------------ reading one back
class Recording:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.hello = dict(self.meta["hello"], map=json.loads((self.dir / "map.json").read_text()))

    def ticks(self):
        with gzip.open(self.dir / "ticks.jsonl.gz", "rt") as f:
            for line in f:
                yield json.loads(line)

    def pictures(self):
        """(base frame, {view: picture} or None, when they were taken)"""
        for p in sorted((self.dir / "pictures").glob("*.npz")):
            with np.load(p, allow_pickle=False) as z:
                im = {k: z[k] for k in z.files if k not in ("base", "t_taken")}
                t = float(z["t_taken"])
                yield json.loads(str(z["base"])), im or None, None if t < 0 else t

    def environment(self):
        """What a brain needs to have in its environment to know what the recorded one knew."""
        return dict(self.meta["env"])


def replay(folder, mode="process", limit=None) -> dict:
    """Give a new brain the recorded messages. {"ticks", "same", "first_difference"}"""
    from harness.link import open_brain
    rec = Recording(folder)
    old = {k: os.environ.get(k) for k in rec.environment()}
    os.environ.update(rec.environment())
    os.environ.pop("FSD_RECORD", None)
    n = same = 0
    first = None
    try:
        if mode == "inproc":
            from brain2 import beliefs
            beliefs.reset_snapshot()
        brain = open_brain(rec.hello, mode)
        try:
            for r in rec.ticks():
                if limit is not None and n >= limit:
                    break
                out = brain.tick(r["msg"])
                ok = fingerprint(out) == r["out"]
                if not ok and first is None:
                    first = {"tick": n, "t": r["msg"]["frame"]["t"], "recorded": r["control"], "now": json.loads(dumps(out["control"]))}
                n, same = n + 1, same + ok
        finally:
            brain.close()
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return {"ticks": n, "same": same, "first_difference": first}


def record(folder, map_name="city", stress="normal", seed=5, seconds=20.0, pixels=False, weather="clear") -> Path:
    from harness.session import Session
    s = Session(map_name, stress, seed, weather=weather)
    if not isinstance(s.brain, RecordedBrain):
        s.brain = RecordedBrain(s.brain, _hello_of(s), folder)
    if pixels:
        s.perception = "pixels"
        step = s.eyes.frame

        def frame(mode):
            f = step(mode)
            s.brain.tape.picture(*s.eyes.fed)
            return f
        s.eyes.frame = frame
    try:
        while s.world.t < seconds:
            s.step()
    finally:
        s.brain.close()
    return Path(folder)


def _hello_of(s):
    from harness.eyes import _hello
    return _hello(s.world, heads=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("folder")
    r.add_argument("--map", default="city")
    r.add_argument("--stress", default="normal")
    r.add_argument("--weather", default="clear")
    r.add_argument("--seed", type=int, default=5)
    r.add_argument("--seconds", type=float, default=20.0)
    r.add_argument("--pixels", action="store_true")
    p = sub.add_parser("replay")
    p.add_argument("folder")
    p.add_argument("--mode", choices=("process", "inproc"), default="process")
    a = ap.parse_args()
    if a.cmd == "record":
        print(record(a.folder, a.map, a.stress, a.seed, a.seconds, a.pixels, a.weather))
        return
    res = replay(a.folder, a.mode)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["same"] == res["ticks"] else 1)


if __name__ == "__main__":
    main()
