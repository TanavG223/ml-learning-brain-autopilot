"""How the session reaches the brain: in this process (default) or as its own program over a pipe.
Either way only plain-data messages go across (brain/driver.py documents them)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class InprocBrain:
    def __init__(self, hello):
        from brain.driver import Brain
        self._b = Brain(hello)

    @property
    def planner(self):  # tests / offline tools only
        return self._b.planner

    def tick(self, msg):
        return self._b.tick(msg)

    def close(self):
        pass


def _plain(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not plain data: {type(o).__name__}")


class ProcessBrain:
    """The brain as a separate OS process (python -m brain.service): JSON lines over stdin / stdout."""

    def __init__(self, hello):
        data = hello["map"]
        blob = json.dumps(data, default=_plain)
        tag = hashlib.sha1(blob.encode()).hexdigest()[:16]
        cache = ROOT / "runs" / "mapcache"
        cache.mkdir(parents=True, exist_ok=True)
        f = cache / f"{tag}.json"
        if not f.exists():
            tmp = f.with_suffix(".tmp")
            tmp.write_text(blob)
            tmp.replace(f)
        env = dict(os.environ)
        self.p = subprocess.Popen([sys.executable, "-m", "brain.service"], cwd=str(ROOT), env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self._send({k: v for k, v in hello.items() if k != "map"} | {"map_file": str(f)})
        self._recv()

    planner = None

    def _send(self, msg):
        self.p.stdin.write(json.dumps(msg, default=_plain) + "\n")
        self.p.stdin.flush()

    def _recv(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("the brain process ended")
        return json.loads(line)

    def tick(self, msg):
        self._send(msg)
        return self._recv()

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.p.kill()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def open_brain(hello, mode="inproc"):
    b = ProcessBrain(hello) if mode == "process" else InprocBrain(hello)
    tape = os.environ.get("FSD_RECORD")
    if tape:
        from deploy.recorder import RecordedBrain
        b = RecordedBrain(b, hello, tape)
    return b
