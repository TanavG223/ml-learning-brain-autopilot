"""The session's sensing modes: what the driving brain's sensor messages are made from.

    truth      everything within range, exactly (for comparison only: no car has this)
    cameras    the geometric camera model (sim/sensors.py): four lenses, occlusion, range, weather; exact positions
    degraded   the same, then late, jittery, with misses and false alarms (perception/degrade.py)
    pixels     four rendered pictures -> ONNX detector -> tracker (perception/pixels.py). Nothing but the pictures
               says who is around or what the lights show

This is the plug: the only place that touches both the simulator's renderer and the device's perception code.
"""
from __future__ import annotations

import os
import random
from collections import deque

from sim import bus

MODES = ("truth", "cameras", "degraded", "pixels")


def _hello(world, heads=False):
    h = bus.hello(world)
    if heads:
        from sim.camrender import signal_heads
        h = dict(h, signal_heads=signal_heads(world.map))
    return h


class Eyes:
    def __init__(self, session, degrade=None, light=None):
        self.s = session
        self.cfg = degrade
        self.light = light or os.environ.get("FSD_LIGHT", "day")
        self._deg = self._pix = self._cam = None
        self.queue = deque()
        self.ms = {}
        self.images = self.fed = None

    # ------------------------------------------------------------------ one message
    def frame(self, mode):
        s, w = self.s, self.s.world
        if mode == "truth":
            w.cues = None
            with w.perceived_view(None):
                return bus.sense(w, None)
        ids = s.rig.update(w)
        w.cues = s.rig.cues
        if mode == "pixels":
            return self._pixels(w)
        with w.perceived_view(ids):
            f = bus.sense(w, ids)
        if mode == "degraded":
            f = self._degrader()(f)
        return f

    def _config(self):
        from perception.degrade import Degrade
        if self.cfg is None:
            self.cfg = Degrade.preset(os.environ.get("FSD_DEGRADE", "typical"))
        if self.light == "night" and not self.cfg.night:
            self.cfg.night = 1.0
        return self.cfg

    def _degrader(self):
        if self._deg is None:
            from brain.driver import _hdmap
            from perception.degrade import Degrader
            from perception.mapmatch import Matcher
            m = _hdmap(bus.hello(self.s.world)["map"])
            if not hasattr(m, "_matcher"):
                m._matcher = Matcher(m)
            self._deg = Degrader(self._config(), self.s.world.seed or 0, m._matcher)
        return self._deg

    # ------------------------------------------------------------------ pictures
    def _open(self, w):
        from harness.camera_data import specs
        from perception.pixels import PixelPerception
        from sim.camrender import CamRenderer
        self._pix = PixelPerception(_hello(w, heads=True))
        self._cam = CamRenderer(specs(self._pix.views), self.light, seed=(w.seed or 0) % (2 ** 31))
        self.rng = random.Random((w.seed or 0) * 31 + 7)

    def _pixels(self, w):
        if self._pix is None:
            self._open(w)
        with w.perceived_view(frozenset()):  # the car's own sensors, and nobody in it
            base = bus.sense(w, frozenset())
        base["lamps"] = {}
        self.images = self._cam.render(w)["images"]
        self.queue.append((w.t, self.images))
        lat = self.rng.uniform(*self._config().latency_ms) / 1000.0
        got = None
        while self.queue and self.queue[0][0] <= w.t - lat + 0.026:  # the newest pictures that have come through by now
            got = self.queue.popleft()
        self.fed = (base, got[1] if got else None, got[0] if got else None)  # (deploy/recorder.py)
        f = self._pix.step(base, got[1] if got else None, got[0] if got else None)
        self.ms = dict(self._pix.ms)
        return f

    def summary(self):
        """For the screen."""
        out = {"ms": {k: round(v, 1) for k, v in self.ms.items()}}
        if self._deg is not None:
            n = max(self._deg.stats["messages"], 1)
            out["degrade"] = dict(self._deg.stats, latency_ms=round(self._deg.stats["latency_ms"] / n, 1))
        if self._pix is not None:
            out["tracks"], out["detections"] = len(self._pix.trk.tracks), len(self._pix.dets)
        return out
