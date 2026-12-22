"""The camera path (perception/): lens geometry, sensor degradation, tracking, and the messages it makes.

Nothing here needs the trained detector except the last two tests, which are skipped until it has been trained.
"""
import copy
import json
import math

import numpy as np
import pytest

from harness.eyes import Eyes, _hello
from harness.session import Session
from perception.degrade import Degrade, Degrader
from perception.detector import ONNX
from perception.mapmatch import Matcher
from perception.pixels import PixelPerception
from perception.views import build
from sim import bus


def _frame(s):
    return s.eyes.frame("cameras")


@pytest.fixture(scope="module")
def drive():
    s = Session("city", "normal", 5)
    frames = []
    for _ in range(160):
        s.step()
        if s.world.tick % 2 == 0:
            frames.append(copy.deepcopy(_frame(s)))
    return s, frames


def test_views_know_where_every_pixel_looks():
    for v in build():
        W, H = v.size
        u, w = np.meshgrid(np.linspace(2, W - 3, 9), np.linspace(2, H - 3, 7))
        ray = v.ray(u, w)
        P = v.cam.t + ray * 20.0
        u2, w2, ok, d = v.project(P)
        ok &= np.isfinite(v.rays[w.astype(int), u.astype(int)]).all(-1)
        assert ok.sum() > 20
        assert np.abs(u2 - u)[ok].max() < 1e-6 and np.abs(w2 - w)[ok].max() < 1e-6 and np.abs(d - 20)[ok].max() < 1e-9


def test_four_cameras_no_more():
    assert {v.camera for v in build()} == {"front", "left", "right", "rear"}


def test_no_degradation_is_no_change(drive):
    s, frames = drive
    off = Degrade(latency_ms=(0, 0), range_sd=0, bearing_sd=0, speed_sd=(0, 0), heading_sd=0, size_sd=0, miss=0, miss_far=0,
                  false_per_s=0, lamp_miss=0, lamp_wrong=0)
    d = Degrader(off, 1)
    for f in frames[:40]:
        g = d(f)
        a = {(r["c"], r["key"]): r["a"] for r in f["objects"] if r["seen"]}
        b = {(r["c"], r["key"]): r["a"] for r in g["objects"] if r["seen"]}
        assert a.keys() == b.keys()
        for k in a:
            assert np.allclose(np.nan_to_num(a[k]), np.nan_to_num(b[k]))
        assert g["lamps"] == f["lamps"]


def test_degraded_messages_are_late_noisy_and_the_same_format(drive):
    s, frames = drive
    m = Matcher(s.brain._b.map)
    d = Degrader(Degrade(false_per_s=1.0), 3, m)
    keys = {"c", "key", "o", "a", "seen"}
    err, n_in, n_out = [], 0, 0
    for f in frames:
        g = d(f)
        json.dumps(g)
        true = {(r["c"], r["key"]): r["a"] for r in f["objects"]}
        n_in += sum(r["seen"] for r in f["objects"])
        for r in g["objects"]:
            assert set(r) | {"o"} == keys and len(r["a"]) == 11
            if r["c"] == "veh":
                assert r["o"]["lane"] in s.world.map.lanes
            t = true.get((r["c"], r["key"]))
            if t is not None and r["c"] != "ego" and r["seen"]:
                n_out += 1
                err.append(math.hypot(r["a"][0] - t[0], r["a"][1] - t[1]))
    lat = d.stats["latency_ms"] / d.stats["messages"]
    assert 80 <= lat <= 120
    assert 0.6 * n_in < n_out < n_in            # some are missed
    assert 0.1 < np.median(err) < 2.5           # and the rest are a little off
    assert d.stats["ghosts"] > 0
    assert s.brain.tick({"frame": g, "dest": s._dest_data(), "profile": "normal", "speed_offset": 0.0,
                         "manual_throttle": None, "lc_request": None})["plan"]


def test_degradation_is_repeatable_and_worse_in_the_wet(drive):
    s, frames = drive
    a = [Degrader(Degrade(), 9)(f) for f in frames[:3]]
    b = [Degrader(Degrade(), 9)(f) for f in frames[:3]]
    assert json.dumps(a) == json.dumps(b)
    dry, wet = Degrader(Degrade(rain=0, fog=0), 4), Degrader(Degrade(rain=1, fog=1, night=1), 4)
    for f in frames:
        dry(f), wet(f)
    assert wet.stats["missed"] > 1.5 * dry.stats["missed"]


class _Ideal:
    """Stands in for the network: reports what the renderer says is there, with realistic range error."""

    lane = None

    def __init__(self, views):
        self.views, self.rng, self.truth = views, np.random.default_rng(0), None

    def run(self, images):
        out = []
        r = self.truth
        for v in self.views:
            for i, (n, share) in r["seen"][v.name].items():
                o = r["objects"][i]
                if n < 14 or share < 0.25:
                    continue
                P = np.array([o["x"], o["y"], o["z"]])
                u, w, ok, d = v.project(P)
                if not ok:
                    continue
                d *= 1 + 0.02 * self.rng.normal()
                q = v.cam.t + v.ray(u, w) * d
                ray = P - v.cam.t
                cls = {"ped": "person", "child": "person", "bike": "cyclist", "moto": "cyclist", "debris": "object",
                       "animal": "object"}.get(o["kind"], "vehicle")
                out.append({"cls": cls, "score": 0.9, "x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "range": float(d),
                            "l": o["l"], "w": o["w"], "h": o["h"], "brake": o["brake"], "blink": o["blink"],
                            "az": math.atan2(ray[1], ray[0]), "sd_r": 0.15 + 0.03 * d, "sd_t": 0.1 + 0.002 * d, "view": v.name})
        return out


def test_tracker_turns_detections_into_road_users_with_the_right_speed():
    from harness.camera_data import specs
    from sim.camrender import CamRenderer
    s = Session("city", "normal", 11)
    views = build()
    det = _Ideal(views)
    p = PixelPerception(_hello(s.world, heads=True), detector=det)
    cam = CamRenderer(specs(views))
    pos, spd, found, total = [], [], 0, 0
    for k in range(200):
        s.step()
        w = s.world
        if w.tick % 2:
            continue
        with w.perceived_view(frozenset()):
            base = bus.sense(w, frozenset())
        assert len(base["objects"]) == 1  # nobody but ourselves in what the car's own sensors say
        det.truth = cam.render(w)
        f = p.step(base, det.truth["images"], w.t)
        if k < 80:
            continue
        got = [r for r in f["objects"] if r["c"] in ("veh", "act") and r["seen"]]
        for i in {i for q in det.truth["seen"].values() for i, (n, sh) in q.items() if n > 60 and sh > 0.5}:
            o = det.truth["objects"][i]["obj"]
            D = math.hypot(o.x - w.ego.x, o.y - w.ego.y)
            if D > 45 or not hasattr(o, "lane"):
                continue
            total += 1
            near = min(got, key=lambda r: math.hypot(r["a"][0] - o.x, r["a"][1] - o.y), default=None)
            if near is None or math.hypot(near["a"][0] - o.x, near["a"][1] - o.y) > 3.0:
                continue
            found += 1
            pos.append(math.hypot(near["a"][0] - o.x, near["a"][1] - o.y))
            spd.append(abs(near["a"][3] - o.v))
    assert total > 50 and found > 0.9 * total
    assert np.median(pos) < 0.7 and np.median(spd) < 0.8


needs_net = pytest.mark.skipif(not ONNX.exists(), reason="checkpoints/detector.onnx is not trained yet")


@needs_net
def test_the_car_drives_on_pictures_alone():
    s = Session("city", "normal", 7)
    s.perception = "pixels"
    x0, y0 = s.world.ego.x, s.world.ego.y
    seen = lamps = 0
    real_sense = bus.sense

    def spy(w, ids):
        f = real_sense(w, ids)
        assert len(f["objects"]) == 1, "the simulator told the pixel path who is around"
        return f
    bus.sense = spy
    try:
        for _ in range(300):
            s.step()
            seen = max(seen, s.eyes.summary()["tracks"])
            lamps = max(lamps, len(s.eyes._pix.lamps))
    finally:
        bus.sense = real_sense
    assert not s.world.ego_collisions
    assert seen >= 3 and lamps >= 1
    assert math.hypot(s.world.ego.x - x0, s.world.ego.y - y0) > 10


@needs_net
def test_pixel_messages_run_the_brain_in_its_own_process():
    import os
    old = os.environ.get("FSD_BRAIN")
    os.environ["FSD_BRAIN"] = "process"
    try:
        s = Session("city", "normal", 8)
        s.perception = "pixels"
        for _ in range(30):
            s.step()
        assert s.plan is not None
        s.close()
    finally:
        os.environ.pop("FSD_BRAIN") if old is None else os.environ.__setitem__("FSD_BRAIN", old)
