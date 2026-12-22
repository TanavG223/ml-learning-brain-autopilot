"""The independent auditor must catch every overlap, and flag the ones the sim did not record."""
import math
import random

import numpy as np

from eval.audit import Auditor
from eval.geom2d import gap_many, penetration_many, sat_overlap_many
from sim.geometry import obb_overlap
from harness.session import Session


def test_geometry_matches_sim_sat():
    rng = random.Random(3)
    for _ in range(3000):
        a = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-4, 4), rng.uniform(0.3, 12), rng.uniform(0.3, 2.6))
        b = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-4, 4), rng.uniform(0.3, 12), rng.uniform(0.3, 2.6))
        assert bool(sat_overlap_many(a, np.array([b]))[0]) == obb_overlap(a, b)


def test_gap_and_penetration_simple():
    a = (0.0, 0.0, 0.0, 4.0, 2.0)
    B = np.array([[5.0, 0.0, 0.0, 4.0, 2.0],   # 1 m nose-to-tail gap
                  [3.5, 0.0, 0.0, 4.0, 2.0],   # 0.5 m overlap
                  [0.0, 2.2, math.pi / 2, 0.4, 0.4]])  # 1 m above the roof edge... (half 0.2)
    g = gap_many(a, B)
    assert abs(g[0] - 1.0) < 1e-9 and g[1] == 0.0 and abs(g[2] - 1.0) < 1e-9
    p = penetration_many(a, B)
    assert p[0] == 0.0 and abs(p[1] - 0.5) < 1e-9


def _session():
    s = Session("city", "off", 11)
    for _ in range(5):
        s.step()
    return s


def _other(s):
    w = s.world
    return next(v for v in w.vehicles.values() if not v.is_ego)


def test_detects_overlap_the_sim_did_not_record():
    s = _session()
    aud = Auditor(s)
    aud.check()
    w = s.world
    o = _other(s)
    # teleport an NPC onto the ego AFTER the sim's collision pass: the sim cannot have recorded it
    o.x, o.y, o.h = w.ego.x + 1.0, w.ego.y, w.ego.h
    aud.check()
    kinds = [i["kind"] for i in aud.incidents]
    assert "missed_collision" in kinds, kinds


def test_recorded_collision_is_a_crash_not_missed():
    s = _session()
    aud = Auditor(s)
    w = s.world
    o = _other(s)
    o.scripted = True
    o.lane, o.s, o.v, o.d = w.ego.lane, w.ego.s + 1.0, 0.0, 0.0
    o.update_pose()
    aud.step()  # the sim's own collision pass runs inside this step
    kinds = [i["kind"] for i in aud.incidents]
    assert w.ego_collisions, "sim did not record a planted overlap"
    assert "crash" in kinds and "missed_collision" not in kinds, kinds


def test_near_miss_and_teleport():
    s = _session()
    aud = Auditor(s)
    aud.check()
    w = s.world
    o = _other(s)
    e = w.ego
    o.h = e.h
    o.x = e.x + math.cos(e.h) * (e.length / 2 + o.length / 2 + 0.2)
    o.y = e.y + math.sin(e.h) * (e.length / 2 + o.length / 2 + 0.2)
    aud.check()
    assert any(i["kind"] == "near_miss" for i in aud.incidents)
    e.x += 25.0
    aud.check()
    assert any(i["kind"] == "teleport" for i in aud.incidents)
