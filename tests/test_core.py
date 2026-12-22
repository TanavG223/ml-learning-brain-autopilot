import math

import numpy as np
import pytest

from nav.router import Route
from planner.predict import TIMES, pack, predict
from safety.checks import collision_check_oriented, rss_min_gap
from sim.geometry import Polyline, obb_overlap
from sim.maps.city import build_city
from sim.maps.highway import build_highway
from harness.session import Session


def test_polyline_arclength_and_extrapolation():
    p = Polyline([[0, 0], [10, 0], [10, 10]])
    assert p.length == pytest.approx(20.0)
    x, y, h = p.at(5.0)
    assert (x, y) == pytest.approx((5.0, 0.0))
    x, y, _ = p.at(25.0)  # extrapolates beyond the end along the final heading
    assert y == pytest.approx(15.0, abs=0.2)


def test_obb_overlap():
    assert obb_overlap((0, 0, 0, 4, 2), (3.5, 0, 0, 4, 2))
    assert not obb_overlap((0, 0, 0, 4, 2), (4.5, 0, 0, 4, 2))


@pytest.mark.parametrize("builder", [build_city, build_highway])
def test_lane_graph_is_consistent(builder):
    m = builder()
    for ln in m.lanes.values():
        for s in ln.successors:
            assert ln.id in m.lanes[s].predecessors
            # successor starts where this lane ends
            gap = np.hypot(*(m.lanes[s].poly.pts[0] - ln.poly.pts[-1]))
            assert gap < 0.5, (ln.id, s, gap)
        for nb in (ln.left, ln.right):
            if nb:
                assert m.lanes[nb].kind == ln.kind


def test_city_connector_signal_phases():
    m = build_city()
    conns = [l for l in m.lanes.values() if l.signal]
    assert conns
    assert {c.movement for c in conns} == {"straight", "left", "right"}
    for c in conns:
        assert c.phase in ("ns", "ew", "ns_left", "ew_left")
        if c.movement == "left":
            assert c.phase.endswith("_left")


def test_router_reaches_every_city_destination():
    m = build_city()
    start = next(l for l in m.lanes.values() if l.id == "n1_1>n2_1:1")
    for d in m.destinations:
        r = Route(m, d)
        assert r.cost(start.id, 10.0) < float("inf"), d.name
        nxt, remaining = r.summary(start.id, 10.0)
        assert remaining > 0


def test_rss_gap_monotonic():
    assert rss_min_gap(20, 20) > rss_min_gap(10, 10)
    assert rss_min_gap(10, 20) < rss_min_gap(10, 10)
    assert rss_min_gap(0, 30) == 0.0


def test_collision_check_detects_stopped_obstacle():
    s = Session("highway", "off", seed=1)
    w = s.world
    ego = w.ego
    # straight-line candidate through a stopped car placed 20 m ahead
    xs = ego.x + 25.0 * TIMES * math.cos(ego.h)
    ys = ego.y + 25.0 * TIMES * math.sin(ego.h)
    EX, EY, EH = xs[None], ys[None], np.full((1, len(TIMES)), ego.h)
    from planner.predict import Hyp
    from types import SimpleNamespace
    obj = SimpleNamespace(length=4.6, width=1.9, id=999)
    ox, oy = ego.x + 20 * math.cos(ego.h), ego.y + 20 * math.sin(ego.h)
    hyp = Hyp(obj, "car", "lane", np.full(len(TIMES), ox), np.full(len(TIMES), oy), np.full(len(TIMES), ego.h),
              np.ones(len(TIMES), bool))
    fk, hi = collision_check_oriented(EX, EY, EH, ego.length, ego.width, pack([hyp]), np.array([True]))
    assert fk[0] < len(TIMES) and hi[0] == 0


def test_ego_stops_for_red_light():
    s = Session("city", "off", seed=5)
    w = s.world
    for _ in range(int(120 / 0.05)):
        s.step()
    assert not any(v["rule"] == "signal" for v in s.laws.violations)
    assert w.ego_collisions == []
    assert s.distance_m > 50


def test_short_city_stress_episode_is_clean():
    s = Session("city", "extreme", seed=11)
    for _ in range(int(60 / 0.05)):
        s.step()
    assert [c for c in s.world.ego_collisions if c["category"] == "at_fault"] == []
    assert s.laws.violations == []
