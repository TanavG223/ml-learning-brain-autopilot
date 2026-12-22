"""Rain makes far cars look off-centre in their lane. Traffic coming the other way in its own lane is not a
reason to stand on the brakes (that gets us rear-ended); somebody who really comes across still is one.

(Random storm world 458409837: a dozen flat-out stops in three minutes for cars 40-75 m off, none of which
ever left the middle of their lane.)"""
import math

import numpy as np
import pytest

from harness.session import Session
from sim.roadmap import Polyline
from sim.scenarios import add_actor, add_vehicle, place_ego

from tests.test_two_lane_road import WORLD, _road


def _storm_road(seed):
    road, ln, op = _road()
    s = Session(WORLD, "off", seed=seed, weather="storm")
    w = s.world
    w._bubble = None
    for k in [k for k, o in w.vehicles.items() if not o.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    return s, w.map.lanes[ln.id], w.map.lanes[op.id]


def _run(s, seconds):
    """(emergency ticks, lowest speed once rolling, furthest right we went)"""
    hard, low, right = 0, 99.0, 0.0
    for i in range(int(seconds * 20)):
        s.step()
        w = s.world
        assert not w.ego_collisions, w.ego_collisions[-1]
        hard += bool(s.plan and s.plan.get("emergency"))
        right = max(right, w.ego.d)
        if i > 40:
            low = min(low, w.ego.v)
    return hard, low, right


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_oncoming_traffic_in_its_own_lane(seed):
    s, ln, op = _storm_road(seed)
    w = s.world
    place_ego(w, ln.id, 40.0, 10.0)
    x, y, _ = ln.poly.at(np.array([150.0, 215.0, 280.0, 345.0]))
    for k in range(4):
        q = op.poly.project(float(x[k]), float(y[k]))[0]
        add_vehicle(w, op.id, q, 11.0, "truck" if k % 2 else "car")
    hard, low, _ = _run(s, 22)
    assert hard == 0, f"{hard} emergency ticks for cars in their own lane"
    assert low > 4.0, "slowed to a crawl for traffic that was never in the way"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_one_that_really_comes_across(seed):
    s, ln, _ = _storm_road(seed)
    w = s.world
    place_ego(w, ln.id, 40.0, 10.0)
    ss = np.arange(300.0, 5.0, -2.0)
    x, y, h = ln.poly.at(ss)
    over = ln.width * np.clip((ss - 210.0) / 45.0, 0.0, 1.0)  # its own side, then over the line into ours
    a = add_actor(w, "car", Polyline(np.stack([x - over * np.sin(h), y + over * np.cos(h)], 1)), 0.0, 9.0)
    hard, low, right = _run(s, 20)
    assert low < 8.0 or right > 0.8, "did nothing about a car coming into our lane"


@pytest.mark.parametrize("seed", [1, 2])
def test_the_car_behind_is_not_somebody_beside_us(seed):
    """Braking for something ahead with a car following in the rain: the follower is behind, not alongside,
    and must not turn every way of slowing down into a predicted crash."""
    s, ln, _ = _storm_road(seed)
    w = s.world
    place_ego(w, ln.id, 60.0, 9.0)
    add_vehicle(w, ln.id, 45.0, 9.0, scripted=False)  # an ordinary driver: brakes when we do
    ahead = add_vehicle(w, ln.id, 200.0, 0.0, "truck")
    ahead.a_cmd, ahead.v0 = 0.0, 0.1
    hard, _, _ = _run(s, 20)
    assert hard == 0, s.plan["reason"]
