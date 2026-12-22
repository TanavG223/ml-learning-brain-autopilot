"""On a road with one lane each way there is no second lane to escape to. What a good driver still does:
goes round something that stands there once the other side is free, waits while it is not, keeps ahead of
someone running up from behind, and moves out of the way of someone coming head-on.

(Random worlds 3020 chaos/storm: stood 160 s behind a dead truck; 3003, 3017: held its speed until the car
behind drove into it; 3034, 3037: stopped dead in front of a wrong-way driver.)"""
import math

import numpy as np
import pytest

from harness.session import Session
from sim.roadmap import Polyline
from sim.scenarios import add_actor, add_vehicle, place_ego

WORLD = "osm:world_3020"


def _road():
    """An empty world and a long straight stretch with one lane each way."""
    s = Session(WORLD, "off", seed=3)
    w = s.world
    w._bubble = None
    for k in [k for k, o in w.vehicles.items() if not o.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    lanes = w.map.lanes
    for ln in lanes.values():
        if ln.kind != "drive" or ln.freeway or ln.left or ln.right or ln.length < 380 or not ln.successors:
            continue
        x, y, h = ln.poly.at(np.linspace(20, 330, 60))
        if np.ptp(np.unwrap(h)) > 0.5:
            continue
        j = 25
        ox, oy = x[j] - ln.width * math.sin(h[j]), y[j] + ln.width * math.cos(h[j])
        op = [o for o in lanes.values() if o.kind == "drive" and o.id != ln.id
              and abs(o.poly.project(ox, oy)[1]) < 0.6 and np.hypot(*(np.array(o.poly.at(o.poly.project(ox, oy)[0])[:2]) - (ox, oy))) < 0.8]
        if op:
            return s, ln, op[0]
    pytest.skip("no such road in this world")


def _drive(s, seconds, until=None):
    for _ in range(int(seconds * 20)):
        s.step()
        assert not s.world.ego_collisions, s.world.ego_collisions[-1]
        if until is not None and until():
            return True
    return False


def _oncoming(w, ln, s_from, v):
    """A car on the other side of the road, coming toward us from arc length s_from of our lane."""
    ss = np.arange(s_from, 5.0, -2.0)
    x, y, h = ln.poly.at(ss)
    return add_actor(w, "car", Polyline(np.stack([x - ln.width * np.sin(h), y + ln.width * np.cos(h)], 1)), 0.0, v)


def test_goes_round_a_dead_truck_when_the_other_side_is_free():
    s, ln, _ = _road()
    w = s.world
    place_ego(w, ln.id, 60.0, 10.0)
    tr = add_vehicle(w, ln.id, 140.0, 0.0, "truck")
    tr.a_cmd, tr.v0 = 0.0, 0.1
    assert _drive(s, 45, lambda: w.ego.lane is ln and w.ego.s > 170.0), s.plan["reason"]
    assert _drive(s, 6, lambda: abs(w.ego.d) < 0.3), "never came back to its own side"


def test_waits_for_oncoming_traffic_first():
    s, ln, _ = _road()
    w = s.world
    place_ego(w, ln.id, 95.0, 5.0)
    tr = add_vehicle(w, ln.id, 140.0, 0.0, "truck")
    tr.a_cmd, tr.v0 = 0.0, 0.1
    cars = [_oncoming(w, ln, 250.0 + 70.0 * k, 12.0) for k in range(2)]
    out = []

    def watch():
        near = [c for c in cars if not c.dead and c.id in w.actors
                and -3.0 < (c.x - w.ego.x) * math.cos(w.ego.h) + (c.y - w.ego.y) * math.sin(w.ego.h) < 40.0]
        if near:
            out.append(w.ego.d)
        return w.ego.s > 170.0
    assert _drive(s, 60, watch), s.plan["reason"]
    assert out and min(out) > -1.0, "was out on the other side with a car coming"


def test_does_not_leave_the_lane_for_a_queue_at_a_junction():
    s, ln, _ = _road()
    w = s.world
    L = ln.length
    place_ego(w, ln.id, L - 80.0, 6.0)
    for k in range(3):
        q = add_vehicle(w, ln.id, L - 5.0 - 8.0 * k, 0.0)
        q.a_cmd, q.v0 = 0.0, 0.1
    _drive(s, 25)
    assert w.ego.d > -1.0


def test_keeps_ahead_of_someone_who_does_not_slow_down():
    s, ln, _ = _road()
    w = s.world
    v = 9.0
    place_ego(w, ln.id, 60.0, v)
    ss = np.arange(20.0, ln.length - 5.0, 2.0)
    x, y, _ = ln.poly.at(ss)
    add_actor(w, "car", Polyline(np.stack([x, y], 1)), 8.0, v + 3.0)
    low = [v]
    _drive(s, 14, lambda: low.append(w.ego.v))
    assert min(low) > v - 0.5 and max(low) >= v + 2.5


@pytest.mark.parametrize("v", [6.0, 9.0, 12.0])
def test_moves_out_of_the_way_of_a_wrong_way_driver(v):
    s, ln, _ = _road()
    w = s.world
    place_ego(w, ln.id, 60.0, 10.0)
    ss = np.arange(230.0, 5.0, -2.0)
    x, y, _ = ln.poly.at(ss)
    a = add_actor(w, "car", Polyline(np.stack([x, y], 1)), 0.0, v, flags=("wrongway",))
    _drive(s, 40, lambda: (a.x - w.ego.x) * math.cos(w.ego.h) + (a.y - w.ego.y) * math.sin(w.ego.h) < -15.0)
    assert _drive(s, 15, lambda: abs(w.ego.d) < 0.4 and w.ego.v > 3.0), "did not carry on afterwards"
