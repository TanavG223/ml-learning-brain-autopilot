"""A lane change we merely like — getting away from a car that braked hard, keeping right — never takes
us into a lane that splits off before we could get back. Designed city, merge in the rain, 9305: on the
interstate a car ahead braked hard; we moved right to pass it, into an exit-only lane 100 m before the
split, and were carried off the route."""
import pytest

from planner import ego as PE
from harness.session import Session

ROUTE_LANE, EXIT_LANE = "w5130_1f:3", "w5130_1f:4"


def _behind_a_slow_car_beside_an_exit_lane():
    s = Session("osm:queen_city", "off", seed=1)
    w = s.world
    lanes = w.map.lanes
    w.cfg = dict(w.cfg, cars=0, bikes=0, peds=0)
    w._bubble = None
    for k in [k for k, v in w.vehicles.items() if not v.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    e = w.ego
    ln = lanes[ROUTE_LANE]
    e.lane, e.s, e.v, e.a, e.a_cmd, e.d, e.d_dot, e.lc_T, e.lc_dir, e.route = ln, 3.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, []
    e.update_pose(lanes)
    s.tour = False
    s.set_destination("d_exit_fw_i_77_north")
    assert s.route.cost(ROUTE_LANE, 5.0) < s.route.cost(EXIT_LANE, 5.0)
    slow = w._make_vehicle(ln, 35.0, 11.0, "car")
    slow.cutin, slow.runner, slow.blinker, slow.blinker_stuck, slow.signal_habit = False, "", None, None, 0.0
    slow.v0 = 11.0  # holds 11 m/s on a 29 m/s road
    slow.next_lc_check = 1e9
    slow.update_pose(lanes)
    w._rebuild_occ()
    w._rebuild_arrays()
    lanes_seen = set()
    for _ in range(int(5.0 / 0.05)):
        s.step()
        lanes_seen.add(e.lane.id)
        if w.ego_collisions:
            break
    return lanes_seen, w.ego_collisions


def test_it_stays_in_the_route_lane_behind_a_slow_car_rather_than_take_the_exit_lane():
    seen, cols = _behind_a_slow_car_beside_an_exit_lane()
    assert EXIT_LANE not in seen and not cols


def test_not_judging_how_soon_it_would_need_to_be_back_it_moves_into_the_exit_lane(monkeypatch):
    """(the control)"""
    monkeypatch.setattr(PE.EgoPlanner, "_lane_urgency", lambda self, need, ego, lc_T, nb=None: 0.0)
    seen, _ = _behind_a_slow_car_beside_an_exit_lane()
    assert EXIT_LANE in seen
