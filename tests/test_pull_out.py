"""A car standing in the next lane pulls out as we come up beside it.

merge/clear 9104 on the designed city: the brain pulled out to pass a car that had brake-checked to a
standstill, and that car steered out into its side. Two things were wrong on the brain's side of it. It
judged how fast the other was coming over from the way its body pointed — which, for a car that has only
just begun to turn, is a fraction of how fast its nose is really moving; and it predicted the rest of the
move at that first slow pace, as a box square to the lane. So it planned to slip past on the far side
with a hand's width to spare, accelerating, and braked only when the two were level.

A vehicle that has begun to move over is predicted the way vehicles really do it: quicker as it gets
going, nose first."""
import math

import numpy as np
import pytest

from planner.predict import DT, TIMES, _lateral_profile, _nose_first
from sim.geometry import obb_overlap
from harness.session import Session
from sim.world import World


def _clearance(a, b):
    if obb_overlap((a.x, a.y, a.h, a.length, a.width), (b.x, b.y, b.h, b.length, b.width)):
        return -1.0
    lo, hi = 0.0, 4.0
    for _ in range(12):
        mid = (lo + hi) / 2
        if obb_overlap((a.x, a.y, a.h, a.length + 2 * mid, a.width + 2 * mid), (b.x, b.y, b.h, b.length, b.width)):
            hi = mid
        else:
            lo = mid
    return lo


def _pull_out(back, decide_at):
    """The ego starts from rest `back` m behind a car standing in the lane to its right (so it is doing
    7 m/s from 16 m, 11 from 40, 17 from 100 when it gets there); that driver decides to pull out when
    the ego is `decide_at` m behind. Returns (what the driver did, smallest clearance, the ego's hardest
    braking, collisions)."""
    s = Session("highway", "off", seed=1)
    s.tour = True
    w = s.world
    e = w.ego
    lanes = w.map.lanes
    w.cfg = dict(w.cfg, cars=0)
    for k in [k for k, v in w.vehicles.items() if not v.is_ego]:
        del w.vehicles[k]
    ln = e.lane if e.lane.right else lanes[e.lane.left]
    nb = lanes[ln.right]
    e.lane, e.s, e.v, e.a, e.a_cmd, e.d, e.d_dot, e.lc_T, e.route = ln, 60.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, []
    e.update_pose(lanes)
    car = w._make_vehicle(nb, (60.0 + back) * nb.length / ln.length, 0.0, "car")
    car.cutin, car.runner, car.blinker, car.blinker_stuck, car.signal_habit = True, "", None, None, 0.0
    car.stall_until = 1e9  # stands until it decides
    car.update_pose(lanes)
    w._rebuild_occ()
    w._rebuild_arrays()
    did, worst, hardest, decided = None, 9.0, 0.0, False
    for _ in range(int(60.0 / 0.05)):
        rel = car.s * ln.length / car.lane.length - e.s
        if not decided and rel <= decide_at:
            car.stall_until, car.next_lc_check, decided = -1.0, 1e9, True
            assert car.start_lane_change("left", lanes, 2.2)
        s.step()
        worst = min(worst, _clearance(e, car))
        hardest = min(hardest, e.a)
        if decided and did is None:
            if car.lc_T == 0.0 and car.lane is nb:
                did = "stayed"
            elif car.lane is ln and abs(car.d) < 1.0:
                did = "went"
        if e.s - car.s > 40.0 or w.ego_collisions:
            break
    return did, worst, hardest, w.ego_collisions


@pytest.mark.parametrize("back,decide_at", [(16.0, 12.0), (40.0, 30.0), (40.0, 22.0), (100.0, 30.0), (16.0, 3.0)])
def test_a_driver_who_looks_never_costs_us_more_than_a_touch_of_the_brakes(back, decide_at):
    did, worst, hardest, cols = _pull_out(back, decide_at)
    assert not cols and worst > 1.0, f"{did}: within {worst:.2f} m"
    assert hardest > -4.0, f"{did}: braked at {hardest:.1f} m/s²"


@pytest.mark.parametrize("back,decide_at", [(16.0, 12.0), (16.0, 9.0), (40.0, 22.0), (40.0, 16.0), (100.0, 30.0)])
def test_a_driver_who_does_not_look_is_still_not_hit(monkeypatch, back, decide_at):
    """The other driver's second look is the simulator's rule, not something to count on: with it switched
    off the car comes out whatever is beside it. These ended in contact, or within a hand's width."""
    monkeypatch.setattr(World, "_lc_look_again", lambda self, veh: False)
    did, worst, hardest, cols = _pull_out(back, decide_at)
    assert not cols and worst > 0.3, f"{did}: within {worst:.2f} m, hardest braking {hardest:.1f}"


# ---- the prediction itself --------------------------------------------------------------------------------
def _seen(d, d_dot, v, a=0.0):
    w = World("highway", "off", 1)
    ln = next(l for l in w.map.lanes.values() if l.left and l.right)
    o = w._veh_proxy(w.ego)
    o.lane, o.s, o.d, o.d_dot, o.v, o.a = ln, 50.0, d, d_dot, v, a
    return w, ln, o


def test_holding_its_line_is_one_possibility_and_stays_where_it_is():
    w, ln, o = _seen(0.3, 0.1, 12.0)
    (only,) = _lateral_profile(w, o)
    assert np.allclose(only, 0.3)


def test_a_wobble_inside_its_lane_is_not_a_lane_change():
    w, ln, o = _seen(-0.3, -0.4, 12.0)  # two seconds of this would still leave it in its own lane
    profs = _lateral_profile(w, o)
    assert all(abs(p[-1]) < 1e-9 for p in profs)  # back to the middle of its lane, whichever pace


def test_one_that_has_begun_to_move_over_gets_there_sooner_than_its_first_drift_says():
    w, ln, o = _seen(-0.6, -0.8, 2.0, a=1.4)  # rolling at 2 m/s and speeding up, 0.8 m/s to the left already
    quick, steady = _lateral_profile(w, o)
    sep = (ln.width + w.map.lanes[ln.left].width) / 2
    assert steady[-1] == pytest.approx(-sep) and quick[-1] == pytest.approx(-sep)  # both end in the next lane
    t_steady = float(TIMES[np.argmax(steady <= -sep + 0.3)])
    t_quick = float(TIMES[np.argmax(quick <= -sep + 0.3)])
    assert 1.5 < t_quick < 3.0 < t_steady  # a pull-out measured in the simulator takes about 2 s from here
    assert np.all(np.abs(np.diff(quick)) / DT <= 0.5 * (2.0 + 1.4 * TIMES[1:]) + 1e-9)  # never faster than it can steer
    assert np.all(quick <= steady + 1e-9)


def test_a_body_moving_over_points_into_the_lane_it_is_taking():
    w, ln, o = _seen(-0.6, -0.8, 2.0, a=1.4)
    quick, steady = _lateral_profile(w, o)
    s_along = 2.0 * TIMES
    h = _nose_first(np.zeros(len(TIMES)), quick, s_along)
    assert h.max() > math.radians(12) and h.min() > -1e-9  # nose to the left (+), by a good 12 degrees at most
    assert abs(h[-1]) < 1e-6  # straight again once it is there
    assert np.all(_nose_first(np.zeros(len(TIMES)), np.full(len(TIMES), 0.4), s_along) == 0.0)
