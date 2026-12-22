"""What the brain does when every way of driving on has been turned down (planner/ego.py, the emergency
choice) and how it treats a car angled towards it (EgoPlanner._nosing_in).

Braking is the answer to what is ahead of us. It is not a refuge from a vehicle that is coming at the
place where we would be standing: there, the way of staying in our lane that touches nothing is."""
import math

import numpy as np
import pytest

import planner.ego as PE
from safety.checks import body_gap
from sim.agents import Actor
from sim.geometry import Polyline, obb_overlap
from brainview import sync
from harness.session import Session

CAR = (4.6, 1.85)


# ---- the measure -----------------------------------------------------------------------------------------
def _gap(a, b):
    return float(body_gap(np.array(a[0]), np.array(a[1]), np.array(a[2]), a[3], a[4],
                          np.array(b[0]), np.array(b[1]), np.array(b[2]), b[3], b[4]))


def test_room_between_two_bodies():
    ego = (0.0, 0.0, 0.0, 4.7, 1.9)
    beside = (0.0, 0.5 * 1.9 + 0.5 + 0.5 * 1.85, 0.0, *CAR)  # parallel, half a metre off our side
    assert _gap(ego, beside) == pytest.approx(0.5)
    ahead = (0.5 * 4.7 + 2.0 + 0.5 * 4.6, 0.0, 0.0, *CAR)  # nose to tail, two metres
    assert _gap(ego, ahead) == pytest.approx(2.0)
    across = (0.0, 0.5 * 1.9 + 0.3 + 0.5 * 4.6, math.pi / 2, *CAR)  # its nose 0.3 m off our door
    assert _gap(ego, across) == pytest.approx(0.3)
    assert _gap(ego, (1.0, 0.5, 0.3, *CAR)) < 0.0  # in each other


def _outline(box, n=60):
    x, y, h, L, W = box
    c, sn = math.cos(h), math.sin(h)
    t = np.linspace(-0.5, 0.5, n)
    u = np.concatenate([t * L, t * L, np.full(n, -0.5 * L), np.full(n, 0.5 * L)])
    v = np.concatenate([np.full(n, -0.5 * W), np.full(n, 0.5 * W), t * W, t * W])
    return np.stack([x + u * c - v * sn, y + u * sn + v * c], axis=1)


@pytest.mark.parametrize("seed", range(12))
def test_room_is_never_more_than_there_is_and_has_the_right_sign(seed):
    rng = np.random.default_rng(seed)
    for _ in range(40):
        a = (0.0, 0.0, float(rng.uniform(-3, 3)), 4.7, 1.9)
        b = (float(rng.uniform(-7, 7)), float(rng.uniform(-7, 7)), float(rng.uniform(-3, 3)), *CAR)
        g = _gap(a, b)
        assert (g < 0.0) == obb_overlap(a, b)
        if g > 0.0:  # measured outline to outline, there is at least that much
            pa, pb = _outline(a), _outline(b)
            d = float(np.sqrt(((pa[:, None, :] - pb[None, :, :]) ** 2).sum(-1)).min())
            assert g <= d + 1e-6


# ---- the choice ------------------------------------------------------------------------------------------
def _drive_down(delay, rule=True, monkeypatch=None):
    """We turn left across the front of a car standing in the junction to let us go; `delay` s after our
    front is nearly level with it, it drives at us (2 m/s^2). Returns (hit, our slowest speed while it was
    coming and had not yet passed, what the brain said)."""
    if not rule:
        monkeypatch.setattr(PE.EgoPlanner, "_real_room",
                            staticmethod(lambda cs, hyps, packed, ego: {id(c): 9.0 for c in cs}))
    s = Session(scenario="wave_on_drive_down", driver="planner", seed=1,
                params={"v": 1.6, "accel": 2.0, "delay": delay, "creep": 9.25}, weather="clear")
    w, e = s.world, s.world.ego
    slowest, said, t_go = 99.0, set(), None
    while s.scenario.status == "running" and w.t < 20.0:
        s.step()
        car = next(o for o in w.vehicles.values() if not o.is_ego)
        if car.v > 0.05 and t_go is None:
            t_go = w.t
        if t_go is not None and w.t - t_go < 1.2:
            slowest = min(slowest, e.v)
            said.add(str((s.planner.last or {}).get("reason", "")).split(" — ")[0])
    return s.scenario.status == "collision", slowest, said


@pytest.mark.parametrize("delay", [0.40, 0.48])
def test_does_not_stop_in_the_path_of_a_car_that_drives_at_it(delay):
    hit, slowest, said = _drive_down(delay)
    assert not hit
    assert slowest > 4.0, (slowest, said)  # it kept going: stopping here is stopping across its bonnet
    assert "EMERGENCY BRAKING" not in said


def test_without_that_choice_the_same_car_hits_us_standing_still(monkeypatch):
    hit, slowest, said = _drive_down(0.48, rule=False, monkeypatch=monkeypatch)
    assert hit and slowest < 1.0 and "EMERGENCY BRAKING" in said


def test_still_brakes_for_what_is_ahead():
    # someone steps out 1.4 s ahead of us at 10 m/s: stopping short is possible, and is what it does
    s = Session(scenario="ped_step_in", driver="planner", seed=1, params={"v": 10.0, "ttc": 1.4}, weather="clear")
    w, e = s.world, s.world.ego
    slowest = 99.0
    while s.scenario.status == "running" and w.t < 12.0:
        s.step()
        slowest = min(slowest, e.v)
    assert s.scenario.status != "collision"
    assert slowest < 1.0


# ---- a car angled towards us -------------------------------------------------------------------------------
def _angled(lon, lat, rel, v=1.0):
    """The cautions the brain takes for one car at (lon ahead, lat to the left) of us, its nose turned
    `rel` rad from our direction, rolling at `v`."""
    s = Session("city", "off", seed=3)
    w, e = s.world, s.world.ego
    for k in [k for k, o in w.vehicles.items() if not o.is_ego]:
        del w.vehicles[k]
    c, sn = math.cos(e.h), math.sin(e.h)
    x, y, h = e.x + lon * c - lat * sn, e.y + lon * sn + lat * c, e.h + rel
    path = Polyline([(x + i * 2.0 * math.cos(h), y + i * 2.0 * math.sin(h)) for i in range(-2, 30)])
    ac = Actor(w._id(), "car", path, 4.0, v)
    ac.update_pose()
    w.actors[ac.id] = ac
    assert math.hypot(ac.x - x, ac.y - y) < 1e-6
    w._rebuild_arrays()
    return s.planner._nosing_in(sync(s).ego, None)  # asked of the brain, on what the car's sensors send it


def test_slows_for_a_car_that_could_come_out_in_front_of_us():
    assert _angled(15.0, -3.5, 0.5)  # ahead on the right, angled into our lane
    assert _angled(12.0, -5.0, math.pi / 2)  # nosing out of a side road ahead
    assert _angled(14.0, 3.5, -0.5)  # the same from the left


def test_does_not_slow_for_one_aimed_at_where_we_already_are():
    # slowing cannot get us out of the way of these; it only keeps us there for longer
    assert not _angled(1.0, -4.4, 2.1)  # beside us, pointing back across our tail
    assert not _angled(1.5, -5.0, math.pi / 2)  # our front is already across the line it is coming along
    assert not _angled(1.0, 4.4, -2.1)
