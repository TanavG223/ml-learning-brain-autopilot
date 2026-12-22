"""When there is no plan to follow, the car still has to do the right thing: stop in its lane, hazard lights
on, as gently as the road ahead allows — and hand back when the planner is well again."""
import math

import pytest

from harness.session import Session
from safety.checks import FIRM, FULL, HOLD, MinimalRisk, last_resort_accel, plan_fault


def good(**kw):
    return {"control": dict({"a_cmd": 0.5, "d_bias": 0.0, "blinker": None, "route": []}, **kw), "plan": {"path": [[0, 0]]}}


def test_nonsense_answers_are_recognised():
    assert plan_fault(good()) is None
    assert plan_fault(None) and plan_fault({})
    assert plan_fault(good(a_cmd=float("nan")))
    assert plan_fault(good(a_cmd=40.0))
    assert plan_fault(good(d_bias=None))
    bad = good()
    bad["plan"]["path"] = [[0.0, float("inf")]]
    assert plan_fault(bad)


def test_brakes_no_harder_than_it_has_to():
    assert MinimalRisk.accel(20.0) == -FIRM
    assert MinimalRisk.accel(20.0, [(100.0, 20.0)]) == -FIRM  # it moves as fast as we do
    a = MinimalRisk.accel(20.0, [(45.0, 0.0)])  # a stopped car: firm would end in it
    assert -FULL < a < -FIRM
    assert 20.0 ** 2 / (2 * -a) < 45.0
    assert MinimalRisk.accel(20.0, [(5.0, 0.0)]) == -FULL
    assert MinimalRisk.accel(0.0) == HOLD


def test_last_resort_takes_the_energy_out_unless_it_is_an_escape():
    assert last_resort_accel(-3.0, False) == -FULL
    assert last_resort_accel(2.0, True) == 2.0


def test_takes_over_hands_back_and_latches():
    m = MinimalRisk()
    assert not m.active(0.0, 10.0, None)
    assert m.active(0.1, 10.0, "x")
    assert m.active(0.2, 9.7, None)  # well again, but not for long enough
    assert not m.active(1.3, 8.0, None)
    for k in range(20):  # gone for two seconds: now it has to come to a stop first
        assert m.active(5.0 + k / 10, 8.0, "x")
    assert m.active(20.0, 5.0, None)
    assert m.active(21.5, 5.0, None)
    assert not m.active(22.0, 0.0, None)


def test_a_stuck_picture_is_noticed():
    m = MinimalRisk()
    assert [m.frame_fault(t) is not None for t in (0.0, 0.1, 0.1, 0.1, 0.1, 0.2)] == [False] * 4 + [True, False]


@pytest.fixture
def lenient(monkeypatch):
    monkeypatch.setenv("FSD_STRICT", "0")


def _drive(s, secs):
    vs = []
    for _ in range(int(secs / 0.05)):
        s.step()
        vs.append(s.world.ego.v)
    return vs


def test_a_planner_that_dies_in_traffic_ends_in_a_safe_stop(lenient, monkeypatch):
    s = Session("highway", "normal", 7)
    _drive(s, 8)
    ego = s.world.ego
    assert ego.v > 10
    pl = s.brain.planner
    monkeypatch.setattr(pl, "plan", lambda *a, **k: 1 / 0)
    v0, lane_changes = ego.v, ego.in_lane_change
    _drive(s, 1.0)
    assert "hazard" in ego.flags
    vs = _drive(s, v0 / FIRM + 6)
    assert vs[-1] < 0.1
    assert ego.crashed_at < 0
    if not lane_changes:
        assert abs(ego.d) < 0.6
    monkeypatch.undo()
    monkeypatch.setenv("FSD_STRICT", "0")
    _drive(s, 6)
    assert "hazard" not in ego.flags and s.brain._b.fallback.since is None


def test_not_a_number_never_reaches_the_pedals(lenient, monkeypatch):
    s = Session("city", "normal", 5)
    _drive(s, 2)
    pl = s.brain.planner
    real = pl.plan

    def broken(*a, **k):
        r = real(*a, **k)
        s.brain._b.world.ego.a_cmd = float("nan")
        return r
    monkeypatch.setattr(pl, "plan", broken)
    _drive(s, 2)
    assert "a_cmd" in s.brain._b.fallback.reason
    assert math.isfinite(s.world.ego.v) and math.isfinite(s.world.ego.a_cmd)
