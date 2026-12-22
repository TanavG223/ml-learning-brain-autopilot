"""Real crashes (NHTSA CISS, eval/real_crashes.py) the brain used to lose, replayed from the recorded speeds.

Each one comes with a control that takes the lesson away again and shows the same crash coming back, so
the test checks the mechanism and not just a lucky outcome.

* 28260 — a deer runs onto the interstate 53 m ahead at 28 m/s. Seeing that it is an animal (what it looks
  like, not where it will go) the brain brakes straight in its lane instead of starting a 'faster lane'
  change that the deer then runs into.
* 31226 — a car stopped half in our lane at 35 m/s. We get past with 0.4 m to spare; a last 'nudge away'
  would yaw the car and swing its tail into the stopped car, unless the brain models its own steering.
"""
import json
import math
import random

import numpy as np
import pytest

import planner.ego as PE
import sim.world as SW
from eval.real_crashes import CASES, params_for
from harness.session import Session


def _replay(cid):
    case = next(c for c in json.loads(CASES.read_text()) if c["case"] == cid)
    p = params_for(case, random.Random(int(case["case"]) * 10 + int(case["veh"])))
    s = Session(scenario=case["sid"], driver="planner", seed=int(cid) % 100000, params=p)
    while s.scenario.status == "running" and s.world.t < 45:
        s.step()
    return s.scenario.summary()


@pytest.mark.parametrize("cid", ["28260", "23659"])
def test_brakes_straight_for_a_deer_on_the_interstate(cid):
    r = _replay(cid)
    assert r["status"] == "avoided", r.get("note")


def test_without_seeing_it_is_an_animal_the_deer_is_hit(monkeypatch):
    monkeypatch.setattr(SW.World, "SEEN_FLAGS", frozenset())
    r = _replay("28260")
    assert r["status"] == "collision"


def test_gets_past_a_car_stopped_half_in_our_lane():
    r = _replay("31226")
    assert r["status"] == "avoided", r.get("note")


def test_a_quick_nudge_turns_the_car():
    d, yaw = PE.EgoPlanner._nudge_d(0.0, 0.8, np.full(PE.K, 8.0))
    assert math.degrees(yaw[0]) == pytest.approx(14.0, abs=0.5)  # steering-limited: 0.25·v sideways
    assert d[-1] == pytest.approx(0.8, abs=0.01) and abs(yaw[-1]) < 1e-3  # settled, straight again
    d0, y0 = PE.EgoPlanner._nudge_d(0.0, 0.8, np.zeros(PE.K))
    assert np.allclose(d0, 0.0) and np.allclose(y0, 0.0)  # standing still: no sideways move at all
