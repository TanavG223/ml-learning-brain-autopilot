"""Someone coming at us on the wrong side: away from them, never into the way they are going.

Each of these went wrong at some point in development: steered towards a wrong-way car in the *next* lane;
went left round one that was drifting over the line and steered back; swerved right in front of one that was
only turning left across us. The CISS ones are real crashes, replayed at their recorded speeds."""
import json
import random

import pytest

from eval.real_crashes import CASES, params_for
from eval.scenarios import _run, failed
from harness.session import Session
from sim.scenarios import sample_params


@pytest.mark.parametrize("sid,seed", [("wrong_way_city", 104), ("wrong_way_city", 108), ("wrong_way_exit_ramp", 101),
                                      ("ped_along_road", 108)])
def test_scripted(sid, seed):
    p = sample_params(sid, random.Random(seed * 7919 + sum(map(ord, sid))))
    s = Session(scenario=sid, driver="planner", seed=seed, params=p)
    while s.scenario.status == "running" and s.world.t < 45:
        s.step()
    assert not s.world.ego_collisions, s.world.ego_collisions[-1]


@pytest.mark.parametrize("sid,case,veh", [("head_on_crossover", "18470", 2), ("head_on_crossover", "31603", 2),
                                          ("left_turn_across_path", "30439", 2), ("left_turn_across_path", "17613", 2), ("wrong_way_city", "29267", 1)])
def test_real_crashes(sid, case, veh):
    c = next(c for c in json.loads(CASES.read_text()) if str(c["case"]) == case and c["sid"] == sid and int(c["veh"]) == veh)
    p = params_for(c, random.Random(int(c["case"]) * 10 + int(c["veh"])))
    r = _run((sid, int(c["case"]) % 100000, "planner", p))
    assert not failed(r), r["note"]
