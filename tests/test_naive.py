"""The human baseline has to be a fair opponent: it looks round, changes lanes, swerves, and only its reaction time is human."""
import random

from harness.session import Session
from sim.scenarios import sample_params


def _run(sid, seed, driver):
    s = Session(scenario=sid, driver=driver, seed=seed, params=sample_params(sid, random.Random(seed * 7919 + sum(map(ord, sid)))))
    while s.scenario.status == "running" and s.world.t < 45.0:
        s.step()
    return s


def _crashes(sid, driver, n=6):
    return sum(_run(sid, 700 + k, driver).scenario.status == "collision" for k in range(n))


def test_it_steers_round_what_it_cannot_stop_for():
    sids = ("cut_in_close", "sideswipe_drift", "lead_stopped_highway")
    old, new = (sum(_crashes(q, d) for q in sids) for d in ("lanekeeper", "naive"))
    assert new <= old


def test_it_changes_lanes_and_signals_in_ordinary_traffic():
    s = Session("highway", "extreme", 15, driver="naive")
    signalled = 0
    for _ in range(3000):
        was = s.world.ego.in_lane_change
        s.step()
        e = s.world.ego
        if e.in_lane_change and not was:
            signalled += e.blinker == e.lc_dir
    assert s.naive.changes >= 1 and signalled == s.naive.changes


def test_it_reacts_no_faster_than_a_person():
    s = _run("lead_hard_brake", 703, "naive")
    r = s.scenario.summary()["reaction_s"]
    assert r is None or r >= 1.0
