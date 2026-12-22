"""The statistics that say what the learned parts are worth, and that switching a part off really switches it off."""
import json
import os

import numpy as np
import pytest

from eval.ablation import METRICS, SWITCHES, compare, drives, interval, settings, verdict

CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints")
needs_models = pytest.mark.skipif(not all(os.path.exists(os.path.join(CKPT, f)) for f in ("predictor.npz", "surprise.npz")),
                                  reason="no trained checkpoints (not in git)")

K = {"FSD_BRAIN2_SNAPSHOT": '{"blinker_then_lc": 0.6}', "FSD_LEARNED_RISK": "1", "FSD_LEARNED_PREDICTOR": "1", "FSD_KNOBS": '{"dodge.room": 0.6}'}


def _fake(rng, shift=0.0, n=120):
    return [{m: rng.normal(5 + shift, 1) for m in METRICS} for _ in range(n)]


def test_interval_covers_the_truth_and_counts_blocks():
    rng = np.random.default_rng(0)
    hits = 0
    for k in range(60):  # blocks differ from each other: only an interval that knows about blocks covers 0
        B = np.repeat(np.arange(6), 20)
        D = rng.normal(0, 1, 6)[B] + rng.normal(0, 1, 120)
        _, lo, hi = interval(D, B, n=400, seed=k)
        hits += lo <= 0.0 <= hi
    assert hits >= 48


def test_same_results_are_no_difference_and_a_real_one_is_found():
    B = np.repeat(np.arange(5), 24)
    a, b = _fake(np.random.default_rng(1)), _fake(np.random.default_rng(2), shift=1.0)
    r = compare({"all": a, "same": a, "worse": b}, B)
    assert r["same"]["cost"]["diff_ci"] == [0.0, 0.0] and verdict(r["same"]["cost"]) == "no measurable difference"
    assert verdict(r["worse"]["cost"]) == "worse" and verdict(r["worse"]["km_h"], better_low=False) == "better"


def test_a_failed_drive_is_left_out_everywhere():
    B = np.repeat(np.arange(5), 24)
    a, b = _fake(np.random.default_rng(1)), _fake(np.random.default_rng(1))
    b[3] = None
    a[3] = {m: 1e9 for m in METRICS}
    assert compare({"all": a, "other": b}, B)["other"]["cost"]["diff"] == 0.0


def test_drives_are_exam_drives_and_paired():
    D = drives(5, 4, 1.0)
    assert len(D) == 20 and all(j[3] >= 500_000 for _, j in D) and D == drives(5, 4, 1.0)


@needs_models
def test_every_switch_switches_its_part(monkeypatch):
    from brain2 import beliefs
    from brain.driver import Brain
    from planner import knobs
    from planner.dodge import Dodge
    from sim import bus
    from sim.world import World
    hello = bus.hello(World("city", "normal", 3))
    S = settings(K)
    assert set(S["nothing learned"]) == set(SWITCHES)

    def look(name):
        for k, v in S[name].items():
            monkeypatch.setenv(k, v)
        beliefs.reset_snapshot()
        b = Brain(hello)
        return {"no beliefs": beliefs.value("blinker_then_lc") == beliefs.BELIEFS["blinker_then_lc"]["prior"],
                "no surprise model": not b.planner.agents.learned.ok,
                "no motion forecaster": b.world.learned is None, "no practice (tuned.json)": Dodge.ROOM != 0.6}
    try:
        on = look("everything on")
        assert not any(v for v in on.values()), on
        for name in list(S)[1:-1]:
            off = look(name)
            assert off[name] and sum(bool(v) for v in off.values()) == 1, (name, off)
        assert all(look("nothing learned").values())
    finally:
        monkeypatch.undo()
        beliefs.reset_snapshot()
        knobs.load()
