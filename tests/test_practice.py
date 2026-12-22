"""Learning from its own mistakes: what may be tuned, within what limits, and what counts as better."""
import json

import pytest

from learn import practice
from planner import knobs


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    monkeypatch.delenv("FSD_KNOBS", raising=False)
    yield
    monkeypatch.delenv("FSD_KNOBS", raising=False)
    knobs.load()


def test_values_stay_within_their_range_and_go_back(monkeypatch, tmp_path):
    monkeypatch.setattr(knobs, "FILE", tmp_path / "none.json")
    knobs.load()
    first = knobs.current()
    knobs.apply({"dodge.room": 99.0, "around.clear": -5.0, "ego.room_side": "x", "no.such": 1.0})
    now = knobs.current()
    assert now["dodge.room"] == knobs.KNOBS["dodge.room"][4]
    assert now["around.clear"] == knobs.KNOBS["around.clear"][3]
    assert now["ego.room_side"] == first["ego.room_side"]
    knobs.apply({})
    assert knobs.current() == first
    assert all(knobs.KNOBS[k][3] <= v <= knobs.KNOBS[k][4] for k, v in first.items())


def test_a_broken_file_does_not_stop_the_car(monkeypatch, tmp_path):
    f = tmp_path / "t.json"
    monkeypatch.setattr(knobs, "FILE", f)
    for text in ("{", "[]", '{"values": 3}'):
        f.write_text(text)
        knobs.load()


def _r(**kw):
    return {"ego_collision_rows": [], "missed_turns": 0, "violations": {}, "incidents": {}, "longest_stop": [10.0, 0, ""],
            "ego_km": 1.0, "t": 100.0, **kw}


def test_what_counts_as_worse():
    c = practice.cost
    good = c(_r())
    assert c(_r(ego_collision_rows=[{"category": "at_fault"}])) > c(_r(ego_collision_rows=[{"category": "rear_ended"}])) > good
    assert c(_r(missed_turns=1)) > good and c(_r(violations={"signal": 1})) > good
    assert c(_r(ego_km=0.0, longest_stop=[100.0, 0, ""])) > good      # standing still is not the safe answer


def test_exam_worlds_are_never_practised_on(monkeypatch, tmp_path):
    from sim.maps.worldgen import HOLDOUT
    (tmp_path / "runs").mkdir()
    rows = []
    for sd in (HOLDOUT + 5, 7_600_000, 4242):
        rows.append({"label": f"osm:world_{sd}:normal:1", "kind": "crash", "t": 50.0})
    live = tmp_path / "runs" / "live_incidents.jsonl"
    live.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(practice, "ROOT", tmp_path)
    monkeypatch.setattr(practice, "LIVE", live)
    got = practice.collect()
    assert [c["map"] for c in got] == ["osm:world_4242"]
    assert practice.FRESH_TO <= practice.EXAM_SEED0 < HOLDOUT
