"""The 2nd brain: notes are versioned, contradicted beliefs are overridden (old kept), thoughts recorded."""
import os
import tempfile

import pytest


@pytest.fixture()
def fresh(monkeypatch):
    d = tempfile.mkdtemp(prefix="b2_")
    monkeypatch.setenv("FSD_BRAIN2_DB", os.path.join(d, "t.sqlite"))
    monkeypatch.setenv("FSD_BRAIN2_WRITE", "1")
    monkeypatch.setenv("FSD_BRAIN2_READ", "1")
    monkeypatch.delenv("FSD_BRAIN2_SNAPSHOT", raising=False)
    from brain2 import beliefs
    beliefs.reset_snapshot()
    yield
    beliefs.reset_snapshot()


def test_revisions_and_links(fresh):
    from brain2.store import store
    s = store()
    s.upsert("a", "lesson", "A", "one")
    s.upsert("a", "lesson", "A", "two", confidence=0.5)
    s.upsert("b", "crash", "B")
    s.link("b", "a", "taught")
    n = s.note("a")
    assert n["body"] == "two" and len(n["revisions"]) == 2
    assert n["links"][0]["id"] == "b" and n["links"][0]["dir"] == "in"


def test_belief_overridden_when_evidence_contradicts(fresh):
    from brain2 import beliefs
    from brain2.store import store
    beliefs.refresh()
    for i in range(80):  # signals turn out to be honest only ~half the time
        beliefs.observe("blinker_then_lc", i % 2 == 0)
    beliefs.flush()
    ch = beliefs.refresh()
    assert any("blinker_then_lc" in c for c in ch)
    s = store()
    assert s.get("belief:blinker_then_lc:v0")["status"] == "superseded"
    v1 = s.get("belief:blinker_then_lc:v1")
    assert v1["status"] == "active" and 0.4 < v1["data"]["stated"] < 0.65
    beliefs.reset_snapshot()
    assert abs(beliefs.value("blinker_then_lc") - v1["data"]["stated"]) < 0.05
    # consistent evidence does not create yet another version
    for i in range(20):
        beliefs.observe("blinker_then_lc", i % 2 == 0)
    beliefs.flush()
    assert not any("blinker_then_lc" in c for c in beliefs.refresh())


def test_journal_records_thoughts_and_crashes(fresh):
    from brain2.journal import Journal
    from brain2.store import store
    from harness.session import Session
    s = Session("highway", "extreme", 3)
    s.journal = Journal("test")
    for _ in range(1200):
        s.step()
    s.plan = dict(s.plan, reason="EMERGENCY — BRAKING — collision risk with car #1 in 0.4s")
    s.journal.on_plan(s)
    s.world.t += 5.0
    s.plan = dict(s.plan, reason="cruising")
    s.journal.on_plan(s)
    g = store().graph()
    assert g["stats"]["by_kind"].get("concept", 0) >= 1
    assert g["stats"]["by_kind"].get("thought", 0) >= 1
