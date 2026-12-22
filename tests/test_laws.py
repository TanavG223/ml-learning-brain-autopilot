import json

import pytest

from laws.engine import LawMonitor
from laws.state_rules import (CONFIDENCE_LEVELS, GENERIC_CROSSWALK_RADIUS_M, ROAD_CLASSES, STATES_DIR,
                              list_states, load_state, validate)

ALL = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS",
    "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC",
    "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
}
# the 10 most populous states + the real-map locations: every key rule must carry a statute cite
PRIORITY = ["CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI", "MA", "AZ", "DC"]


def test_all_51_jurisdictions_present():
    assert set(list_states()) == ALL


@pytest.mark.parametrize("code", sorted(ALL))
def test_state_file_validates(code):
    data = json.loads((STATES_DIR / f"{code}.json").read_text())
    assert validate(data) == []
    assert data["state"] == code
    assert data["speeding_tolerance"] is None  # never invented
    for fld, lvl in data["confidence"].items():
        assert lvl in CONFIDENCE_LEVELS
        assert fld in data, f"confidence for unknown field {fld}"
    r = load_state(code)
    for rc in ROAD_CLASSES:
        v = r.default_limit_mps(rc)
        assert v is None or 4.0 < v < 40.0
    ft = r.bike_pass_min_ft()
    assert ft is None or 2 <= ft <= 6  # NC: 2 ft general overtaking clearance (§20-149(a))


def test_validator_catches_errors():
    good = json.loads((STATES_DIR / "CA.json").read_text())
    bad = json.loads(json.dumps(good))
    bad["crosswalk"]["yield_or_stop"] = "maybe"
    del bad["texting_ban"]
    bad["bicycle_passing"]["min_ft"] = True
    errs = validate(bad)
    assert any("yield_or_stop" in e for e in errs)
    assert any("texting_ban" in e for e in errs)
    assert any("min_ft" in e for e in errs)
    bad2 = json.loads(json.dumps(good))
    bad2["sources"] = [{"field": "x", "cite": "y", "url": None}]
    assert validate(bad2)


@pytest.mark.parametrize("code", PRIORITY)
def test_priority_states_cite_statutes(code):
    r = load_state(code)
    cited = {s["field"] for s in r.sources if s.get("cite")}
    for fld in ("right_on_red", "default_speed_limits_mph", "crosswalk", "bicycle_passing"):
        assert fld in cited, f"{code}: no statute citation for {fld}"


def test_unknown_state_and_road_class():
    with pytest.raises(KeyError):
        load_state("ZZ")
    with pytest.raises(KeyError):
        load_state("CA").default_limit_mps("moon_base")


def test_california():
    ca = load_state("CA")
    assert ca.right_on_red_allowed() is True
    assert ca.bike_pass_min_ft() == 3
    assert ca.bike_pass_min_m() == pytest.approx(0.9144)
    assert ca.default_limit_mph("residential") == 25
    assert ca.default_limit_mph("rural") == 55
    assert ca.texting_ban and ca.handheld_phone_ban
    assert any("lane split" in q.lower() for q in ca.quirks)
    assert "CVC" in ca.ruleset_label or "California Vehicle Code" in ca.ruleset_label


def test_new_york():
    ny = load_state("NY")
    assert ny.right_on_red_allowed() is True
    assert any("new york city" in e.lower() for e in ny.right_on_red_exceptions())
    assert ny.default_limit_mph("rural") == 55
    assert ny.handheld_phone_ban is True


def test_texas():
    tx = load_state("TX")
    assert tx.right_on_red_allowed() is True
    assert tx.default_limit_mph("residential") == 30  # urban district, Transp. Code §545.352
    assert tx.handheld_phone_ban is False  # statewide texting ban only
    assert tx.texting_ban is True
    assert "20" in str(tx.move_over_slow_down())


def test_florida():
    fl = load_state("FL")
    assert fl.right_on_red_allowed() is True
    assert fl.bike_pass_min_ft() == 3
    assert fl.keep_right_rule() is not None
    assert "20" in str(fl.move_over_slow_down())


def test_crosswalk_radius_follows_lane_rule():
    ca = load_state("CA")
    assert ca.crosswalk_conflict_radius_m(3.5) >= GENERIC_CROSSWALK_RADIUS_M


def _run(state, ticks=200):
    from harness.session import Session

    s = Session("city", "normal", 1)
    s.laws = LawMonitor(s.world, state=state)
    for _ in range(ticks):
        s.step()
    return s


@pytest.mark.parametrize("state", ["CA", "NY", "TX", "FL"])
def test_monitor_with_state_runs_headless(state):
    s = _run(state)
    laws = s.laws
    assert laws.state == state
    assert laws.ruleset.startswith(load_state(state).name)
    names = [c["name"] for c in laws.checks]
    assert any(n.startswith("Cyclist clearance") for n in names)
    assert any(n.startswith("Keep right") for n in names)
    assert all(isinstance(v["rule"], str) for v in laws.violations)
    st = s.state_json()
    assert st["law"]["ruleset"] == laws.ruleset


def test_monitor_default_is_unchanged():
    s = _run(None, ticks=60)
    assert s.laws.state is None
    assert s.laws.ruleset.startswith("US-generic")
    names = [c["name"] for c in s.laws.checks]
    assert names == ["Traffic signal", "Speed limit", "Pedestrian yield", "Cyclist clearance (3 ft)",
                     "Following distance", "Lane discipline"]


def test_state_bike_distance_used_by_monitor():
    from harness.session import Session

    s = Session("city", "normal", 1)
    pa = LawMonitor(s.world, state="PA")
    ca = LawMonitor(s.world, state="CA")
    assert ca._bike_min_m == pytest.approx(0.9144)
    assert pa._bike_min_m == pytest.approx(load_state("PA").bike_pass_min_m())
    assert pa._bike_min_m > ca._bike_min_m  # PA is 4 ft


def test_right_on_red_credit_requires_state_and_full_stop():
    from types import SimpleNamespace as NS

    from harness.session import Session

    s = Session("city", "normal", 1)
    prev = NS(length=60.0)
    right = NS(movement="right")
    straight = NS(movement="straight")
    ca = LawMonitor(s.world, state="CA")
    ca._stop_s = 55.0  # stopped 5 m before the line
    assert ca._legal_turn_on_red(right, prev)
    assert not ca._legal_turn_on_red(straight, prev)
    ca._stop_s = None  # rolled through
    assert not ca._legal_turn_on_red(right, prev)
    ca._stop_s = 20.0  # stopped, but far back from the line
    assert not ca._legal_turn_on_red(right, prev)


def test_keep_right_check_on_highway():
    from harness.session import Session

    s = Session("highway", "off", 3)
    s.laws = LawMonitor(s.world, state="IL")
    for _ in range(100):
        s.step()
    kr = [c for c in s.laws.checks if c["name"].startswith("Keep right")]
    assert kr and kr[0]["name"] == "Keep right (required)"
