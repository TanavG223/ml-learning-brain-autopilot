"""Per-state traffic-law packs (50 states + DC).

Each jurisdiction lives in ``laws/states/<XX>.json``. Every value is either sourced (statute
section and URL in ``sources``) or ``null``; per-field ``confidence`` records how well a value is
verified ("high" = read in the statute, "medium" = from a secondary aggregate such as
NCSL/IIHS/GHSA/AAA, "low" = partial or conflicting sources). Accessors never invent a value: when a
field is ``null`` they return ``None`` (or the documented US-generic fallback, as named).

    >>> from laws.state_rules import load_state, list_states
    >>> ca = load_state("CA")
    >>> ca.right_on_red_allowed(), ca.bike_pass_min_m()
    (True, 0.9144)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

STATES_DIR = Path(__file__).with_name("states")
MPH = 0.44704
FT = 0.3048

# US-generic fallbacks used by the monitor when a state leaves a field null (these are the
# Phase 0 values, so a null field never changes behaviour versus the generic ruleset).
GENERIC_BIKE_PASS_M = 0.91
GENERIC_CROSSWALK_RADIUS_M = 5.0

ROAD_CLASSES = ("residential", "business_district", "rural_undivided_highway",
                "interstate_rural", "interstate_urban", "school_zone")
_ROAD_ALIASES = {
    "residential": "residential", "urban": "residential", "urban_district": "residential",
    "city": "residential",
    "business": "business_district", "business_district": "business_district",
    "rural": "rural_undivided_highway", "rural_highway": "rural_undivided_highway",
    "rural_undivided_highway": "rural_undivided_highway", "two_lane": "rural_undivided_highway",
    "interstate": "interstate_rural", "interstate_rural": "interstate_rural",
    "freeway": "interstate_urban", "highway": "interstate_urban", "interstate_urban": "interstate_urban",
    "school": "school_zone", "school_zone": "school_zone",
}
CONFIDENCE_LEVELS = ("high", "medium", "low")


@dataclass(frozen=True)
class StateRules:
    code: str
    name: str
    data: dict = field(repr=False, compare=False)

    # ------------------------------------------------------------------ meta
    @property
    def code_name(self) -> str | None:
        return self.data.get("code_name")

    @property
    def sources(self) -> list[dict]:
        return self.data.get("sources", [])

    @property
    def quirks(self) -> list[str]:
        return self.data.get("quirks", [])

    def confidence(self, fld: str) -> str | None:
        return self.data.get("confidence", {}).get(fld)

    def cite(self, fld: str) -> str | None:
        """First statute citation recorded for ``fld`` (e.g. "right_on_red")."""
        for s in self.sources:
            if s.get("field") == fld and s.get("cite"):
                return s["cite"]
        return None

    @property
    def ruleset_label(self) -> str:
        """Human label for HUDs, e.g. 'California — California Vehicle Code (RTOR: CVC §21453(b) …)'."""
        code = self.code_name or f"{self.name} traffic code"
        cites = [c for c in (self.cite("right_on_red"), self.cite("bicycle_passing"),
                             self.cite("crosswalk")) if c]
        tail = f" ({' · '.join(cites)} …)" if cites else ""
        return f"{self.name}: {code}{tail}"

    # ---------------------------------------------------------- turns/signals
    def right_on_red_allowed(self) -> bool | None:
        return self.data["right_on_red"].get("allowed")

    def right_on_red_requires_stop(self) -> bool | None:
        return self.data["right_on_red"].get("after_stop")

    def right_on_red_exceptions(self) -> list[str]:
        return self.data["right_on_red"].get("exceptions") or []

    def left_on_red_one_way_allowed(self) -> bool | None:
        return self.data["left_on_red_one_way_to_one_way"].get("allowed")

    def yellow_rule(self) -> str | None:
        """'permissive' (may be in the intersection on red if entered on yellow) or 'restrictive'."""
        return self.data["yellow"].get("permissive_or_restrictive")

    # ------------------------------------------------------------------ speed
    def default_limit_mph(self, road_class: str) -> float | None:
        key = _ROAD_ALIASES.get(road_class)
        if key is None:
            raise KeyError(f"unknown road class {road_class!r}; use one of {ROAD_CLASSES}")
        return self.data["default_speed_limits_mph"].get(key)

    def default_limit_mps(self, road_class: str) -> float | None:
        mph = self.default_limit_mph(road_class)
        return None if mph is None else mph * MPH

    @property
    def basic_speed_law(self) -> bool | None:
        return self.data.get("basic_speed_law")

    @property
    def following_rule(self) -> str | None:
        return self.data["following_distance"].get("rule")

    # ------------------------------------------------------- vulnerable users
    def crosswalk_mode(self) -> str | None:
        """'stop' or 'yield' toward pedestrians in a crosswalk."""
        return self.data["crosswalk"].get("yield_or_stop")

    def crosswalk_lane_rule(self) -> str | None:
        return self.data["crosswalk"].get("lane_rule")

    def crosswalk_conflict_radius_m(self, lane_width: float = 3.5) -> float:
        """How far (m) from the ego a pedestrian on the same crosswalk still obliges it to yield/stop.

        Maps the statute's lane rule onto geometry the monitor can see: "half of the roadway"
        ≈ our half plus the first lane of the other half; "entire roadway"/"any part" ≈ the whole
        crossing; unknown → the US-generic 5 m radius.
        """
        rule = (self.crosswalk_lane_rule() or "").lower()
        if any(k in rule for k in ("entire", "any part", "any portion", "whole")):
            return max(4.0 * lane_width, 12.0)
        if "half" in rule or "within one lane" in rule:
            return max(1.5 * lane_width, GENERIC_CROSSWALK_RADIUS_M)
        if "adjacent" in rule:
            return max(1.5 * lane_width, GENERIC_CROSSWALK_RADIUS_M)
        return GENERIC_CROSSWALK_RADIUS_M

    def bike_pass_min_ft(self) -> float | None:
        return self.data["bicycle_passing"].get("min_ft")

    def bike_pass_min_m(self) -> float | None:
        ft = self.bike_pass_min_ft()
        return None if ft is None else round(ft * FT, 4)

    def may_cross_double_yellow_for_bike(self) -> bool | None:
        return self.data["bicycle_passing"].get("may_cross_double_yellow_to_pass")

    def school_bus_stop_divided(self) -> bool | None:
        return self.data["school_bus"].get("stop_both_directions_divided_highway")

    # ------------------------------------------------------------ lane usage
    def keep_right_rule(self) -> str | None:
        """'required', 'slower traffic keep right', or None."""
        return self.data["keep_right_except_to_pass"].get("rule")

    def left_lane_camping_ticketable(self) -> bool | None:
        return self.data["keep_right_except_to_pass"].get("left_lane_camping_ticketable")

    def move_over_applies_to(self) -> list[str]:
        return self.data["move_over"].get("applies_to") or []

    def move_over_slow_down(self):
        return self.data["move_over"].get("slow_down_mph_below_limit")

    # ------------------------------------------------------------------ misc
    @property
    def handheld_phone_ban(self) -> bool | None:
        return self.data.get("handheld_phone_ban")

    @property
    def texting_ban(self) -> bool | None:
        return self.data.get("texting_ban")

    @property
    def u_turn_rule(self) -> str | None:
        return self.data["u_turn"].get("rule")

    @property
    def headlights_with_wipers(self) -> bool | None:
        return self.data["headlights"].get("wipers_on_rule")


# --------------------------------------------------------------------------- schema
# Minimal structural schema: key -> type spec. A spec is a type, a tuple of allowed types,
# a dict (nested object), ("list", item_spec) or ("enum", {values}). None in a tuple = nullable.
_B = (bool, type(None))
_S = (str, type(None))
_N = (int, float, type(None))
SCHEMA = {
    "state": str,
    "name": str,
    "code_name": _S,
    "sources": ("list", {"field": str, "cite": _S, "url": _S}),
    "right_on_red": {"allowed": _B, "after_stop": _B, "exceptions": ("list", str)},
    "left_on_red_one_way_to_one_way": {"allowed": _B, "notes": _S},
    "yellow": {"permissive_or_restrictive": ("enum", {"permissive", "restrictive", None}), "notes": _S},
    "default_speed_limits_mph": {k: _N for k in ROAD_CLASSES} | {"notes": _S},
    "speeding_tolerance": type(None),
    "basic_speed_law": _B,
    "following_distance": {"rule": _S},
    "crosswalk": {"yield_or_stop": ("enum", {"stop", "yield", None}), "lane_rule": _S,
                  "unmarked_crosswalks_exist": _B},
    "bicycle_passing": {"min_ft": _N, "may_cross_double_yellow_to_pass": _B, "notes": _S},
    "move_over": {"applies_to": ("list", str), "slow_down_mph_below_limit": (int, float, str, type(None))},
    "school_bus": {"stop_both_directions_divided_highway": _B, "notes": _S},
    "handheld_phone_ban": _B,
    "texting_ban": _B,
    "keep_right_except_to_pass": {"rule": ("enum", {"required", "slower traffic keep right", None}),
                                  "left_lane_camping_ticketable": _B},
    "u_turn": {"rule": _S},
    "headlights": {"wipers_on_rule": _B},
    "quirks": ("list", str),
    "confidence": ("map", ("enum", set(CONFIDENCE_LEVELS))),
}
_OPTIONAL = {"code_name", "notes"}


def _check(value, spec, path: str, errors: list[str]):
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            errors.append(f"{path}: expected object, got {type(value).__name__}")
            return
        for k, sub in spec.items():
            if k not in value:
                if k not in _OPTIONAL:
                    errors.append(f"{path}.{k}: missing")
                continue
            _check(value[k], sub, f"{path}.{k}", errors)
        for k in value:
            if k == "notes" and path.count(".") == 1:  # any rule object may carry free-text notes
                if not isinstance(value[k], (str, type(None))):
                    errors.append(f"{path}.notes: expected str or null")
            elif k not in spec:
                errors.append(f"{path}.{k}: unexpected key")
    elif isinstance(spec, tuple) and spec and spec[0] in ("list", "map", "enum"):
        kind, sub = spec
        if kind == "enum":
            if value not in sub:
                errors.append(f"{path}: {value!r} not in {sorted(map(str, sub))}")
        elif kind == "list":
            if not isinstance(value, list):
                errors.append(f"{path}: expected list")
                return
            for i, item in enumerate(value):
                _check(item, sub, f"{path}[{i}]", errors)
        else:  # map
            if not isinstance(value, dict):
                errors.append(f"{path}: expected object")
                return
            for k, item in value.items():
                _check(item, sub, f"{path}.{k}", errors)
    else:
        types = spec if isinstance(spec, tuple) else (spec,)
        # bool is an int subclass: don't let True pass as a number
        if isinstance(value, bool) and bool not in types:
            errors.append(f"{path}: expected {types}, got bool")
        elif not isinstance(value, types):
            errors.append(f"{path}: expected {[t.__name__ for t in types]}, got {type(value).__name__}")


def validate(data: dict) -> list[str]:
    """Return a list of schema errors (empty = valid)."""
    errors: list[str] = []
    _check(data, SCHEMA, data.get("state", "?"), errors)
    if not errors:
        if not data["sources"]:
            errors.append(f"{data['state']}: no sources")
        for s in data["sources"]:
            if not (s.get("url") or "").startswith("http"):
                errors.append(f"{data['state']}: source {s.get('cite')!r} has no URL")
    return errors


# --------------------------------------------------------------------------- loading
def list_states() -> list[str]:
    return sorted(p.stem for p in STATES_DIR.glob("*.json"))


@lru_cache(maxsize=None)
def load_state(code: str) -> StateRules:
    code = code.upper()
    path = STATES_DIR / f"{code}.json"
    if not path.exists():
        raise KeyError(f"no law pack for {code!r}; available: {', '.join(list_states())}")
    data = json.loads(path.read_text())
    errs = validate(data)
    if errs:
        raise ValueError(f"{path.name} failed schema validation: " + "; ".join(errs[:5]))
    return StateRules(code=code, name=data["name"], data=data)
