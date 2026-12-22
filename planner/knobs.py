"""The numbers the brain may tune from its own mistakes: what they are, and how far each may move.

These are matters of judgement — how early to make room, how much of it, how long to wait before going round
something — where a driver gets better with experience. The hard parts of being safe (collision checks,
braking physics, red lights, giving way, how far over the limit) are not in this list on purpose: no amount
of practice may trade those away.

`learn/practice.py` drives the brain's past mistakes again with other values, and writes the ones that hold up
on roads it had not practised on to planner/tuned.json. They are read when a drive starts."""
from __future__ import annotations

import json
import os
from pathlib import Path

FILE = Path(__file__).with_name("tuned.json")

# name -> (module, class, attribute, lowest, highest)
KNOBS = {
    "dodge.lead_s": ("planner.dodge", "Dodge", "LEAD_S", 4.0, 10.0),        # how early to make room for someone coming at us
    "dodge.room": ("planner.dodge", "Dodge", "ROOM", 0.25, 0.9),            # how much
    "ego.wary": ("planner.ego", "EgoPlanner", "WARY", 0.8, 3.0),            # ... passing beside someone on the wrong side
    "dodge.edge": ("planner.dodge", "Dodge", "EDGE", 1.0, 2.2),             # how far onto the verge for it
    "around.watch_s": ("planner.around", "GoAround", "WATCH_S", 2.0, 6.0),  # how long to watch something standing there
    "around.queue_s": ("planner.around", "GoAround", "QUEUE_S", 8.0, 25.0),
    "around.keep_back": ("planner.around", "GoAround", "KEEP_BACK", 6.0, 12.0),
    "around.clear": ("planner.around", "GoAround", "CLEAR", 0.45, 1.0),
    "around.v_pass": ("planner.around", "GoAround", "V_PASS", 4.0, 9.0),
    "around.margin_s": ("planner.around", "GoAround", "MARGIN_S", 1.2, 3.0),
    "ego.room_side": ("planner.ego", "EgoPlanner", "ROOM_SIDE", 0.9, 1.8),  # beside people and bikes in our lane
    "ego.gap_offer_s": ("planner.ego", "EgoPlanner", "GAP_OFFER_S", 3.0, 7.0),  # stopped for someone who may move
}
_first: dict = {}


def _cls(name):
    import importlib
    mod, cls, attr, lo, hi = KNOBS[name]
    return getattr(importlib.import_module(mod), cls), attr, lo, hi


def current() -> dict:
    return {k: float(getattr(*_cls(k)[:2])) for k in KNOBS}


def apply(values: dict) -> None:
    """Set these (kept within their range); everything not named goes back to its built-in value."""
    for k in KNOBS:
        c, attr, lo, hi = _cls(k)
        _first.setdefault(k, float(getattr(c, attr)))
        v = values.get(k)
        ok = isinstance(v, (int, float)) and v == v
        setattr(c, attr, min(max(float(v), lo), hi) if ok else _first[k])


def load() -> dict:
    """What practice has settled on (FSD_KNOBS: values to try instead, for practice itself)."""
    try:
        env = os.environ.get("FSD_KNOBS")
        values = json.loads(env) if env is not None else json.loads(FILE.read_text())["values"] if FILE.exists() else {}
    except (ValueError, KeyError, TypeError, OSError):
        values = {}           # an unreadable file must not stop the car from driving
    apply(values if isinstance(values, dict) else {})
    return values
