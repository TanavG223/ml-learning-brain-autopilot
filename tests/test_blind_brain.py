"""The brain is blind to the simulation: it drives on what four cameras can see and nothing else.

The brain does not share code or objects with the simulator at all (tests/test_separation.py): it gets
plain sensor frames. Three more walls, each tested here:
  1. while the sensor frame is made, asking a signal controller anything raises (sim.world.Peeked);
  2. the brain's code may only touch a short list of things on its own world picture;
  3. scramble everything hidden (routes, tempers, scripts, what people are about to do, how long every
     light still has to run) and it must decide exactly the same.
"""
import ast
import copy
from pathlib import Path

import pytest

from harness.session import Session
from sim import bus
from sim.world import Peeked

ROOT = Path(__file__).resolve().parents[1]

# what a car really has: its own state, the map it carries, the clock, what the cameras are tracking
# (perceived_view swaps the lists and arrays for observations), its own sensors, and the event log
ALLOWED = {"map", "t", "ego", "event", "cues", "ego_abs", "slip_measurement", "hist", "learned", "lamps",
           "vehicles", "peds", "actors", "objs", "_occ", "lane_leader", "lane_follower",
           "A_x", "A_y", "A_h", "A_v", "A_l", "A_w", "A_ped", "A_id", "A_vx", "A_vy", "A_lv", "A_z",
           "path_ahead", "corridor_obstacle", "left_conflicts", "conflicts", "oncoming_eta", "cross_eta",
           "elev", "deck_z", "elevated", "_multilevel"}


def test_brain_code_only_touches_what_a_car_has():
    seen = {}
    for f in sorted((ROOT / "planner").glob("*.py")):
        for n in ast.walk(ast.parse(f.read_text())):
            name = None
            if isinstance(n, ast.Attribute):
                b = n.value
                if (isinstance(b, ast.Name) and b.id in ("w", "world")) or \
                        (isinstance(b, ast.Attribute) and b.attr in ("w", "world")):
                    name = n.attr
                if n.attr in ("signals", "signal_color", "time_left", "time_to_change", "phase_at", "lamp", "scenario"):
                    name = n.attr
            elif isinstance(n, ast.Call) and getattr(n.func, "id", "") == "getattr" and len(n.args) > 1 \
                    and getattr(n.args[0], "id", "") in ("w", "world") and isinstance(n.args[1], ast.Constant):
                name = n.args[1].value
            if name is not None:
                seen.setdefault(name, f"{f.name}:{n.lineno}")
    bad = {k: v for k, v in seen.items() if k not in ALLOWED}
    assert not bad, f"the brain reaches into the simulation: {bad}"


def test_signals_are_sealed_while_planning():
    s = Session("city", "normal", 3)
    w = s.world
    conn = next(ln for ln in w.map.lanes.values() if ln.signal is not None)
    with w.perceived_view(None):
        with pytest.raises(Peeked):
            w.signal_color(conn)
        with pytest.raises(Peeked):
            w.map.signals[conn.signal]
        with w.perceived_view(None):
            pass
        with pytest.raises(Peeked):
            w.map.signals.get(conn.signal)
    assert w.signal_color(conn) in ("G", "Y", "R", "FY")


def _state(o):
    names = list(getattr(o, "__dict__", ())) + [k for c in type(o).__mro__ for k in getattr(c, "__slots__", ())]
    return {k: getattr(o, k) for k in names if k not in ("__dict__", "__weakref__") and hasattr(o, k)}


def _restore(o, d):
    for k, v in d.items():
        setattr(o, k, v)


def _scramble(w):
    """Change everything the cameras cannot see. Returns a function that puts it back."""
    saved = []
    for v in w.vehicles.values():
        if v is w.ego:
            continue
        saved.append((v, _state(v)))
        v.route = []
        v.v0, v.T, v.amax, v.politeness = v.v0 * 3 + 5, 0.1, 9.0, -1.0
        v.runner, v.cutin, v.target_exit, v.brake_until = "reckless", True, 1, w.t + 9.0
        v.react, v.seen_lead, v.yield_for, v.signal_habit, v.scripted = 3.0, None, w.ego.id, 0.0, True
        v.pending_lc = ("left", w.t, 3.0, w.t + 9.0)
    for p in w.peds.values():
        saved.append((p, _state(p)))
        for k, x in (("late", True), ("reckless", True), ("waypoints", []), ("jaywalk_p", 1.0), ("legs_left", 99)):
            if hasattr(p, k):
                setattr(p, k, x)
    plans = []
    for sg in w.map.signals.values():  # same lamps lit right now — but every one of them due to change later
        plans.append((sg, sg.phases, sg.cycle, sg.offset))
        name, elapsed, _ = sg.phase_at(w.t)
        durs, acc, out = list(sg.phases), 0.0, []
        tc = (w.t + sg.offset) % sg.cycle
        for nm, d in durs:
            out.append((nm, d + 30.0) if acc <= tc < acc + d else (nm, d))
            acc += d
        sg.phases = tuple(out)
        sg.cycle = sum(d for _, d in out)
        sg.offset = tc - w.t % sg.cycle
        assert sg.phase_at(w.t)[0] == name and abs(sg.phase_at(w.t)[1] - elapsed) < 1e-6

    def back():
        for o, d in saved:
            _restore(o, d)
        for sg, ph, cy, of in plans:
            sg.phases, sg.cycle, sg.offset = ph, cy, of
    return back


def _decide(s, ids):
    """What the brain would do now, given the sensor frame the car would send it — on a copy of the brain,
    without changing anything in the simulation."""
    w = s.world
    real = s.brain._b
    trial = copy.deepcopy(real, {id(real.map): real.map})
    trk, ev = copy.deepcopy(w._trk), list(w.events)
    with w.perceived_view(ids):
        frame = bus.sense(w, ids)
    out = trial.tick({"frame": frame, "dest": s._dest_data(), "profile": s.profile, "speed_offset": s.speed_offset,
                      "manual_throttle": None, "lc_request": None})
    w._trk = trk
    w.events[:] = ev
    c = out["control"]
    return (round(c["a_cmd"], 9), out["plan"]["reason"], c["blinker"], tuple(map(tuple, out["commands"])),
            out["plan"].get("min_ttc"))


def _light_matters(s):
    """We are driving up to a light that is about to change: the moment knowing its timing would pay."""
    w, own = s.world, s.planner._own_sig
    if own is None or w.ego.lane.signal is not None or w.ego.v < 2.0:
        return False
    return w.ego.lane.length - w.ego.s < 70.0 and w.map.signals[own[0].signal].time_left(own[0].phase, w.t) < 5.0


SIM = {}  # (for the cheat below only: a brain that could see the simulation)


def _compare(map_name, stress, seed, ticks):
    """Drive; again and again ask the brain twice — as things are, and with everything hidden scrambled."""
    s = Session(map_name, stress, seed)
    SIM["world"] = s.world
    w = s.world
    differ, n, at_lights = [], 0, 0
    for k in range(ticks):
        s.step()
        if k < 100 or s.route is None:
            continue
        hot = k % 4 == 0 and _light_matters(s)
        if not hot and k % 75:
            continue
        ids = s.rig.update(w)
        a = _decide(s, ids)
        back = _scramble(w)
        try:
            b = _decide(s, ids)
        finally:
            back()
        if a != b:
            differ.append((round(w.t, 2), a, b))
        n += 1
        at_lights += hot
    return differ, n, at_lights


CITY = ("city", "normal", 3, 2400)


@pytest.mark.parametrize("drive", [CITY, ("city", "extreme", 5, 1500), ("highway", "extreme", 2, 1200)])
def test_hidden_facts_do_not_change_what_it_does(drive):
    differ, n, at_lights = _compare(*drive)
    assert not differ, differ[:3]
    assert n > 12
    if drive is CITY:
        assert at_lights >= 8  # it did drive up to lights that were about to change


def test_a_brain_that_knows_the_countdown_is_caught(monkeypatch):
    """The test above has teeth: the same brain, told when the light will change, decides differently."""
    from planner.ego import EgoPlanner

    real = EgoPlanner._light

    def cheat(self, conn):
        sim = SIM["world"]  # a back door into the simulator — exactly what the brain must never have
        if conn.signal is None:
            return real(self, conn)
        sg, t = (sim._sealed or sim.map.signals)[conn.signal], self.world.t
        col = sg.color(conn.phase, t)
        return ("Y" if col == "G" and sg.time_left(conn.phase, t) < 4.0 else col), 0.0

    monkeypatch.setattr(EgoPlanner, "_light", cheat)
    differ, _, _ = _compare(*CITY)
    assert differ
