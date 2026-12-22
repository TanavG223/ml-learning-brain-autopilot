"""The brain and the simulation are two separate things that share no code and no objects.

The brain's side of the car (brain/, planner/, nav/, safety/, the learned models, the camera path perception/, and
hardware/ and control/ for a real car) gets the map data once and a
sensor frame per planning tick — plain data — and answers with plain data: throttle / brake, lane-change
requests, turn signal, the lanes it means to take. The simulation (sim/, and its referee laws/) builds those
frames and applies the answers. harness/ is the plug that carries the messages between them.

Checked here:
  1. no brain file imports a simulator module, and no simulator file imports a brain module;
  2. the two never load a common module of this project at run time;
  3. the brain runs as its own OS process in which importing the simulator is impossible, and drives
     exactly as it does in-process (so nothing but the messages can be what it drives on);
  4. what crosses the wire is plain JSON data.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BRAIN_PKGS = ("brain", "planner", "nav", "safety", "perception", "hardware", "control")
BRAIN_FILES = ("learn/predictor.py", "learn/common.py", "learn/surprise.py", "brain2/beliefs.py", "brain2/store.py")
SIM_PKGS = ("sim", "laws")
SIM_SIDE = {"sim", "harness", "server", "eval", "laws"}
BRAIN_SIDE = {"brain", "planner", "nav", "safety", "brain2", "learn", "perception", "hardware", "control"}


def _imports(path: Path):
    """Top-level project packages a file imports (absolute imports; relative ones stay in their package)."""
    out = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.add(n.module.split(".")[0])
    return out


def _files(pkgs, extra=()):
    fs = [f for p in pkgs for f in sorted((ROOT / p).rglob("*.py"))]
    return fs + [ROOT / e for e in extra]


def test_brain_code_imports_nothing_from_the_simulator():
    bad = {str(f.relative_to(ROOT)): sorted(_imports(f) & SIM_SIDE) for f in _files(BRAIN_PKGS, BRAIN_FILES)}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, f"brain code reaching into the simulator: {bad}"


def test_simulator_code_imports_nothing_from_the_brain():
    bad = {str(f.relative_to(ROOT)): sorted(_imports(f) & (BRAIN_SIDE | {"harness"})) for f in _files(SIM_PKGS)}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, f"simulator code reaching into the brain: {bad}"


def _loaded(code):
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, PYTHONHASHSEED="0"))
    assert r.returncode == 0, r.stderr[-2000:]
    return set(json.loads(r.stdout.strip().splitlines()[-1]))


def test_no_project_module_is_loaded_by_both():
    brain = _loaded("import sys, json\nimport brain.driver, brain.service, planner.ego, nav.router, safety.checks\n"
                    "import learn.predictor, learn.surprise, brain2.beliefs, perception.pixels, hardware.can_log, control.shadow\n"
                    "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in "
                    f"{sorted(BRAIN_SIDE | SIM_SIDE)!r})))")
    sim = _loaded("import sys, json\nfrom sim.world import World\nfrom sim import bus, scenarios, naive, nav\n"
                  "import laws.engine\nw = World('city', 'normal', 3)\nfor _ in range(40): w.step()\n"
                  "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in "
                  f"{sorted(BRAIN_SIDE | SIM_SIDE)!r})))")
    assert not {m.split(".")[0] for m in brain} & SIM_SIDE, brain
    assert not {m.split(".")[0] for m in sim} & (BRAIN_SIDE | {"harness"}), sim
    assert not (brain & sim), f"loaded by both: {sorted(brain & sim)}"


def _drive(mode, steps=300):
    from harness.session import Session
    old = os.environ.get("FSD_BRAIN")
    os.environ["FSD_BRAIN"] = mode
    try:
        s = Session("city", "normal", 21)
        rows = []
        for _ in range(steps):
            s.step()
            e = s.world.ego
            rows.append((round(s.world.t, 2), e.lane.id, e.s, e.d, e.v, e.a_cmd, e.blinker, (s.plan or {}).get("reason")))
        s.close()
        return rows
    finally:
        if old is None:
            os.environ.pop("FSD_BRAIN", None)
        else:
            os.environ["FSD_BRAIN"] = old


def test_brain_in_its_own_process_drives_exactly_the_same():
    # (brain/service.py refuses to start if a simulator module is loaded, and blocks importing one)
    assert _drive("process") == _drive("inproc")


def test_what_crosses_the_wire_is_plain_data():
    from harness.session import Session
    from sim import bus
    s = Session("city", "normal", 22)
    for _ in range(60):
        s.step()
    w = s.world
    ids = s.rig.update(w)
    w.cues = s.rig.cues
    with w.perceived_view(ids):
        frame = bus.sense(w, ids)
    json.loads(json.dumps(frame))  # nothing but numbers, strings, lists, dicts
    json.loads(json.dumps(bus.hello(w)))
    out = s.brain.tick({"frame": frame, "dest": s._dest_data(), "profile": "normal", "speed_offset": 0.0,
                        "manual_throttle": None, "lc_request": None})
    json.dumps({k: v for k, v in out.items() if k != "plan"})
    json.dumps(out["plan"], default=lambda o: o.tolist())  # (numpy numbers in the brain's thoughts)
