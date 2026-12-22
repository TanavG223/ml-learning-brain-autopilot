"""The law monitor is a referee for any car, not a part of the simulator: it imports nothing of it, and it works on a
hand-made world."""
import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]


def test_laws_import_nothing_but_themselves():
    for f in (ROOT / "laws").rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] \
                if isinstance(n, ast.ImportFrom) and n.level == 0 else []
            for name in names:
                assert name.split(".")[0] in sys.stdlib_module_names | {"laws"}, f"{f.name} imports {name}"
    r = subprocess.run([sys.executable, "-c", "import laws.engine, sys; print(any(m.split('.')[0]=='sim' for m in sys.modules))"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.strip() == "False", r.stderr


def _lane(i, **k):
    d = dict(id=i, length=100.0, width=3.6, kind="drive", road="Main St", speed_limit=13.4, successors=[], left=None, right=None,
             signal=None, movement=None, control=None, freeway=False)
    return NS(**{**d, **k})


def _world():
    a = _lane("a", successors=["x"])
    x = _lane("x", kind="connector", signal="s1", movement="left")
    ego = NS(x=0.0, y=0.0, h=0.0, v=10.0, s=90.0, d=0.0, length=4.6, width=1.9, lane=a, route=["x"], blinker=None,
             in_lane_change=False, lc_dir=None)
    log = []
    w = NS(t=0.0, ego=ego, vehicles={}, peds={}, event=lambda k, s: log.append((k, s)), signal_color=lambda ln: "R",
           conflicts=lambda i: [], lane_leader=lambda *a: None,
           map=NS(lanes={"a": a, "x": x}, crosswalks=[], crosswalks_near=lambda x, y, r: []))
    return w, log


def test_red_light_signal_and_speed_on_a_hand_made_world():
    from laws.engine import LawMonitor
    w, log = _world()
    m = LawMonitor(w)
    m.step(None)
    assert not m.violations and any("Red" in c["detail"] for c in m.checks)
    w.ego.lane, w.ego.s = w.map.lanes["x"], 1.0
    m.step(None)
    assert {v["rule"] for v in m.violations} == {"signal", "turn-signal"}
    w.ego.v = 25.0
    for _ in range(30):
        w.t += 0.1
        m.step(None)
    assert "speed" in {v["rule"] for v in m.violations}
    assert log
