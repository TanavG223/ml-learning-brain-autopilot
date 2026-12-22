"""Shadow mode on a real car: nothing in it can move the car, and what it says about a drive is right."""
import ast
import math
from pathlib import Path

import numpy as np
import pytest

from control import shadow
from control.intent import Steering, path_curvature

ROOT = Path(__file__).resolve().parents[1]
FILES = [f for p in ("hardware", "control") for f in sorted((ROOT / p).rglob("*.py"))]
# ways out of the process: buses, sockets, serial and USB devices, other programs, raw memory
WAYS_OUT = {"socket", "serial", "usb", "usb1", "libusb1", "can", "panda", "cereal", "msgq", "zmq", "ctypes", "cffi", "subprocess", "mmap", "fcntl",
            "asyncio", "http", "urllib", "requests", "websockets", "smbus", "spidev", "importlib"}
SENDING = {"send", "sendto", "sendall", "sendcan", "can_send", "can_send_many", "make_can_msg", "create_steering_control", "CANPacker",
           "ioctl", "system", "popen", "exec", "eval", "__import__", "execv"}


def test_nothing_here_can_reach_a_car():
    assert len(FILES) >= 5
    for f in FILES:
        for n in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            assert not {x.split(".")[0] for x in names} & WAYS_OUT, f"{f}: imports {names}"
            called = n.func.attr if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) else \
                n.func.id if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) else None
            assert called not in SENDING, f"{f}:{n.lineno} calls {called}"


def test_opendbc_is_only_read_from():
    """opendbc also holds code that builds messages: we may take its signal tables and nothing else."""
    for f in FILES:
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("opendbc"):
                assert {a.name for a in n.names} <= {"get_generated_dbcs", "DBC_PATH"}, f"{f}: {ast.unparse(n)}"


def test_steering_formula_goes_both_ways_and_can_be_fitted():
    s = Steering(-1.0, 2600.0, 2.4)
    assert s.curvature(s.wheel(0.004, 20.0), 20.0) == pytest.approx(0.004)
    rng = np.random.default_rng(1)
    v, k = rng.uniform(8, 30, 2000), rng.normal(0, 0.002, 2000)
    f = Steering.fit(s.wheel(k, v) + rng.normal(0, 0.3, 2000), k, v)
    assert f.offset == pytest.approx(-1.0, abs=0.1) and f.gain == pytest.approx(2600, rel=0.06)
    g = Steering.fit(s.wheel(k * 0, v), k * 0, v)  # dead straight: no telling the gain, only the offset
    assert g.offset == pytest.approx(-1.0) and g.gain == pytest.approx(math.degrees(1) * 2.65 * 16)


def test_path_curvature_of_a_circle():
    for R in (50.0, -200.0):  # + left
        a = np.linspace(0.0, 60.0 / abs(R), 40)
        x, y = abs(R) * np.sin(a), R * (1 - np.cos(a))
        assert path_curvature(np.stack([x, y], 1), 0.0, 0.0, 0.0, 15.0) == pytest.approx(1 / R, rel=0.02)
    assert path_curvature([[0, 0], [0.5, 0]], 0, 0, 0, 15.0) is None


def made_up(v, lead=(), secs=20.0, curve=0.0):
    """A drive along a straight (or bending) road at speeds v(t), with `lead`(t) = (gap, closing speed)."""
    t = np.arange(0, secs, 1 / shadow.HZ)
    vv = np.array([v(q) for q in t])
    s = np.concatenate([[0], np.cumsum(vv[:-1]) / shadow.HZ])
    h = s * curve
    x = np.concatenate([[0], np.cumsum(np.cos(h[:-1]) * np.diff(s))])
    y = np.concatenate([[0], np.cumsum(np.sin(h[:-1]) * np.diff(s))])
    d = shadow.Drive("made up", t, x, y, h, vv, np.gradient(vv, t), h * 0, t * 0, t * 0, t * 0, steering=(2600.0, 2.4))
    d.wheel = Steering(0.0, 2600.0, 2.4).wheel(np.full(len(t), curve), vv)
    d.lead = [[(1, *_lead(lead, q))] if lead else [] for q in t]
    return d


def _lead(f, q):
    gap, rel = f(q)
    return gap, 0.0, rel


def test_agrees_with_a_calm_drive():
    rows, info = shadow.ride(made_up(lambda t: 26.0), limit=26.8)
    sm = shadow.summary(rows)
    assert not shadow.disagreements(rows)
    assert sm["emergency_ticks"] == 0 and sm["fallback_ticks"] == 0 and sm["side_2s_rms"] < 0.1


def test_steers_a_bend_like_the_road_does():
    rows, _ = shadow.ride(made_up(lambda t: 20.0, curve=1 / 400), limit=22.0)
    sm = shadow.summary(rows)
    assert sm["wheel_rms_diff_deg"] < 1.0 and not [e for e in shadow.disagreements(rows) if e["axis"] == "steering"]


def test_a_bend_a_little_quicker_than_we_like_is_no_emergency():
    """comma2k19 07-27--06-03-57/11, 38 s: a motorway link everybody takes at 3.1 m/s². All our options were 'too fast for
    curve', and we braked flat out with nothing in front of us."""
    rows, _ = shadow.ride(made_up(lambda t: 23.6, curve=3.1 / 23.6 ** 2), limit=29.0)
    sc = [r for r in rows if r["t"] > 1.0 and r["scored"]]
    assert not any(r["emergency"] for r in sc)
    assert min(r["a_plan"] for r in sc) > -2.5


def test_a_normal_gap_on_the_motorway_is_not_braked_for():
    """2.2 s behind a car as fast as we are: we used to brake for anything under about 2.6 s."""
    rows, _ = shadow.ride(made_up(lambda t: 28.0, lead=lambda t: (62.0, 0.0)), limit=29.0)
    assert min(r["a_plan"] for r in rows if r["t"] > 2.0 and r["scored"]) > -0.7


def test_a_human_who_brakes_late_is_reported():
    """The car ahead stops; the human goes on for three seconds before braking hard."""
    def gap(t):  # it brakes at 6 m/s² from t = 5
        tb = max(t - 5.0, 0.0)
        lead = 20.0 * t - (3.0 * tb * tb if tb < 20 / 6 else 20.0 * tb - 20 * 20 / 12)
        own = 20.0 * t
        return max(60.0 + lead - own, 2.0), -min(6.0 * tb, 20.0)
    rows, _ = shadow.ride(made_up(lambda t: 20.0, lead=gap, secs=12.0), limit=22.0)
    ev = [e for e in shadow.disagreements(rows) if e["kind"] == "planner brakes, human does not"]
    assert ev and 5.0 < ev[0]["t0"] < 7.5


def test_a_real_recording_if_we_have_one():
    segs = sorted(shadow.DATA.glob("*/*/*/global_pose/frame_times"))
    if not segs:
        pytest.skip("no comma2k19 data here")
    d = shadow.load_comma2k19(segs[0].parent.parent)
    rows, info = shadow.ride(d)
    sm = shadow.summary(rows)
    assert sm["emergency_ticks"] == 0 and sm["fallback_ticks"] == 0
    assert sm["side_1s_rms"] < 0.4 and sm["accel_rms_diff"] < 2.5
