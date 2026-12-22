"""The four driving modes: how much over the limit each may go, only when the road is dry and clear, and no
mode buys speed with safety."""
import math

import pytest

from harness.session import MODES
from sim.scenarios import add_actor, place_ego
from sim.roadmap import Polyline
from tests.test_two_lane_road import _oncoming, _road

MPH = 0.44704


def _top(mode, weather=None, seconds=30):
    s, ln, _ = _road()
    s.command({"cmd": "profile", "value": mode})
    if weather:
        s.command({"cmd": "weather", "value": weather})
    w = s.world
    place_ego(w, ln.id, 20.0, ln.speed_limit * 0.9)
    top = 0.0
    for _ in range(int(seconds * 20)):
        s.step()
        if w.ego.lane.id != ln.id:
            break
        top = max(top, w.ego.v)
    return (top - ln.speed_limit) / MPH, s


def test_over_the_limit_by_mode():
    got = {m: _top(m)[0] for m in ("chill", "normal", "hurry", "madmax")}
    for m, over in got.items():
        assert over <= MODES[m][2] + 1.0, (m, over)
    assert got["chill"] <= 0.5
    assert got["chill"] < got["normal"] < got["hurry"] <= got["madmax"] + 0.3, got


@pytest.mark.parametrize("weather", ["snow", "fog"])
def test_never_over_in_bad_weather(weather):
    over, _ = _top("madmax", weather)
    assert over <= 0.5


def test_the_law_monitor_follows_the_mode():
    _, s = _top("madmax")
    assert not [v for v in s.laws.violations if v["rule"] == "speed"]


@pytest.mark.parametrize("mode", ["chill", "normal", "hurry", "madmax"])
def test_every_mode_stops_for_a_person_and_never_meets_oncoming_traffic(mode):
    s, ln, _ = _road()
    s.command({"cmd": "profile", "value": mode})
    w = s.world
    place_ego(w, ln.id, 40.0, ln.speed_limit)
    _oncoming(w, ln, 330.0, 13.0)
    for _ in range(10):
        s.step()
    e = w.ego
    # someone walks across, 3.5 s away at this speed
    x, y, h = (float(q) for q in ln.poly.at(e.s + 3.5 * e.v))
    sx, sy = math.sin(h), -math.cos(h)
    import numpy as np
    add_actor(w, "ped", Polyline(np.array([[x + 5 * sx, y + 5 * sy], [x - 9 * sx, y - 9 * sy]])), 0.0, 1.5)
    for _ in range(300):
        s.step()
        assert not w.ego_collisions, (mode, w.ego_collisions[-1])
