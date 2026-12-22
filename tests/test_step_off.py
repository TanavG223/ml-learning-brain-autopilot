"""Someone standing at the kerb may step off in front of a car that is still coming: that is ours to stop
for. They do not walk into the side of a car that is already across their line — braking for that only
leaves the car standing on their crossing (designed city, rush hour: the light went red while the car was
inside the junction, it slammed the brakes on for people waiting at the corner and sat on the crosswalk)."""
import math
from types import SimpleNamespace

import numpy as np

from brainview import brain_world
from planner.predict import car_is_first, predict
from sim.agents import Ped
from sim.world import World


def _ego(v, x=0.0):
    return SimpleNamespace(x=x, y=0.0, h=0.0, v=v, length=4.8, width=1.9)


def _path(ego, n=60):
    s = np.arange(0.0, float(n))
    return ego.x + s, np.zeros(n), s


def _person(x, y=-2.5):
    return SimpleNamespace(x=x, y=y, length=0.45, width=0.6)


def _first(ego, person):
    return car_is_first(person, 0.0, 1.0, 12.0, ego, _path(ego))


def test_a_car_already_passing_their_line_is_first():
    assert _first(_ego(7.2), _person(4.8))  # nose there in a third of a second: they are not even moving yet
    assert _first(_ego(12.0), _person(12.0))


def test_someone_who_could_be_in_the_road_ahead_of_us_is_ours_to_stop_for():
    assert not _first(_ego(10.0), _person(25.0))
    assert not _first(_ego(3.0), _person(9.0))


def test_a_standing_car_across_their_line_is_not_walked_into():
    assert _first(_ego(0.0), _person(1.6))    # the line runs under the bonnet
    assert _first(_ego(0.0), _person(-1.5))   # ... or under the back doors
    assert _first(_ego(0.0), _person(-4.5))   # ... or behind the car altogether: not in our way


def test_a_standing_car_short_of_their_line_still_gives_way():
    assert not _first(_ego(0.0), _person(3.6))  # bumper a metre short of it: the crossing is theirs
    assert not _first(_ego(0.5), _person(4.5))


def test_far_side_of_the_street_is_not_first_come_first_served_either_way():
    # six metres off our line: they would get there long after a car at speed, and long before a slow one
    assert _first(_ego(8.0), _person(20.0, y=-6.0))
    assert not _first(_ego(2.0), _person(20.0, y=-6.0))


# ---- the same through the predictor, at a real crossing -------------------------------------------------
def _crossing_world():
    w = World("city", "off", 3)
    for k in [k for k, v in w.vehicles.items() if not v.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    cw = next(c for c in w.map.crosswalks if math.hypot(c.b[0] - c.a[0], c.b[1] - c.a[1]) > 8.0)
    p = Ped(w._id(), cw.a[0], cw.a[1], "")
    w.peds[p.id] = p
    return w, cw, p


def _place(w, cw, dist, v):
    """Ego heading square across the crossing, 2.5 m along it from the person's corner, `dist` short of it."""
    L = math.hypot(cw.b[0] - cw.a[0], cw.b[1] - cw.a[1])
    ux, uy = (cw.b[0] - cw.a[0]) / L, (cw.b[1] - cw.a[1]) / L
    nx, ny = uy, -ux
    e = w.ego
    e.x, e.y = cw.a[0] + 2.5 * ux - dist * nx, cw.a[1] + 2.5 * uy - dist * ny
    e.h, e.v = math.atan2(ny, nx), v
    w._rebuild_occ()
    w._rebuild_arrays()
    s = np.arange(0.0, 60.0)
    return e.x + s * nx, e.y + s * ny, s


def _steps_off(w, cw, p, path):
    """Does the predictor have them walking out along THIS crossing? (The corner they stand at is the end
    of the one round the corner too; that one runs beside our line, not across it.)"""
    want = math.atan2(cw.b[1] - cw.a[1], cw.b[0] - cw.a[0])
    bw = brain_world(w)  # what the car's sensors send the brain
    for h in predict(bw, bw.ego, own=None, path=path):
        if h.obj.id == p.id and h.label == "cross" and abs(math.remainder(float(h.h[0]) - want, math.tau)) < 0.2:
            return True
    return False


def test_predictor_keeps_the_step_off_for_a_car_still_coming():
    w, cw, p = _crossing_world()
    assert _steps_off(w, cw, p, _place(w, cw, 30.0, 10.0))
    assert _steps_off(w, cw, p, _place(w, cw, 3.6, 0.0))


def test_predictor_drops_it_once_the_car_is_first():
    w, cw, p = _crossing_world()
    assert not _steps_off(w, cw, p, _place(w, cw, 4.8, 7.2))
    assert not _steps_off(w, cw, p, _place(w, cw, 1.6, 0.0))
    # the person themselves is still there, standing: never dropped
    path = _place(w, cw, 1.6, 0.0)
    bw = brain_world(w)
    assert "cv" in {h.label for h in predict(bw, bw.ego, own=None, path=path) if h.obj.id == p.id}


def test_without_a_path_nothing_changes():
    w, cw, p = _crossing_world()
    _place(w, cw, 1.6, 0.0)
    assert _steps_off(w, cw, p, None)
