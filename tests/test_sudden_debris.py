"""Something drops onto the road too close to stop for: steer round it, over the edge if it takes that, but
never into anybody. (Live drive, 22 December: 12 m ahead at 30 mph, room beside it; the brain only braked,
and its 'edge right' pulled the car, already 1.35 m over, back in line with the thing.)"""
import math

import numpy as np
import pytest

from sim.roadmap import Polyline
from sim.scenarios import add_actor, place_ego
from tests.test_two_lane_road import _oncoming, _road


def _thing(w, ln, s, d, kind="debris"):
    x, y, h = (float(q) for q in ln.poly.at(s))
    x, y = x + d * math.sin(h), y - d * math.cos(h)
    P = np.array([[x, y], [x + 4 * math.cos(h), y + 4 * math.sin(h)]])
    return add_actor(w, kind, Polyline(P), 0.0, 0.0, flags=("debris",) if kind == "debris" else ())


def _run(v, gap, d0=0.0, extra=None):
    s, ln, _ = _road()
    w = s.world
    place_ego(w, ln.id, 40.0, v)
    for _ in range(6):
        s.step()
    e = w.ego
    e.d = e.d_bias = d0
    if extra:
        extra(w, ln, e)
        s.step()
    _thing(w, ln, e.s + e.length / 2 + gap + 0.6, 0.0)
    for _ in range(100):
        s.step()
        if w.ego_collisions:
            break
    return w, e


@pytest.mark.parametrize("v,gap", [(9.0, 6.0), (12.0, 9.0), (13.4, 11.6), (16.0, 15.0)])
def test_steers_round_what_it_cannot_stop_for(v, gap):
    w, e = _run(v, gap)
    assert not w.ego_collisions, w.ego_collisions[-1]


def test_already_beside_it_stays_beside_it():
    w, e = _run(13.4, 11.6, d0=1.35)
    assert not w.ego_collisions, w.ego_collisions[-1]


def test_not_into_a_person_or_an_oncoming_car():
    def both(w, ln, e):
        _thing(w, ln, e.s + 13.0, 2.2, "ped")
        _oncoming(w, ln, e.s + 45.0, 12.0)
    w, e = _run(13.4, 11.6, extra=both)
    # nowhere to go: braking into the thing is the answer, never the person or the car
    assert all(c["other_kind"] == "debris" for c in w.ego_collisions), w.ego_collisions
