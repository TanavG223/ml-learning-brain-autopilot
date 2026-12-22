"""A scripted driver's script is the hazard it creates — it is not blind to a car that has been standing
in front of it all along, or that it has followed up to a red light (sim/world.py:
World._actor_standing_ahead). The same goes for a scripted rider."""
import math

from sim.agents import Actor
from sim.geometry import Polyline
from sim.world import World


def _world():
    w = World("highway", "off", 5)
    for k in [k for k, v in w.vehicles.items() if not v.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    e = w.ego
    e.v = e.a = 0.0
    e.update_pose(w.map.lanes)
    return w


def _behind(w, back, v, lat=0.0, kind="car"):
    """A scripted car `back` metres behind the ego, driving straight along the ego's heading."""
    e = w.ego
    ch, sh = math.cos(e.h), math.sin(e.h)
    x0 = e.x - back * ch - lat * sh
    y0 = e.y - back * sh + lat * ch
    path = Polyline([(x0 + i * 5.0 * ch, y0 + i * 5.0 * sh) for i in range(60)])
    ac = Actor(w._id(), kind, path, 0.0, v)
    if kind == "bike":
        ac.length, ac.width = 1.8, 0.6
    ac.flags.add("scripted")
    ac.update_pose()
    w.actors[ac.id] = ac
    return ac


def _gap(w, ac):
    e = w.ego
    return math.hypot(ac.x - e.x, ac.y - e.y) - (ac.length + e.length) / 2


def _run(w, ac, secs):
    """Step only the scripted drivers against a standing ego (no planner, no other traffic)."""
    e = w.ego
    dt = 0.05
    closest = 1e9
    for _ in range(int(secs / dt)):
        w.t += dt
        ac.v = max(0.0, ac.v)
        w._actor_standing_ahead(ac, dt)
        ac.s += ac.v * dt
        ac.update_pose(dt)
        closest = min(closest, _gap(w, ac))
    return closest


def test_stops_behind_a_car_that_has_been_standing_in_view():
    w = _world()
    ac = _behind(w, 40.0, 3.0)
    closest = _run(w, ac, 30.0)
    assert closest > 0.5, closest
    assert ac.v < 0.05


def test_a_car_that_only_just_stopped_in_front_of_it_is_still_hit():
    # the script stays the hazard: 4 m of room at 6 m/s is under a second — nobody had 3 s to see it
    w = _world()
    ac = _behind(w, 4.0 + 4.7, 6.0)
    assert _run(w, ac, 3.0) <= 0.0


def test_passes_a_car_standing_in_the_next_lane():
    w = _world()
    ac = _behind(w, 40.0, 3.0, lat=3.6)
    _run(w, ac, 30.0)
    assert ac.v == 3.0


def test_moves_off_again_when_the_way_clears():
    w = _world()
    ac = _behind(w, 40.0, 3.0)
    _run(w, ac, 30.0)
    e = w.ego
    e.x += 300.0 * math.cos(e.h)
    e.y += 300.0 * math.sin(e.h)
    _run(w, ac, 6.0)
    assert abs(ac.v - 3.0) < 1e-6


def _run_behind_a_car_that_stops(w, ac, v0, decel, secs, enters_at=0.0):
    """The ego rolls ahead of the scripted one at `v0`, then slows at `decel` to a stop (a red light).
    With `enters_at` it is in the next lane until that time and only then moves across in front."""
    e = w.ego
    dt = 0.05
    ch, sh = math.cos(e.h), math.sin(e.h)
    e.v = v0
    side = 3.6 if enters_at > 0.0 else 0.0
    e.x, e.y = e.x - side * sh, e.y + side * ch
    closest, t = 1e9, 0.0
    for _ in range(int(secs / dt)):
        w.t += dt
        t += dt
        e.v = max(0.0, e.v - decel * dt)
        e.x, e.y = e.x + e.v * dt * ch, e.y + e.v * dt * sh
        if side and t >= enters_at:
            e.x, e.y, side = e.x + side * sh, e.y - side * ch, 0.0
        ac.v = max(0.0, ac.v)
        w._actor_standing_ahead(ac, dt)
        ac.s += ac.v * dt
        ac.update_pose(dt)
        if not side:
            closest = min(closest, _gap(w, ac))
    return closest


def test_a_rider_stops_behind_a_standing_car_like_any_driver():
    w = _world()
    ac = _behind(w, 40.0, 5.6, kind="bike")
    closest = _run(w, ac, 30.0)
    assert closest > 0.5, closest
    assert ac.v < 0.05


def test_one_that_followed_a_car_up_to_the_light_does_not_ride_into_it_when_it_stops():
    # a car 18 m ahead slows gently for a red light and has been standing for under a second when the
    # rider behind gets there: the rider watched it all the way
    for kind, v in (("bike", 5.6), ("car", 6.0)):
        w = _world()
        ac = _behind(w, 18.0, v, kind=kind)
        closest = _run_behind_a_car_that_stops(w, ac, 6.0, 1.5, 20.0)
        assert closest > 0.5, (kind, closest)
        assert ac.v < 0.05


def test_a_car_that_moves_across_in_front_and_stops_at_once_is_still_hit():
    # the script stays the hazard: it was in the next lane until a second ago
    w = _world()
    ac = _behind(w, 9.0, 6.0)
    closest = _run_behind_a_car_that_stops(w, ac, 2.0, 4.0, 6.0, enters_at=0.3)
    assert closest <= 0.0, closest
