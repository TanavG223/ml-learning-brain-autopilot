"""People standing at a corner are not all about to cross in front of us.

Designed city, rush hour, seed 9302: a right turn on a green light. Four people stood at the corner,
waiting for the *other* light, at the end of a crossing that happened to be open to them as well. The car
took each of them for someone about to step off, stopped nine seconds short of the turn on green, crept
through as the light went red, and still had its tail on their crossing when they did get WALK.

Standing still is evidence. Someone who has had a crossing free for a whole gap offer and has not used it
is planned for as what they are doing — standing there — and passed at a speed we can stop from. The
moment one of them moves, they are someone crossing again."""
import math

import pytest

from nav.router import Route
from planner.ego import EgoPlanner
from sim.agents import Ped
from sim.roadmap import Destination
from sim.scenarios import place_ego
from harness.session import Session

CITY = "osm:queen_city"
DT = 0.05


def _corner(s):
    """A right turn at traffic lights with, inside the turn, a corner where one crossing runs over our
    turn (open to people on foot while we have green) and the other over the street we come down (shut):
    -> (approach lane, turn, signal, where they stand, (far end, crossing) open, (far end, crossing) shut)."""
    m, lanes = s.world.map, s.world.map.lanes
    for ln in lanes.values():
        if ln.kind != "drive" or ln.is_bike or ln.length < 80:
            continue
        for cid in ln.successors:
            conn = lanes[cid]
            if conn.signal is None or conn.movement != "right":
                continue
            mx, my, mh = conn.poly.at(conn.length / 2)[:3]
            for node, (nx, ny) in m.ped_nodes.items():
                if math.hypot(nx - mx, ny - my) > 9.0 or -(nx - mx) * math.sin(mh) + (ny - my) * math.cos(mh) > 0:
                    continue  # (not the corner on the inside of the turn)
                g = m.ped_graph.get(node, ())
                ours = [(v, i["cw"]) for v, i in g if i["type"] == "cross" and i["cw"].signal == conn.signal
                        and i["cw"].walk_group == conn.phase]
                other = [(v2, i2["cw"], nb) for nb, i in g if i["type"] == "corner"
                         for v2, i2 in m.ped_graph.get(nb, ()) if i2["type"] == "cross"
                         and i2["cw"].signal == conn.signal and i2["cw"].walk_group != conn.phase]
                if ours and other:
                    return ln, conn, m.signals[conn.signal], other[0][2], ours[0], other[0][:2]
    raise AssertionError("no such corner on this map")


def _turning_right_on_green(step_off_at=None, back=60.0, v0=8.0, secs=40.0):
    """Nothing on the road but us, 60 m short of a right turn whose light has just gone green, and four
    people standing at the corner waiting to cross the street we are on. With `step_off_at`, one of them
    walks out over our turn after all when our bumper is that many metres short of the line.
    -> (slowest we went near the turn, seconds stood there, seconds until round it or None, session)."""
    s = Session(CITY, "off", seed=3)
    w = s.world
    w._bubble = None
    for k in [k for k, o in w.vehicles.items() if not o.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    w._spawn_ped = lambda *a, **k: None  # (nobody else turns up)
    m = w.map
    ln, conn, sig, node, ours, other = _corner(s)
    t0 = 0.0
    while not (sig.color(conn.phase, t0) == "G" and sig.phase_at(t0)[1] < 0.3):
        t0 += DT
    w.t = t0
    assert sig.time_left(conn.phase, t0) > 20.0
    nx, ny = m.ped_nodes[node]
    fx, fy = m.ped_nodes[other[0]]
    for dx, dy in ((0.0, 0.0), (0.7, 0.2), (-0.3, 0.7), (0.5, -0.6)):
        p = Ped(w._id(), nx + dx, ny + dy, node)
        p.waypoints = [("gate_cw", other[1]), ("go", fx, fy, m.ped_z.get(other[0], 0.0)), ("node", other[0])]
        w.peds[p.id] = p
    out = m.lanes[conn.successors[0]]
    place_ego(w, ln.id, ln.length - back, v0)
    dest = Destination("d_test", "test", out.id, min(out.length - 5.0, 80.0))
    s.route, s.user_dest, s.roam = Route(m, dest), dest, False
    w._rebuild_occ()
    w._rebuild_arrays()
    e = w.ego
    slowest, stood, done = 99.0, 0.0, None
    for _ in range(int(secs / DT)):
        s.step()
        if step_off_at is not None and e.lane is ln and ln.length - e.s - e.length / 2 < step_off_at:
            step_off_at = None
            p = next(iter(w.peds.values()))
            gx, gy = m.ped_nodes[ours[0]]
            p.waypoints = [("gate_cw", ours[1]), ("go", gx, gy, m.ped_z.get(ours[0], 0.0)), ("node", ours[0])]
        if (e.lane is ln and ln.length - e.s < 25.0) or e.lane is conn:
            slowest = min(slowest, e.v)
            stood += DT if e.v < 0.5 else 0.0
        if e.lane is out and e.s > e.length:
            done = w.t - t0
            break
    return slowest, stood, done, s


def test_on_green_it_turns_past_people_who_are_only_waiting_at_the_corner():
    slowest, stood, done, s = _turning_right_on_green()
    assert stood == 0.0 and slowest > 2.5, (slowest, stood)  # walking pace round the bend, never standing
    assert done is not None and done < 15.0, done
    assert not s.world.ego_collisions and not s.laws.violations, s.laws.violations


def test_taking_everyone_at_a_corner_for_someone_about_to_cross_it_stands_at_the_green_light(monkeypatch):
    """(what the test above is worth: counting only from when we had stopped for them, as it was)"""
    monkeypatch.setattr(EgoPlanner, "_not_crossing_here", lambda self, hyps, t: hyps)
    monkeypatch.setattr(EgoPlanner, "_is_settled", lambda self, hp, t: False)
    slowest, stood, done, s = _turning_right_on_green()
    assert stood > 3.0, (slowest, stood, done)


@pytest.mark.parametrize("metres", [12.0, 3.0])
def test_when_one_of_them_steps_off_after_all_it_still_gives_way(metres):
    """Having planned on them standing there is not a promise that they will: the speed past them is one we
    can stop from, and the moment one moves they are someone crossing again."""
    slowest, stood, done, s = _turning_right_on_green(step_off_at=metres)
    assert not s.world.ego_collisions, s.world.ego_collisions
    assert not s.laws.violations, s.laws.violations
    assert slowest < 1.0, slowest  # it waited for them
    assert done is not None  # ...and then went


# ---- but not someone standing in the road ------------------------------------------------------------------
def _two_people_stopped_in_our_lane():
    """Hazard battery, jaywalker_group, seed 102: two people cross mid-block and stop in our lane."""
    import random

    from sim.scenarios import sample_params
    sid, seed = "jaywalker_group", 102
    params = sample_params(sid, random.Random(seed * 7919 + sum(map(ord, sid))))
    s = Session(scenario=sid, driver="planner", seed=seed, params=params, weather="clear")
    while s.scenario.status == "running" and s.world.t < 30.0:
        s.step()
    return s.scenario.status


def test_someone_standing_in_the_road_is_never_taken_for_someone_waiting():
    """Standing still on the pavement is evidence of waiting. Standing still in our lane is not: whatever
    they do next happens in front of us. (The first version of the rule did not ask where they stood, and
    drove round two people stopped in the lane, at 2 m/s and 0.3 m, into one of them.)"""
    assert _two_people_stopped_in_our_lane() != "collision"


def test_taking_people_in_the_lane_for_people_at_the_kerb_is_still_caught_by_a_second_guard(monkeypatch):
    """(the control) Without asking where they stand, this used to drive round them at 2 m/s into one.
    Since the brain models its own steering (sideways speed needs forward speed: planner/ego.py _cand_d),
    the slow drive round them no longer looks clear either, and it waits. Two independent guards now; this
    keeps the second one honest."""
    monkeypatch.setattr(EgoPlanner, "_in_roadway", lambda self, o: False)
    assert _two_people_stopped_in_our_lane() != "collision"
