"""The fault classifier must not excuse crashes the ego caused (and must excuse the ones it did not)."""
import math

from sim.agents import Actor, Ped, Vehicle
from sim.geometry import Polyline
from sim.world import World


def _world():
    w = World("highway", "off", 5)
    for k in [k for k, v in w.vehicles.items() if not v.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    w.t = 100.0
    e = w.ego
    e.v, e.a = 12.0, 0.0
    e.lc_T, e.lc_last, e.hard_brake_t, e.stopped_since = 0.0, -1e9, -1e9, -1.0
    e.update_pose(w.map.lanes)
    w._rebuild_occ()
    w._rebuild_arrays()
    return w


def _at(w, along, lat, v, kind="car", dh=0.0):
    """Another vehicle placed relative to the ego (metres ahead, metres to the left), same lane object."""
    e = w.ego
    o = w._make_vehicle(e.lane, e.s, v, kind)
    o.cutin, o.runner = False, ""
    o.x = e.x + along * math.cos(e.h) - lat * math.sin(e.h)
    o.y = e.y + along * math.sin(e.h) + lat * math.cos(e.h)
    o.h = e.h + dh
    return o


def _person(w, along, lat, vlat=0.0, kind="child"):
    e = w.ego
    x = e.x + along * math.cos(e.h) - lat * math.sin(e.h)
    y = e.y + along * math.sin(e.h) + lat * math.cos(e.h)
    p = Ped(w._id(), x, y, "")
    p.vx, p.vy = -vlat * -math.sin(e.h), -vlat * math.cos(e.h)  # walking towards the ego's side
    p.v = abs(vlat)
    return p


def _cat(w, other):
    return w.classify_ego_collision(w.ego, other)["category"]


def test_crossing_child_hit_with_the_front_is_the_egos_fault_wherever_on_the_bumper():
    w = _world()
    L = w.ego.length
    for off in (0.0, 0.5, 1.0):
        assert _cat(w, _person(w, L / 2 + 0.2, off, vlat=1.5)) == "at_fault", off
    bike = _at(w, L / 2 + 0.6, 1.0, 4.0, "bike", dh=1.4)
    bike.lc_T = 2.0  # even "changing lane": a bike struck ahead is not a sideswipe
    assert _cat(w, bike) == "at_fault"


def test_rear_ended_needs_the_ego_to_have_kept_its_lane():
    w = _world()
    e = w.ego
    truck = _at(w, -(e.length / 2 + 4.9), 0.0, 16.0, "truck")
    assert _cat(w, truck) == "rear_ended"
    e.lc_last = w.t - 1.0  # cut in front of it a second ago
    assert _cat(w, truck) == "at_fault"
    e.lc_last = w.t - 10.0
    e.lc_T = 3.0  # still moving over
    assert _cat(w, truck) == "at_fault"


def test_rear_ended_after_braking_hard_for_nothing_is_the_egos_fault():
    w = _world()
    e = w.ego
    car = _at(w, -(e.length / 2 + 2.4), 0.0, 14.0)
    e.v, e.hard_brake_t = 6.0, w.t - 0.5
    assert _cat(w, car) == "at_fault"  # empty road ahead: a brake check
    # ...but with a stopped car close ahead it had every reason
    lead = w._make_vehicle(e.lane, e.s + 12.0, 0.0, "car")
    lead.update_pose(w.map.lanes)
    w._rebuild_occ()
    w._rebuild_arrays()
    assert _cat(w, car) == "rear_ended"


def test_hit_while_stopped_needs_a_real_stop():
    w = _world()
    e = w.ego
    ped = _person(w, e.length / 2 + 0.2, 0.0, kind="ped")
    e.v, e.stopped_since = 0.25, -1.0  # creeping into a standing person
    assert _cat(w, ped) == "at_fault"
    e.v, e.stopped_since = 0.0, w.t - 0.3  # stopped this instant
    assert _cat(w, _at(w, 2.0, 2.0, 5.0, dh=-1.2)) != "hit_while_stopped"
    e.stopped_since = w.t - 3.0
    assert _cat(w, _at(w, 2.0, 2.0, 5.0, dh=-1.2)) == "hit_while_stopped"


def test_sideswipe_only_from_beside_by_a_vehicle_moving_over():
    w = _world()
    e = w.ego
    o = _at(w, 0.5, 1.9, 12.0)
    o.lc_T = 3.0
    assert _cat(w, o) == "sideswiped_by_lane_changer"
    e.lc_T = 3.0  # both moving over: no excuse
    assert _cat(w, o) == "at_fault"
    e.lc_T = 0.0
    ahead = _at(w, e.length + 1.0, 1.0, 12.0)
    ahead.lc_T = 3.0  # ahead of the bumper, not beside: the ego drove into it
    assert _cat(w, ahead) == "at_fault"


def test_steering_away_from_a_car_that_follows_us_over_is_not_changing_lane_into_it():
    """merge/clear 9104 on the designed city: a car pulled out into the ego's right-hand side; the ego's
    last act was to swerve left, away from it — which made it "changing lane" and so "at fault"."""
    w = _world()
    e = w.ego
    o = _at(w, 0.5, -1.9, 12.0)  # beside us, on the right, moving over
    o.lc_T = 3.0
    e.lc_T, e.lc_last_dir = 3.0, "left"  # we are steering away from it
    assert _cat(w, o) == "sideswiped_by_lane_changer"
    e.lc_last_dir = "right"  # steering towards it: two moving into the same space
    assert _cat(w, o) == "at_fault"
    e.lc_T, e.lc_last, e.lc_last_dir = 0.0, w.t - 0.4, "left"  # had just finished moving away from its side
    assert _cat(w, o) == "sideswiped_by_lane_changer"
    e.lc_last_dir = "right"  # ...or towards it
    assert _cat(w, o) == "at_fault"
    e.lc_last_dir = None  # which way is not known: no excuse
    assert _cat(w, o) == "at_fault"


def test_right_of_way_decides_a_junction_crash():
    """Other ran the red into the ego's side -> not the ego's fault; ego ran the red -> its fault."""
    w = World("city", "off", 3)
    lanes = w.map.lanes
    e = w.ego
    pair = None
    for a in lanes.values():
        if a.kind != "connector" or a.signal is None or a.movement != "straight":
            continue
        for _, _, cid, _ in w.conflicts(a.id):
            b = lanes[cid]
            if b.signal == a.signal and b.movement == "straight" and b.phase != a.phase:
                pair = (a, b)
                break
        if pair:
            break
    assert pair is not None
    a, b = pair
    sig = w.map.signals[a.signal]
    t_go = next(i * 0.5 for i in range(1, 600) if sig.color(a.phase, i * 0.5) == "G"
                and sig.color(a.phase, i * 0.5 - 4.0) == "G" and sig.color(b.phase, i * 0.5 - 4.0) == "R")
    w.t = t_go
    e.lane, e.s, e.v, e.route, e.lc_T, e.lc_last = a, 0.5 * a.length, 8.0, list(a.successors[:1]), 0.0, -1e9
    e.update_pose(lanes)
    o = w._make_vehicle(b, 0.4 * b.length, 9.0, "car")
    o.update_pose(lanes)
    # put it against the ego's flank
    o.x = e.x - 1.0 * math.cos(e.h) + 2.0 * math.sin(e.h)
    o.y = e.y - 1.0 * math.sin(e.h) - 2.0 * math.cos(e.h)
    info = w.classify_ego_collision(e, o)
    assert info["row"] is True and info["category"] == "struck_from_side"
    # the other way round: the ego is the one on the red path
    e.lane, o.lane = b, a
    e.s, o.s = 0.5 * b.length, 0.4 * a.length
    info = w.classify_ego_collision(e, o)
    assert info["row"] is False and info["category"] == "at_fault"


def test_default_is_at_fault():
    w = _world()
    e = w.ego
    stopped = _at(w, e.length + 0.2, 0.0, 0.0)
    assert _cat(w, stopped) == "at_fault"
    debris = Actor(w._id(), "debris", Polyline([(e.x + 3, e.y), (e.x + 4, e.y)]), 0.0, 0.0, length=1.2, width=1.0)
    debris.update_pose()
    assert _cat(w, debris) == "at_fault"
    assert isinstance(stopped, Vehicle)
