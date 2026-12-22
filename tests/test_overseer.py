"""The watcher must see what goes wrong between other road users too — and not cry wolf at a crash."""
import math
import types

from eval.overseer import Overseer
from sim.agents import DIMS, Actor, Ped
from sim.geometry import Polyline
from sim.world import World


def _setup(map_name="city", seed=3):
    w = World(map_name, "off", seed)
    w.cfg = dict(w.cfg, cars=0, bikes=0, peds=0)
    for k in [k for k, v in w.vehicles.items() if not v.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    w.ego.v = w.ego.a = w.ego.a_cmd = 0.0
    w._rebuild_occ()
    w._rebuild_arrays()
    s = types.SimpleNamespace(world=w, plan=None, perception="truth", missed_turns=0, rig=None)
    return w, s, Overseer(s, every=1, repair=False, log=False, emit=False)


def _lane_near_ego(w, lo=20.0, hi=80.0):
    """(lane, s) of a spot on the road between lo and hi metres from the ego."""
    e = w.ego
    for ln in w.map.lanes.values():
        if ln.kind != "drive" or ln.length < 60:
            continue
        for s in range(10, int(ln.length) - 20, 10):
            x, y, _ = ln.poly.at(float(s))
            if lo < math.hypot(float(x) - e.x, float(y) - e.y) < hi:
                return ln, float(s)
    raise AssertionError("no lane near the ego")


def _put(w, lane, s, v):
    veh = w._make_vehicle(lane, s, v, "car")
    veh.cutin, veh.runner = False, ""
    veh.update_pose(w.map.lanes)
    w._rebuild_occ()
    w._rebuild_arrays()
    return veh


def test_a_crash_is_not_a_teleport_but_a_jump_is():
    w, s, ov = _setup()
    ln, s0 = _lane_near_ego(w)
    a = _put(w, ln, s0, 14.0)
    ov.every = 10
    w.tick, w.t = 10, 0.5
    ov.step()
    # half a second later it has driven 7 m and then hit something: stopped dead, marked crashed
    a.s += 7.0
    a.update_pose(w.map.lanes)
    a.v, a.crashed_at = 0.0, 1.0
    w.tick, w.t = 20, 1.0
    w._rebuild_arrays()
    ov.step()
    assert ov.counts["teleport"] == 0
    b = _put(w, ln, s0 - 9.0, 0.0)
    w.tick, w.t = 30, 1.5
    ov.step()
    b.s -= 15.0  # standing, and suddenly 15 m away
    b.update_pose(w.map.lanes)
    w.tick, w.t = 40, 2.0
    w._rebuild_arrays()
    ov.step()
    assert ov.counts["teleport"] == 1


def test_crash_between_other_road_users_is_reported_with_lanes():
    w, s, ov = _setup()
    ln, s0 = _lane_near_ego(w)
    a, b = _put(w, ln, s0, 5.0), _put(w, ln, s0 + 9.0, 0.0)
    ov.step()
    a.s += 5.0  # ...drives into the back of it
    a.update_pose(w.map.lanes)
    w._rebuild_arrays()
    w._on_collision(a, b)
    ov.step()
    assert ov.counts["npc_collision"] == 1
    rec = [i for i in ov.issues if i["kind"] == "npc_collision"][0]
    assert rec["ids"] == [a.id, b.id] and rec["lanes"] == [ln.id, ln.id]
    assert ov.counts["overlap"] == 0  # (both are marked crashed: the overlap check alone never saw these)


def test_deadlock_is_reported_and_only_cleared_out_of_sight():
    w, s, ov = _setup()
    e = w.ego
    lanes = w.map.lanes
    ln = next(l for l in lanes.values() if l.kind == "drive" and l.length > 120 and l.signal is None
              and math.hypot(float(l.poly.at(l.length / 2)[0]) - e.x, float(l.poly.at(l.length / 2)[1]) - e.y) > 200)
    for r in [ln] + [lanes[i] for i in (ln.left, ln.right) if i]:
        x, y, h = (float(u) for u in r.poly.at(0.5 * r.length))
        ac = Actor(w._id(), "debris", Polyline([(x, y), (x + math.cos(h), y + math.sin(h))]), 0.0, 0.0,
                   length=DIMS["debris"][0], width=3.0)
        ac.update_pose()
        w.actors[ac.id] = ac
    v = _put(w, ln, 0.5 * ln.length - 25.0, 6.0)
    ov.every, ov.repair = 10, True
    for _ in range(int(70 / 0.05)):
        w.step()
        ov.step()
    recs = [i for i in ov.issues if i["kind"] == "gridlock"]
    assert recs and recs[0]["why"].endswith("(object)") and recs[0]["id"] == v.id
    assert v.dead and any(i.get("cleared") for i in recs)  # far from the ego: cleared, and logged
    assert ov.counts["pop_out"] == 0


def test_pop_in_and_pop_out_in_view():
    w, s, ov = _setup()
    ln, s0 = _lane_near_ego(w, 12.0, 45.0)
    w.t, w.tick = 5.0, 100
    ov.step()
    a = _put(w, ln, s0, 0.0)  # out of nothing, a few car lengths from the ego
    ov.step()
    assert ov.counts["pop_in"] == 1
    del w.vehicles[a.id]  # ...and gone again
    w._rebuild_occ()
    w._rebuild_arrays()
    ov.step()
    assert ov.counts["pop_out"] == 1
    # a wreck being cleared away is not a pop-out
    b = _put(w, ln, s0, 0.0)
    ov.step()
    b.crashed_at = w.t
    ov.step()
    del w.vehicles[b.id]
    w._rebuild_occ()
    w._rebuild_arrays()
    ov.step()
    assert ov.counts["pop_out"] == 1


def test_missed_turn_is_counted():
    w, s, ov = _setup()
    ov.step()
    s.missed_turns = 2
    ov.step()
    assert ov.counts["missed_turn"] == 1


# ---- the ego standing or creeping where nothing asks it to ---------------------------------------------------
def _ego_on(w, want, back):
    """Put the ego, standing, `back` m before the end of an approach lane whose light is `want` (a colour,
    or None for a lane that ends at no light and no sign), with nobody else around."""
    lanes = w.map.lanes
    for ln in lanes.values():
        if ln.kind != "drive" or ln.length < back + 20 or ln.signal is not None or not ln.successors:
            continue
        nxt = [lanes[i] for i in ln.successors]
        if want is None:
            if any(n.signal is not None or n.control is not None for n in nxt):
                continue
        else:
            cols = {w.signal_color(n) for n in nxt if n.signal is not None}
            if cols != {want}:
                continue
        e = w.ego
        e.lane, e.s, e.d, e.v, e.a, e.route = ln, ln.length - back - e.length / 2, 0.0, 0.0, 0.0, []
        e.update_pose(lanes)
        w._rebuild_occ()
        w._rebuild_arrays()
        return ln
    raise AssertionError(f"no lane ending at {want}")


def _watch(w, ov, secs):
    for _ in range(int(secs / 0.05)):
        w.tick += 1  # (the lights stay as they are: only the watcher's clock runs)
        ov.step()


def test_standing_at_a_red_light_or_behind_someone_is_not_odd():
    w, s, ov = _setup()
    _ego_on(w, "R", 2.0)
    _watch(w, ov, 40.0)
    assert ov.counts["odd_stop"] == 0
    w, s, ov = _setup()
    ln = _ego_on(w, "G", 60.0)
    _put(w, ln, w.ego.s + 9.0, 0.0)  # a queue
    _watch(w, ov, 40.0)
    assert ov.counts["odd_stop"] == 0


def test_standing_in_the_road_for_nothing_is_caught_whatever_the_brain_says():
    w, s, ov = _setup()
    _ego_on(w, "G", 60.0)
    s.plan = {"reason": "Stopping for red light (40 m)"}  # what it says is not what is there
    _watch(w, ov, 7.0)
    assert ov.counts["odd_stop"] == 0  # a few seconds can be anything
    _watch(w, ov, 3.0)
    assert ov.counts["odd_stop"] == 1
    rec = [i for i in ov.issues if i["kind"] == "odd_stop"][0]
    assert rec["cause"] == "none" and "red light" in rec["reason"]
    _watch(w, ov, 30.0)
    assert ov.counts["odd_stop"] == 1  # one stop, one report


def test_standing_far_short_of_a_red_light_with_an_empty_road_to_it_is_caught():
    w, s, ov = _setup()
    _ego_on(w, "R", 40.0)
    _watch(w, ov, 10.0)
    rec = [i for i in ov.issues if i["kind"] == "odd_stop"]
    assert len(rec) == 1 and rec[0]["cause"] == "short"


def test_creeping_along_an_open_road_is_caught_and_rolling_up_to_a_light_is_not():
    w, s, ov = _setup()
    ln = next(l for l in w.map.lanes.values() if l.kind == "drive" and l.length > 120 and l.signal is None)
    e = w.ego
    e.lane, e.s, e.v, e.route = ln, 40.0, 1.0, []
    e.update_pose(w.map.lanes)
    w._rebuild_arrays()
    _watch(w, ov, 25.0)
    assert ov.counts["odd_crawl"] == 1
    w, s, ov = _setup()
    _ego_on(w, "R", 30.0)
    w.ego.v = 1.0
    _watch(w, ov, 25.0)
    assert ov.counts["odd_crawl"] == 0 and ov.counts["odd_stop"] == 0


def _person(w, lon, lat, **kw):
    """Somebody on foot at (lon ahead, lat to the left) of the standing ego."""
    e = w.ego
    c, sn = math.cos(e.h), math.sin(e.h)
    p = Ped(w._id(), e.x + lon * c - lat * sn, e.y + lon * sn + lat * c, next(iter(w.map.ped_nodes)))
    for k, v in kw.items():
        setattr(p, k, v)
    w.peds[p.id] = p
    w._rebuild_arrays()
    return p


def test_somebody_waiting_on_the_pavement_is_no_reason_to_stand_in_the_road():
    """A green light, an empty junction, two people at the kerb waiting for *their* light: the car stood
    there 25 s and the watcher let it pass as 'a person 2 m ahead' (designed city, rush hour, seed 9102)."""
    w, s, ov = _setup()
    _ego_on(w, "G", 2.0)
    _person(w, w.ego.length / 2 + 2.0, -2.6, waiting="signal")
    _watch(w, ov, 10.0)
    rec = [i for i in ov.issues if i["kind"] == "odd_stop"]
    assert len(rec) == 1 and rec[0]["cause"] == "none"


def test_somebody_in_the_road_or_walking_into_it_is_a_reason():
    for kw in (dict(crosswalk="cw_x"), dict(flags={"jaywalk"}), dict(v=1.3, walk_in=True)):
        w, s, ov = _setup()
        _ego_on(w, "G", 2.0)
        walk_in = kw.pop("walk_in", False)
        p = _person(w, w.ego.length / 2 + 3.0, -2.6, **kw)
        if walk_in:  # off the pavement, heading for our path
            e = w.ego
            p.vx, p.vy = -1.3 * math.sin(e.h), 1.3 * math.cos(e.h)
        _watch(w, ov, 12.0)
        assert ov.counts["odd_stop"] == 0, kw
    w, s, ov = _setup()
    _ego_on(w, "G", 2.0)
    _person(w, w.ego.length / 2 + 1.5, 0.4, waiting="signal")  # standing right in front of the bumper
    _watch(w, ov, 12.0)
    assert ov.counts["odd_stop"] == 0


def _mover(w, lon, lat, rel, v=8.0):
    """A car at (lon ahead, lat to the left) of the standing ego, heading `rel` rad off our direction."""
    e = w.ego
    c, sn = math.cos(e.h), math.sin(e.h)
    x, y, h = e.x + lon * c - lat * sn, e.y + lon * sn + lat * c, e.h + rel
    ac = Actor(w._id(), "car", Polyline([(x + i * 2.0 * math.cos(h), y + i * 2.0 * math.sin(h)) for i in range(-2, 30)]), 4.0, v)
    ac.update_pose()
    w.actors[ac.id] = ac
    w._rebuild_arrays()
    return ac


def test_traffic_coming_the_other_way_is_no_reason_to_stand_in_the_middle_of_a_block():
    """Out on the road only what is about to cross our path is something to give way to."""
    w, s, ov = _setup()
    _ego_on(w, "G", 60.0)
    _mover(w, 18.0, 3.5, math.pi)  # oncoming, in its own lane
    _watch(w, ov, 10.0)
    assert ov.counts["odd_stop"] == 1
    w, s, ov = _setup()
    _ego_on(w, "G", 60.0)
    _mover(w, 12.0, -9.0, math.pi / 2)  # coming out of the side, across our way
    _watch(w, ov, 12.0)
    assert ov.counts["odd_stop"] == 0
    w, s, ov = _setup()
    _ego_on(w, "G", 2.0)  # at the junction: oncoming traffic is what a left turn waits for
    _mover(w, 25.0, 3.5, math.pi)
    _watch(w, ov, 12.0)
    assert ov.counts["odd_stop"] == 0
