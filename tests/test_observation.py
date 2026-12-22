"""The ego brain may only know what its cameras can observe — never another agent's plan or script."""
import math

import pytest

from sim.agents import Vehicle
from harness.session import Session
from sim.world import World, turn_path


def _run(s, n):
    for _ in range(n):
        s.step()


def test_view_hides_intent_and_scripts():
    s = Session("highway", "extreme", 11)
    w = s.world
    _run(s, 200)
    others = [v for v in w.vehicles.values() if not v.is_ego]
    # make sure the sim actually has private state to hide
    others[0].route = others[0].route or ["x"]
    others[0].brake_until = w.t + 5.0
    with w.perceived_view(None):
        for v in w.vehicles.values():
            if v.is_ego:
                continue
            assert v.route == [] and v.lc_T == 0.0 and v.lc_dir is None
            assert v.runner == "" and not v.cutin and v.brake_until < 0 and v.stall_until < 0
            assert v.target_exit is None and not v.scripted
            assert v.flags <= {"brake", "crashed", "hazard"}
        for a in w.actors.values():
            assert a.path is None
        for p in w.peds.values():
            assert p.waypoints == [] and p.target_node is None
    # ground truth is untouched afterwards
    assert others[0].brake_until > w.t


def test_lane_is_map_matched_not_assigned():
    """Mid lane change the sim already assigns the target lane; the planner must see the lane the car
    is physically in until it actually crosses over."""
    s = Session("highway", "normal", 5)
    w = s.world
    _run(s, 100)
    e = w.ego
    v = min((v for v in w.vehicles.values() if not v.is_ego and v.lane.left and not v.in_lane_change),
            key=lambda v: (v.x - e.x) ** 2 + (v.y - e.y) ** 2)
    if v.start_lane_change("left", w.map.lanes, 3.0):
        v.update_pose()
        w._rebuild_arrays()
        with w.perceived_view(None):
            o = w.vehicles[v.id]
            assert isinstance(o, Vehicle)
            assert o.lane.id != v.lane.id  # still matched to the lane it's physically in
            assert abs(o.d) < 0.5


def test_camera_view_filters_unseen():
    s = Session("city", "extreme", 3)
    w = s.world
    _run(s, 100)
    ids = s.rig.update(w)
    with w.perceived_view(ids):
        seen = set(w.vehicles) | set(w.peds) | set(w.actors)
    assert seen <= set(ids) | {w.ego.id}


def test_blinker_visible_but_plan_hidden():
    """A turn signal is what a camera sees; the pending manoeuvre and the driver's habits are not."""
    s = Session("highway", "normal", 7)
    w = s.world
    _run(s, 100)
    e = w.ego
    v = min((v for v in w.vehicles.values() if not v.is_ego and v.lane.left),
            key=lambda v: (v.x - e.x) ** 2 + (v.y - e.y) ** 2)
    v.blinker, v.pending_lc, v.signal_habit = "left", ("left", w.t + 1.0, 3.0, w.t + 5.0), 0.95
    with w.perceived_view(None):
        o = w.vehicles[v.id]
        assert o.blinker == "left"
        assert o.pending_lc is None and o.signal_habit == 0.0 and o.blinker_stuck is None
    assert v.pending_lc is not None


def test_lane_index_cache_not_stale_across_maps():
    """The behaviour model caches a drivable-lane index; it must follow the map, not a memory address."""
    from planner.agent_model import AgentModel
    am = AgentModel()
    for name in ("city", "highway", "city"):
        s = Session(name, "normal", 3)
        _run(s, 60)
        am.update(s.world, s.world.ego)  # must not raise


def test_proxy_is_an_allow_list():
    """An observation carries pose, size, speed, lamps and the lane the vehicle appears to be in — the
    driver's parameters are not on it at all (not neutralised: absent)."""
    s = Session("city", "extreme", 5)
    w = s.world
    _run(s, 150)
    with w.perceived_view(None):
        others = [v for v in w.vehicles.values() if not v.is_ego]
        assert others
        for o in others:
            assert isinstance(o, Vehicle)
            for name in ("v0", "T", "amax", "bcomf", "s0", "politeness", "a_cmd", "react", "seen_lead", "wx_fv"):
                assert not hasattr(o, name), name
            assert o.route == [] and o.yield_for == -1 and o.last_lane_id == ""
            _ = (o.x, o.y, o.h, o.v, o.a, o.length, o.width, o.kind, o.lane, o.s, o.d, o.d_dot, o.blinker)
        for p in w.peds.values():
            assert not hasattr(p, "speed")
        for a in w.actors.values():
            assert not hasattr(a, "d_rate") and not hasattr(a, "a_cmd")
    assert all(hasattr(v, "v0") for v in w.vehicles.values())  # ground truth untouched


def test_turn_in_mind_is_not_revealed_at_the_junction_mouth():
    """Turn paths leaving one approach lane start on top of each other: a car that has just entered the
    junction is reported on the same path whichever turn it is really making, and on its true path only
    once the paths have visibly separated."""
    w = World("city", "normal", 3)
    lanes = w.map.lanes
    fam = None
    for ln in lanes.values():
        sibs = w._turn_siblings(ln) if turn_path(ln) else ()
        if len(sibs) >= 2 and all(c.kind == "connector" and c.length > 12 for c in sibs):
            fam = sibs
            break
    assert fam is not None
    v = next(v for v in w.vehicles.values() if not v.is_ego and v.length < 6)
    w.ego.x, w.ego.y = fam[0].poly.at(0.0)[0] - 20.0, float(fam[0].poly.at(0.0)[1])

    def seen_on(conn, s_at):
        v.lane, v.s, v.d, v.lc_T, v.v = conn, s_at, 0.0, 0.0, 5.0
        v.update_pose(lanes)
        w._rebuild_arrays()
        with w.perceived_view(None):
            return w.vehicles[v.id].lane.id

    assert len({seen_on(c, 0.3) for c in fam}) == 1
    turning = [c for c in fam if c.movement in ("left", "right")]
    assert turning
    for c in turning:
        assert seen_on(c, 0.8 * c.length) == c.id


def _near_vehicle(w, moving=True):
    e = w.ego
    c = [v for v in w.vehicles.values() if not v.is_ego and (v.v > 4.0) == moving and v.d == 0.0
         and not turn_path(v.lane) and v.lane.length - v.s > 25.0 and math.hypot(v.x - e.x, v.y - e.y) < 120.0]
    return min(c, key=lambda v: math.hypot(v.x - e.x, v.y - e.y)) if c else None


def test_hidden_tracked_object_is_coasted_not_true():
    """Seen, then hidden for a moment: the planner gets the tracker's coasted estimate (last seen pose
    carried on at the last seen speed), not where the object really is now."""
    s = Session("highway", "normal", 5)
    w = s.world
    _run(s, 100)
    v = _near_vehicle(w)
    assert v is not None
    with w.perceived_view({v.id}, visible={v.id}):
        o = w.vehicles[v.id]
        x0, y0, v0, h0 = o.x, o.y, o.v, o.h
    t0 = w.t
    # out of sight it does something the cameras cannot know about: stands on the brakes
    for _ in range(16):
        w.t += 0.05
        v.s += max(v.v, 0.0) * 0.05
        v.v = max(0.0, v.v - 8.0 * 0.05)
    v.update_pose(w.map.lanes)
    w._rebuild_arrays()
    dt = w.t - t0
    with w.perceived_view({v.id}, visible=set()):
        o = w.vehicles[v.id]
        ex, ey = x0 + v0 * dt * math.cos(h0), y0 + v0 * dt * math.sin(h0)
        assert math.hypot(o.x - ex, o.y - ey) < 0.5 and abs(o.v - v0) < 1e-9
        assert math.hypot(o.x - v.x, o.y - v.y) > 1.5 and o.v > v.v + 1.0
        i = list(w.A_id).index(v.id)
        assert abs(w.A_x[i] - o.x) < 1e-9 and abs(w.A_v[i] - o.v) < 1e-9  # the arrays agree with it
    # tracked by the rig but never seen by us: not served at all
    u = next(u for u in w.vehicles.values() if not u.is_ego and u.id != v.id and u.id not in w._trk)
    with w.perceived_view({u.id}, visible=set()):
        assert u.id not in w.vehicles


def test_standing_time_is_what_was_watched():
    """How long a car has been standing is counted from when the cameras first saw it standing."""
    s = Session("city", "extreme", 3)
    w = s.world
    _run(s, 300)
    e = w.ego
    c = [v for v in w.vehicles.values() if not v.is_ego and v.v < 0.05 and v.stopped_since >= 0
         and w.t - v.stopped_since > 3.0 and math.hypot(v.x - e.x, v.y - e.y) < 150.0]
    if not c:
        pytest.skip("no standing vehicle near the ego in this run")
    v = c[0]
    w._trk.pop(v.id, None)
    with w.perceived_view({v.id}, visible={v.id}):
        assert w.vehicles[v.id].stopped_since == pytest.approx(w.t)
    w.t += 2.0
    with w.perceived_view({v.id}, visible={v.id}):
        assert w.vehicles[v.id].stopped_since == pytest.approx(w.t - 2.0)
    w.t -= 2.0


def test_history_only_from_what_was_seen():
    """The learned predictor's track history holds camera observations only: no points for an agent the
    cameras have not seen, none added while it is hidden, gone when the track is lost."""
    s = Session("city", "extreme", 3)
    w = s.world
    if getattr(w, "hist", None) is None:
        pytest.skip("no learned predictor in this checkout")
    ever = set()
    for _ in range(160):
        s.step()
        ever |= set(s.rig.visible)
        assert set(w.hist.data) <= set(s.rig.tracked) | {w.ego.id}
    assert set(w.hist.data) <= ever | {w.ego.id}
    unseen = [v.id for v in w.vehicles.values() if not v.is_ego and v.id not in ever]
    assert unseen and not any(i in w.hist.data for i in unseen)


def test_slip_estimate_is_silent_far_from_the_limit():
    """Gentle driving must not reveal the road's grip; working the tyres hard does."""
    w = World("city", "normal", 3, weather="snow")
    e = w.ego
    mu = w.weather.mu_at(e.x, e.y)
    e.v, e.a = 8.0, 0.25 * mu * 9.81
    assert w.slip_measurement() is None
    e.a = -0.25 * mu * 9.81
    assert w.slip_measurement() is None
    e.a = -0.9 * mu * 9.81
    got = [w.slip_measurement() for _ in range(40)]
    assert all(g is not None and g >= 0.9 * mu - 1e-9 for g in got)
    assert abs(sum(got) / len(got) - mu) < 0.08


@pytest.mark.parametrize("kind", ["car", "bus", "bike"])
def test_sideways_speed_seen_is_the_sideways_speed_of_the_body(kind):
    """Whatever the kind of vehicle and however it steers, the lateral speed the brain is given is how
    fast the middle of its body really moves across the road — not half of it, not twice."""
    w = World("highway", "off", 1)
    lanes = w.map.lanes
    ln = next(l for l in lanes.values() if l.right and l.left and l.length > 300 and not turn_path(l))
    veh = w._make_vehicle(ln, 40.0, 9.0, kind)
    veh.d = veh.d_dot = veh.d_bias = 0.0
    veh.update_pose(lanes)
    assert veh.start_lane_change("left", lanes, 3.0)
    dt, worst, peak = 0.05, 0.0, 0.0
    lat0 = ln.poly.project(veh.x, veh.y)[1]
    for _ in range(int(6.0 / dt)):
        veh.s += veh.v * dt
        veh.step_lateral(dt)
        veh.update_pose(lanes)
        lat = ln.poly.project(veh.x, veh.y)[1]
        true_rate, lat0 = (lat - lat0) / dt, lat
        seen = w._observe_vehicle(veh).d_dot
        worst, peak = max(worst, abs(seen - true_rate)), max(peak, abs(true_rate))
    assert peak > 0.8, peak  # it did move over
    assert worst < 0.12, (kind, worst, peak)
