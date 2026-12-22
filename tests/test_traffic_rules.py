"""What every simulated driver must do (merge order, permissive lefts, keeping the box clear, making room
for a turn signal) — and that nothing is ever taken off the road quietly."""
import math

import pytest

from sim.agents import DIMS, Actor
from sim.geometry import Polyline
from sim.world import World, turn_path


def _bare(map_name="city", seed=3):
    """A world with the ego parked and nobody else: situations are built by hand."""
    w = World(map_name, "off", seed)
    w.cfg = dict(w.cfg, cars=0, bikes=0, peds=0)
    for k in [k for k, v in w.vehicles.items() if not v.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    w.ego.v = w.ego.a = w.ego.a_cmd = 0.0
    w._rebuild_occ()
    w._rebuild_arrays()
    return w


def _car(w, lane, s, v, kind="car"):
    veh = w._make_vehicle(lane, s, v, kind)
    veh.cutin, veh.runner, veh.blinker, veh.blinker_stuck = False, "", None, None
    veh.update_pose(w.map.lanes)
    w._rebuild_occ()
    w._rebuild_arrays()
    return veh


def _far(w, lane, r=120.0):
    x, y, _ = lane.poly.at(0.0)
    return math.hypot(float(x) - w.ego.x, float(y) - w.ego.y) > r


def _run(w, secs):
    for _ in range(int(secs / 0.05)):
        w.step()


def test_converging_turn_paths_take_turns():
    """Two turn paths join the same lane: whoever is nearer the joining point goes first, the other falls
    in behind — decided before the bodies meet, by exactly one of the two."""
    w = _bare()
    lanes = w.map.lanes
    pair = None
    for m in lanes.values():
        ps = [lanes[p] for p in m.predecessors if lanes[p].kind == "connector" and lanes[p].length > 22]
        if m.kind != "drive" or len(ps) < 2 or not _far(w, m) or ps[0].predecessors == ps[1].predecessors:
            continue
        # both a few car lengths short of the joining point, far enough apart not to touch yet
        (x1, y1, _), (x2, y2, _) = ps[0].poly.at(ps[0].length - 16.0), ps[1].poly.at(ps[1].length - 18.0)
        if math.hypot(float(x1) - float(x2), float(y1) - float(y2)) > 6.0:
            pair = (ps[0], ps[1], m)
            break
    assert pair is not None
    p1, p2, m = pair
    a = _car(w, p1, p1.length - 16.0, 5.0)
    b = _car(w, p2, p2.length - 18.0, 5.0)
    w._ensure_route(a)
    w._ensure_route(b)
    la, lb = w._merge_leader(a), w._merge_leader(b)
    assert la is None and lb is not None and lb[1] is a  # a is nearer: b follows it, not the other way
    _run(w, 12.0)
    assert not w.npc_collision_log
    assert a.lane.id != p1.id and b.lane.id != p2.id  # both got through
    assert a.id in w.vehicles and b.id in w.vehicles


def _permissive_left(w):
    for ln in w.map.lanes.values():
        if ln.signal is not None and ln.phase and ln.phase.endswith("_left") and w.left_conflicts(ln.id) \
                and _far(w, ln):
            sig = w.map.signals[ln.signal]
            fresh = late = None
            for i in range(0, 4000):
                t = i * 0.1
                if sig.color(ln.phase, t) == "FY":
                    el = sig.phase_at(t)[1]
                    if el < 1.5 and fresh is None:
                        fresh = t
                    if el > 8.0 and late is None:
                        late = t
            if fresh is not None and late is not None:
                return ln, fresh, late
    return None


def test_oncoming_queue_released_by_green_counts_as_coming():
    """A permissive left must not read a standing oncoming queue as 'nobody coming' when that queue has
    just been given its green: it is about to pull away (distance / speed says never)."""
    w = _bare()
    got = _permissive_left(w)
    if got is None:
        pytest.skip("no permissive left on this map")
    ln, fresh, late = got
    lanes = w.map.lanes
    _, _, cid, sc = w.left_conflicts(ln.id)[0]
    p = lanes[lanes[cid].predecessors[0]]
    q = _car(w, p, p.length - 3.0, 0.0)
    # their green has just come up; the queue has stood through the red
    w.t = fresh
    q.stopped_since = w.t - 30.0
    eta = w.oncoming_eta(ln.id)
    assert eta < 10.0
    assert eta < (sc + 3.0) / 1.0  # sooner than crawling there at 1 m/s
    # well into their green and it still has not moved: held up by something, not coming
    w.t = late
    q.stopped_since = w.t - 30.0
    assert w.oncoming_eta(ln.id) == math.inf
    # moving towards us: always counted
    q.v, q.stopped_since = 8.0, -1.0
    assert w.oncoming_eta(ln.id) < 5.0


def test_arrival_time_of_a_vehicle_pulling_away():
    assert World.arrive_time(20.0, 0.0) == pytest.approx(math.sqrt(2 * 20.0 / 1.8))
    assert World.arrive_time(26.0, 13.0) == pytest.approx(2.0)
    assert World.arrive_time(0.0, 0.0) == 0.0


def test_keep_the_box_clear():
    """No room beyond the junction: a driver holds at the line instead of stopping in the box."""
    w = _bare()
    lanes = w.map.lanes
    conn = next(c for c in lanes.values() if c.kind == "connector" and c.movement == "straight" and _far(w, c)
                and lanes[c.successors[0]].length > 40 and lanes[c.predecessors[0]].length > 40)
    ap, ex = lanes[conn.predecessors[0]], lanes[conn.successors[0]]
    v = _car(w, ap, ap.length - 15.0, 6.0)
    assert not w._exit_blocked(v, conn)
    blk = _car(w, ex, 3.0, 0.0)
    blk.stall_until = 1e9
    blk.stopped_since = w.t - 10.0
    assert w._exit_blocked(v, conn)
    v.route = [conn.id, ex.id]
    _run(w, 12.0)
    assert v.lane.id == ap.id and v.v < 0.2  # waiting at the line, not in the junction
    assert not w.npc_collision_log


def test_standing_vehicle_is_never_removed_and_deadlock_is_reported():
    """A vehicle stuck for minutes stays on the road; the deadlock is logged with what blocks it."""
    w = _bare()
    lanes = w.map.lanes
    ln = next(l for l in lanes.values() if l.kind == "drive" and l.length > 120 and _far(w, l)
              and l.signal is None)
    row = [ln] + [lanes[i] for i in (ln.left, ln.right) if i]
    for r in row:  # something lying across the whole carriageway
        x, y, h = (float(u) for u in r.poly.at(0.5 * r.length))
        path = Polyline([(x, y), (x + math.cos(h), y + math.sin(h))])
        L, W = DIMS["debris"]
        ac = Actor(w._id(), "debris", path, 0.0, 0.0, length=L, width=3.0)
        ac.update_pose()
        w.actors[ac.id] = ac
    v = _car(w, ln, 0.5 * ln.length - 25.0, 6.0)
    _run(w, 100.0)
    assert v.id in w.vehicles and not v.dead  # (it used to vanish after 90 s)
    assert v.v < 0.1 and w.t - v.stopped_since > 80.0
    rec = [g for g in w.gridlock if g["id"] == v.id]
    assert rec and rec[0]["why"] == "object" and w.gridlock_count >= 1
    assert not w.npc_collision_log


def _two_lanes(w):
    lanes = w.map.lanes
    for ln in lanes.values():
        if ln.kind == "drive" and ln.left and ln.length > 150 and _far(w, ln) and lanes[ln.left].kind == "drive":
            return ln, lanes[ln.left]
    raise AssertionError("no two-lane road")


def test_drivers_react_to_a_turn_signal_beside_them():
    """Indicator on for a moment, vehicle just ahead in the next lane: some ease off, most at least do
    not close the gap, a few take no notice — a trait of the driver, the same every time in one run."""
    w = _bare("highway", 5)
    ln, left = _two_lanes(w)
    me = _car(w, ln, 60.0, 14.0)
    o = _car(w, left, 60.0 * left.length / ln.length + 9.0, 14.0)
    me.v0 = 30.0
    o.blinker, o.blink_on, o.blink_t = "right", "right", w.t - 2.0
    kinds = {"ease": 0, "hold": 0, "ignore": 0}
    first = []
    for i in range(1000, 1400):
        me.id, me.sig_for = i, -1
        lim = w._signal_courtesy(me)
        first.append(lim)
        kinds["ignore" if lim == math.inf else "hold" if lim == 0.0 else "ease"] += 1
        assert lim == math.inf or lim <= 0.0
    assert 0.2 < kinds["ease"] / 400 < 0.5 and 0.35 < kinds["hold"] / 400 < 0.65 and 0.05 < kinds["ignore"] / 400 < 0.25
    again = []
    for i in range(1000, 1400):
        me.id, me.sig_for = i, -1
        again.append(w._signal_courtesy(me))
    assert again == first
    # only just switched on, or the signaller is behind us, or signalling away from us: no reaction
    polite = next(i for i in range(1000, 1400) if first[i - 1000] < 0.0)
    me.id, me.sig_for = polite, -1
    o.blink_t = w.t - 0.1
    assert w._signal_courtesy(me) == math.inf
    o.blink_t = w.t - 2.0
    o.blinker = "left"
    assert w._signal_courtesy(me) == math.inf
    o.blinker = "right"
    o.s = me.s * left.length / ln.length - 9.0
    w._rebuild_occ()
    assert w._signal_courtesy(me) == math.inf
    # patience: the room is not used for a long time -> no more notice of that vehicle
    o.s = me.s * left.length / ln.length + 9.0
    w._rebuild_occ()
    me.sig_for = -1
    assert w._signal_courtesy(me) < 0.0
    w.t += 9.0
    assert w._signal_courtesy(me) == math.inf


def test_nobody_accelerates_into_a_vehicle_moving_over():
    w = _bare("highway", 5)
    ln, left = _two_lanes(w)
    me = _car(w, ln, 60.0, 14.0)
    me.v0 = 30.0
    o = _car(w, left, 60.0 * left.length / ln.length + 8.0, 14.0)
    assert o.start_lane_change("right", w.map.lanes, 3.5)
    for _ in range(4):
        o.step_lateral(0.05)
    o.update_pose(w.map.lanes)
    w._rebuild_occ()
    w._rebuild_arrays()
    assert o.lane is ln and abs(o.d) > 2.0  # barely started: its body is still in the other lane
    for i in range(1000, 1200):
        me.id = i
        assert w._signal_courtesy(me) <= 0.0


def _hook_site(w):
    """A right turn at a signalled junction whose path crosses a straight-on bike path."""
    lanes = w.map.lanes
    for c in lanes.values():
        if not (turn_path(c) and c.movement == "right" and c.control is None and c.signal is not None and _far(w, c)):
            continue
        for s0, s1, cid, _ in w.conflicts(c.id):
            b = lanes[cid]
            if b.kind == "bike" and b.movement == "straight" and not (set(b.successors) & set(c.successors)):
                r = next(((q0, q1) for q0, q1, qid, _ in w.conflicts(cid) if qid == c.id), None)
                if r is not None:
                    return c, b, s0, r
    raise AssertionError("no right turn across a bike path")


def test_through_traffic_holds_short_of_a_vehicle_turning_across():
    """A car that has started its turn stands with its nose across the bike path: the cyclist coming up
    beside it stops short of the shared space (not wedged against its door), and goes once it is gone."""
    w = _bare()
    lanes = w.map.lanes
    c, b, s0, (q0, q1) = _hook_site(w)
    was = w.signal_color(b)
    for _ in range(4000):  # a fresh green for both
        w.step()
        now = w.signal_color(b)
        if now == "G" and was != "G":
            break
        was = now
    car = _car(w, c, max(0.5, s0 + 2.0 - 2.25), 0.0)  # nose ~2 m into the shared space
    car.stall_until = 1e9
    pre = lanes[b.predecessors[0]]
    bike = _car(w, pre, pre.length - 14.0, 5.0, "bike")
    bike.route = [b.id]
    at = pre.length - bike.s - bike.length / 2
    hd = w._path_taken(bike, b, at)
    assert hd is not None and abs(hd - (at + q0 - 1.0)) < 1e-6
    x0, y0 = bike.x, bike.y
    _run(w, 7.0)
    assert bike.v < 0.3 and not w.npc_collision_log
    nose = (bike.s if bike.lane.id == b.id else bike.s - pre.length) + bike.length / 2
    assert nose <= q0 + 0.2, "stopped inside the shared space"
    assert math.hypot(bike.x - x0, bike.y - y0) > 6.0, "stopped far too early"
    # the turner gets going again: the cyclist follows on, nobody is stuck
    car.stall_until = -1.0
    x1, y1 = bike.x, bike.y
    _run(w, 12.0)
    assert not w.npc_collision_log
    assert bike.id not in w.vehicles or math.hypot(bike.x - x1, bike.y - y1) > 6.0
    # a vehicle that is through the shared space is nobody's business
    w2 = _bare()
    c, b, s0, (q0, q1) = _hook_site(w2)
    lanes = w2.map.lanes
    _car(w2, lanes[c.successors[0]], 10.0, 0.0)
    pre = lanes[b.predecessors[0]]
    bike = _car(w2, pre, pre.length - 14.0, 5.0, "bike")
    assert w2._path_taken(bike, b, pre.length - bike.s - bike.length / 2) is None


def test_long_vehicle_changing_lanes_at_a_crawl_does_not_swing_out():
    """At a crawl a vehicle moves over the way it steers: the front goes first and the rest follows it
    round. A bus turns far less sharply than a car doing the same, and nothing of it swings out of the
    strip between where it was and where it is going: not the nose past the new lane, not the tail back
    over the side of the old one."""
    w = _bare("highway", 5)
    ln, _ = _two_lanes(w)
    worst = {}
    for kind in ("bus", "car"):
        veh = _car(w, ln, 60.0, 3.0, kind)
        assert veh.start_lane_change("left", w.map.lanes, 4.0)
        sep = (ln.width + veh.lane.width) / 2
        m, left, right = 0.0, 9.0, -9.0
        for _ in range(400):
            veh.s += veh.v * 0.05
            veh.step_lateral(0.05)
            veh.update_pose(w.map.lanes)
            hl = float(veh.lane.poly.at(veh.s)[2])
            m = max(m, abs((veh.h - hl + math.pi) % (2 * math.pi) - math.pi))
            c, sn = math.cos(veh.h), math.sin(veh.h)
            for fwd in (-0.5 * veh.length, 0.5 * veh.length):
                for side in (-0.5 * veh.width, 0.5 * veh.width):
                    lat = ln.poly.project(veh.x + fwd * c - side * sn, veh.y + fwd * sn + side * c)[1]
                    left, right = min(left, lat), max(right, lat)
        assert not veh.in_lane_change and veh.d == 0.0  # it does get there
        assert left > -sep - veh.width / 2 - 0.3, (kind, left)  # no corner beyond where it ends up
        assert right < veh.width / 2 + 0.05, (kind, right)  # and none back over the side it left from
        worst[kind] = m
        del w.vehicles[veh.id]
    assert worst["bus"] < 0.25 < worst["car"] < 0.5
