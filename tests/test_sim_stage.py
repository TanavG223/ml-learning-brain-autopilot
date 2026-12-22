"""The simulation's own stage management — the things a watcher catches when they go wrong:
people appearing or vanishing in the car's view, a "deadlock" that is only a long red light, a bus that
sweeps its flank over the kerb where people wait, a car pulling out into the corner of the bus it stands
behind, a car created at speed behind someone already crossing, a jaywalker waiting for ever for the
traffic on the bridge overhead, a car swinging its nose out faster than any car can turn, a bus poking
its nose over the centre line at the end of a lane change, a driver pulling out into a car that came
alongside after it had decided to go, someone stepping off the kerb under a bus that had only paused
half-way round the corner."""
import math
from types import SimpleNamespace

import pytest

from sim.agents import DIMS, Ped
from safety.checks import body_gap
from sim.geometry import obb_overlap
from sim.maps.osm import available
from sim.world import World, turn_path

CITY = "osm:queen_city"


def _bare(map_name=CITY, seed=3, weather="clear"):
    """A world with the ego parked and nobody else: situations are built by hand."""
    if map_name.removeprefix("osm:") not in available():
        pytest.skip(f"no OSM extract for {map_name} (datasets/ is not in git)")
    w = World(map_name, "off", seed, weather=weather)
    w.cfg = dict(w.cfg, cars=0, bikes=0, peds=0)
    w._bubble = None  # (on a whole-city map traffic only lives around the ego: here it stays where it is put)
    for k in [k for k, v in w.vehicles.items() if not v.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    w.ego.v = w.ego.a = w.ego.a_cmd = 0.0
    w._rebuild_occ()
    w._rebuild_arrays()
    return w


def _veh(w, lane, s, v, kind="car"):
    veh = w._make_vehicle(lane, s, v, kind)
    veh.cutin, veh.runner, veh.blinker, veh.blinker_stuck = False, "", None, None
    veh.stall_until = -1.0
    veh.update_pose(w.map.lanes)
    w._rebuild_occ()
    w._rebuild_arrays()
    return veh


def _far(w, lane, r=150.0):
    x, y, _ = lane.poly.at(lane.length / 2)
    return math.hypot(float(x) - w.ego.x, float(y) - w.ego.y) > r


def _touch(a, b, grow=0.0):
    return obb_overlap((a.x, a.y, a.h, a.length + grow, a.width + grow), (b.x, b.y, b.h, b.length + grow, b.width + grow))


# ------------------------------------------------------------------ people join and leave out of sight
@pytest.mark.parametrize("map_name,stress", [(CITY, "rush_hour"), ("city", "normal")])
def test_people_join_and_leave_the_scene_out_of_camera_range(map_name, stress):
    w = World(map_name, stress, 5)
    w.ego.v = w.ego.a = w.ego.a_cmd = 0.0
    ego = w.ego
    for p in w.peds.values():
        p.legs_left = 1  # everybody is on their last leg: they all want to leave
    seen = {p.id: (p.x, p.y, p.crashed_at) for p in w.peds.values()}
    born, gone = [], []
    for _ in range(int(40.0 / 0.05)):
        w.step()
        now = {p.id: (p.x, p.y, p.crashed_at) for p in w.peds.values()}
        for i, (x, y, _) in now.items():
            if i not in seen:
                born.append(math.hypot(x - ego.x, y - ego.y))
        for i, (x, y, crashed) in seen.items():
            if i not in now and crashed < 0:
                gone.append(math.hypot(x - ego.x, y - ego.y))
        seen = now
    assert born and gone  # the scene does turn over
    # the front camera makes a person out to about 92 m; nobody pops up or vanishes anywhere near that
    assert min(born) > World.STAGE_M - 0.5
    assert min(gone) > World.STAGE_M - 0.5


# ------------------------------------------------------------------ a long wait is not a deadlock
def _signal_head(w, movement="straight"):
    """A car standing at the stop line of a signalised approach, far from the ego: (car, turn path)."""
    lanes = w.map.lanes
    for ln in lanes.values():
        if turn_path(ln) or ln.kind != "drive" or ln.is_bike or ln.length < 40 or not _far(w, ln):
            continue
        cs = [lanes[q] for q in ln.successors if lanes[q].signal is not None and lanes[q].movement == movement]
        if cs:
            car = _veh(w, ln, ln.length - DIMS["car"][0] / 2 - 2.0, 0.0)
            car.route = [cs[0].id]
            car.stopped_since = w.t
            return car, cs[0]
    raise AssertionError("no signalised approach on this map")


def _stand(w, car, secs):
    """Time passes with the car standing where it is (only the clock and the deadlock check run)."""
    recs = []
    n0 = len(w.gridlock)
    for _ in range(int(secs / 2.0)):
        w.t += 2.0
        w.tick += 40
        car.v = 0.0
        w._check_gridlock()
        recs = w.gridlock[n0:]
        if recs:
            break
    return recs


def test_standing_through_red_lights_is_not_a_deadlock_until_it_was_free_to_go_for_a_minute():
    w = _bare("city")
    car, conn = _signal_head(w)
    sig = w.map.signals[conn.signal]
    recs = _stand(w, car, 400.0)
    assert recs, "a car that never moves through three greens is stuck, and must be reported"
    r = recs[0]
    assert r["id"] == car.id and r["free_s"] >= World.GRIDLOCK_S
    # well over a minute of that was red: the old rule (a minute standing, however much of it at a red
    # light) cried deadlock on the first green
    assert r["stopped_s"] > r["free_s"] + sig.cycle


def test_a_left_turn_that_waits_out_the_flashing_arrow_and_the_next_red_is_not_a_deadlock():
    """Rush hour: no gap in the oncoming traffic for the whole flashing yellow arrow, then red again, then
    the green arrow — over a minute at the line, every second of it legal. Nothing to report until the
    car has had a full minute's worth of chances."""
    w = _bare("city")
    car, conn = _signal_head(w, "left")
    sig = w.map.signals[conn.signal]
    assert _stand(w, car, sig.cycle) == []  # one whole cycle at the line: red, flashing arrow, red, arrow
    assert w._free_wait.get(car.id, 0.0) < World.GRIDLOCK_S


def test_standing_a_minute_in_the_middle_of_a_block_is_reported_as_before():
    w = _bare("city")
    lanes = w.map.lanes
    ln = next(l for l in lanes.values() if l.kind == "drive" and not l.is_bike and l.length > 80 and _far(w, l))
    car = _veh(w, ln, ln.length / 2, 0.0)
    car.stopped_since = w.t
    recs = _stand(w, car, 70.0)
    assert recs and recs[0]["id"] == car.id and recs[0]["why"] == "mid_block"
    assert World.GRIDLOCK_S <= recs[0]["stopped_s"] <= World.GRIDLOCK_S + 4.0


# ------------------------------------------------------------------ long vehicles and tight corners
def _tight_choice(w, kind):
    """A lane that gives a vehicle of this kind the choice between a turn it fits and one it does not."""
    L, W = DIMS[kind]
    lanes = w.map.lanes
    for ln in lanes.values():
        if turn_path(ln) or ln.kind != "drive" or ln.is_bike or len(ln.successors) < 2:
            continue
        fits = [w._long_fits(L, W, lanes[q]) for q in ln.successors]
        if any(fits) and not all(fits):
            return ln
    raise AssertionError("no such lane")


def test_cars_fit_every_turn_and_buses_do_not_fit_tight_corners():
    w = _bare()
    lanes = w.map.lanes
    rights = [c for c in lanes.values() if c.kind == "connector" and c.movement == "right"]
    assert rights
    assert all(w._long_fits(*DIMS["car"], c) for c in rights)
    tight = [c for c in rights if not w._long_fits(*DIMS["bus"], c)]
    assert len(tight) > len(rights) // 2  # a 12 m bus cannot round a 6 m corner without mounting the kerb
    straights = [c for c in lanes.values() if c.kind == "connector" and c.movement == "straight"]
    assert sum(w._long_fits(*DIMS["bus"], c) for c in straights) > 0.95 * len(straights)


@pytest.mark.parametrize("kind", ["bus", "truck"])
def test_a_long_vehicle_takes_the_turn_it_fits_when_the_road_gives_it_the_choice(kind):
    w = _bare()
    lanes = w.map.lanes
    ln = _tight_choice(w, kind)
    veh = _veh(w, ln, ln.length / 2, 5.0, kind)
    took = set()
    for _ in range(200):
        veh.route = []
        w._ensure_route(veh)
        took.add(veh.route[0])
    assert took and all(w._long_fits(veh.length, veh.width, lanes[q]) for q in took)
    car = _veh(w, ln, ln.length / 2 - 15.0, 5.0, "car")
    took = set()
    for _ in range(300):
        car.route = []
        w._ensure_route(car)
        took.add(car.route[0])
    assert any(not w._long_fits(*DIMS[kind], lanes[q]) for q in took)  # a car goes any way it likes


def test_no_bus_or_truck_starts_out_in_a_lane_it_could_only_leave_over_a_kerb():
    w = _bare()
    lanes = w.map.lanes
    forced = [l for l in lanes.values() if not turn_path(l) and l.kind == "drive" and not l.is_bike
              and l.successors and not w._long_way_on(*DIMS["bus"], l)
              and not w._long_way_on(*DIMS["truck"], l) and l.length > 30]
    assert forced
    kinds = set()
    for ln in forced[:6]:
        for _ in range(80):
            v = w._make_vehicle(ln, ln.length / 2, 5.0)
            kinds.add(v.kind)
            del w.vehicles[v.id]
    assert kinds == {"car"}
    free = next(l for l in lanes.values() if not turn_path(l) and l.kind == "drive" and not l.is_bike
                and l.successors and w._long_way_on(*DIMS["bus"], l) and not l.freeway)
    kinds = set()
    for _ in range(400):
        v = w._make_vehicle(free, free.length / 2, 5.0)
        kinds.add(v.kind)
        del w.vehicles[v.id]
    assert {"car", "truck", "bus"} <= kinds  # elsewhere the mix of traffic is what it was


def _green_from(sig, key, t_from, need=30.0):
    """A moment from which the light for `key` has just turned green."""
    t = t_from
    while t < t_from + 3 * sig.cycle:
        if sig.color(key, t) == "G" and sig.color(key, t - 0.5) != "G":
            return t
        t += 0.5
    raise AssertionError("never green")


def test_someone_at_the_kerb_steps_back_for_a_bus_that_has_to_round_their_corner():
    """A bus in a right-turn-only lane has no other way on. Its body sweeps the corner where someone is
    waiting for their light: it does not drive over them, and the two do not stand each other off for a
    minute and a half either (truck / pedestrian standoff of 82 s on the designed city, rush hour, rain) —
    the person steps back from the kerb, the bus goes round, the person comes back."""
    w = _bare()
    m, lanes = w.map, w.map.lanes
    L, W = DIMS["bus"]
    found = None
    for ln in lanes.values():
        if turn_path(ln) or ln.kind != "drive" or ln.is_bike or ln.length < 45 or not _far(w, ln):
            continue
        if len(ln.successors) != 1:
            continue
        conn = lanes[ln.successors[0]]
        if conn.movement != "right" or conn.signal is None or w._long_fits(L, W, conn):
            continue
        cx, cy, _ = conn.poly.at(conn.length / 2)
        node = min(m.ped_nodes, key=lambda k: (m.ped_nodes[k][0] - float(cx)) ** 2 + (m.ped_nodes[k][1] - float(cy)) ** 2)
        sig = m.signals[conn.signal]
        t0 = _green_from(sig, conn.phase, 20.0)
        for far, info in m.ped_graph.get(node, ()):
            if info.get("type") != "cross" or info["cw"].signal != conn.signal:
                continue
            if all(sig.walk(info["cw"].walk_group, t0 + k) == "DW" for k in range(0, 22, 2)):
                found = (ln, conn, node, far, info["cw"], t0)
                break
        if found:
            break
    assert found, "no right-turn-only lane with a signalised corner on the designed city"
    ln, conn, node, far, cw, t0 = found
    w.t = t0
    nx, ny = m.ped_nodes[node]
    p = Ped(w._id(), nx, ny, node)
    fx, fy = m.ped_nodes[far]
    p.waypoints = [("gate_cw", cw), ("go", fx, fy, m.ped_z.get(far, 0.0)), ("node", far)]
    p.target_node, p.legs_left, p.z = node, 99, m.ped_z.get(node, 0.0)
    w.peds[p.id] = p
    bus = _veh(w, ln, ln.length - 22.0, 4.0, "bus")
    bus.route = [conn.id]
    w._rebuild_arrays()
    stepped_back, nearest, t_round = False, 9.0, None
    for _ in range(int(40.0 / 0.05)):
        w.step()
        assert p.crashed_at < 0 and bus.crashed_at < 0 and not _touch(bus, p), f"the bus hit them at t={w.t - t0:.1f}"
        stepped_back |= p.room_for == bus.id
        if bus.lane is not ln and bus.lane is not conn and t_round is None:
            t_round = w.t - t0
        if t_round is not None and p.room_for < 0:
            break
    assert stepped_back, "nobody had to give way: this corner does not test the rule"
    assert t_round is not None and t_round < 30.0, "the bus never got round the corner"
    assert p.room_for < 0 and w.npc_collisions == 0
    assert w.gridlock == []


# ------------------------------------------------------------------ pulling out from behind a stopped vehicle
def test_room_to_pull_out():
    w = _bare("city")
    lanes = w.map.lanes
    ln = next(l for l in lanes.values() if l.kind == "drive" and not l.is_bike and l.length > 80 and _far(w, l))
    bus = _veh(w, ln, 60.0, 0.0, "bus")
    car = _veh(w, ln, 40.0, 0.0)
    room = w._room_to_pull_out
    assert not room(car, 3.0, 0.0, bus, 3.0)  # standing right behind it: the nose would meet its corner
    assert not room(car, 8.0, 0.0, bus, 3.0)  # ...and from here the front would clear it but the rear would not
    assert room(car, 11.0, 0.0, bus, 3.0)
    car.v = 10.0
    assert room(car, 8.0, 9.5, bus, 3.0)  # both rolling at the same speed: the gap stays
    assert not room(car, 15.0, 0.0, bus, 3.0)  # closing on a standing one at speed: 20 m gone before it is clear
    assert room(car, 25.0, 0.0, bus, 3.0)
    assert room(car, None, 0.0, None, 3.0)


def _clearance(a, b):
    """Smallest distance between two bodies (m; -1 = they overlap)."""
    if _touch(a, b):
        return -1.0
    lo, hi = 0.0, 4.0
    for _ in range(12):
        mid = (lo + hi) / 2
        if obb_overlap((a.x, a.y, a.h, a.length + 2 * mid, a.width + 2 * mid), (b.x, b.y, b.h, b.length, b.width)):
            hi = mid
        else:
            lo = mid
    return lo


@pytest.mark.parametrize("kind,obstacle,v0,dur", [("car", "car", 0.0, 3.0), ("car", "bus", 4.0, 3.0), ("car", "bus", 0.0, 2.2),
                                                   ("truck", "bus", 0.0, 4.5), ("bus", "car", 0.0, 4.5), ("bus", "bus", 4.0, 4.5)])
def test_where_the_rule_says_there_is_room_the_whole_body_really_clears(kind, obstacle, v0, dur):
    """The rule is a formula; what matters is the body. From the shortest gap the rule accepts, steer out
    round the standing vehicle and measure: nothing may come nearer than a hand's width — the front on the
    way out, the flank as it goes by, the rear that follows the front round a wheelbase later."""
    w = _bare()
    ln = _two_lane_stretch(w)
    lanes = w.map.lanes
    obst = _veh(w, ln, 90.0, 0.0, obstacle)
    obst.scripted = True
    me = _veh(w, ln, 30.0, v0, kind)
    gap = next(g / 2 for g in range(2, 120) if w._room_to_pull_out(me, g / 2, 0.0, obst, dur))
    me.s = 90.0 - (obst.length + me.length) / 2 - gap
    me.scripted = True  # (driven by hand: the lane change is forced, nothing else holds it back)
    me.update_pose(lanes)
    w._rebuild_occ()
    assert me.start_lane_change("left", lanes, dur)
    worst = 9.0
    for _ in range(int(40.0 / 0.05)):
        me.a_cmd = 1.4 if me.v < 6.0 else 0.0
        w.step()
        worst = min(worst, _clearance(me, obst))
        if me.s - me.length / 2 > 90.0 + obst.length / 2 + 2.0 and me.lc_T == 0.0:
            break
    assert me.lc_T == 0.0, "never got round it"
    assert worst > 0.2, f"{kind} from {gap} m behind a standing {obstacle}: came within {worst:.2f} m of it"
    assert gap < 26.0, "a rule that asks for more road than a bus is long, twice over, is no rule"


# ------------------------------------------------------------------ steering across a lane
def _corners(veh, lane):
    """Lateral position of the four corners across `lane` (+right of its centre): front-left, front-right,
    rear-left, rear-right."""
    c, sn = math.cos(veh.h), math.sin(veh.h)
    out = []
    for fwd in (0.5, -0.5):
        for left in (0.5, -0.5):
            x = veh.x + fwd * veh.length * c - left * veh.width * sn
            y = veh.y + fwd * veh.length * sn + left * veh.width * c
            out.append(float(lane.poly.project(x, y)[1]))
    return out


@pytest.mark.parametrize("kind,v0,acc,dur", [("car", 0.0, 1.4, 2.2), ("car", 12.0, 0.0, 3.0), ("truck", 5.0, 0.5, 4.5),
                                              ("bus", 8.3, 0.0, 4.5), ("bus", 0.0, 1.0, 4.5)])
def test_a_vehicle_moving_over_leads_with_its_front_and_the_rest_follows(kind, v0, acc, dur):
    """Two crashes on the designed city came from how a body was placed while it steered across a lane. A
    car pulling out from a standstill had its nose 1.6 m into the next lane half a second after it began
    to roll (a car turns only as fast as it rolls: it hit the car that was passing). A bus finishing a
    lane change had its nose 0.4 m past the far edge of the lane it was taking — over the centre line,
    into a bus coming the other way. A steered vehicle does neither: the front goes where the wheels
    point, the rear is pulled in after it; nothing swings out behind, nothing overshoots in front."""
    w = _bare()
    ln = _two_lane_stretch(w)
    lanes = w.map.lanes
    veh = _veh(w, ln, 20.0, v0, kind)
    veh.scripted = True
    side0 = max(_corners(veh, ln)) # its right side before it starts (across its own lane)
    assert veh.start_lane_change("left", lanes, dur)
    new = veh.lane
    sep = abs(veh.lc_d0)
    wb = veh.length - 2.0
    prev_yaw, turned, t = 0.0, 0.0, 0.0
    while (veh.lc_T > 0.0 or veh.lc_yaw != 0.0) and t < 60.0:
        veh.a_cmd = acc if veh.v < 14.0 else 0.0
        v_before = veh.v
        w.step()
        t += 0.05
        cs = _corners(veh, new)
        assert min(cs) > -(veh.width / 2 + 0.3), f"t={t:.2f}: {-min(cs) - veh.width / 2:.2f} m past where it ends up"
        assert max(cs) < sep + side0 + 0.3, f"t={t:.2f}: the tail swung {max(cs) - sep - side0:.2f} m out behind"
        # it turns no tighter than its wheels can be turned (27 degrees): about a 6 m circle for a car
        assert abs(veh.lc_yaw - prev_yaw) <= 0.46 * max(veh.v, v_before) * 0.05 / wb + 1e-9
        assert abs(veh.lc_yaw) < 0.5
        turned = max(turned, abs(veh.lc_yaw))
        prev_yaw = veh.lc_yaw
    assert veh.lc_T == 0.0 and veh.lc_yaw == 0.0 and veh.d == 0.0, "it never straightened up in the new lane"
    assert max(abs(c) for c in _corners(veh, new)) < veh.width / 2 + 0.05
    assert turned > 0.03, "it crabbed across without turning at all"


def _three_lane_stretch(w):
    lanes = w.map.lanes
    for ln in lanes.values():
        if ln.kind != "drive" or ln.is_bike or turn_path(ln) or ln.signal is not None or not ln.left:
            continue
        mid = lanes[ln.left]
        if ln.length > 140 and ln.lc_ok_until > 120 and mid.left and mid.lc_ok_until > 120 and _far(w, ln) \
                and all(not lanes[q].is_bike and lanes[q].kind == "drive" and lanes[q].successors for q in (ln.left, mid.left)):
            return ln
    raise AssertionError("no three-lane stretch")


def _pull_out_as_someone_passes(monkeypatch, look: bool, passer_leaving: bool):
    """A driver standing in the right-hand lane has decided to move over while the lane beside it was
    empty; before it has moved an inch someone comes up that lane at 7 m/s. Returns (smallest clearance
    between the two, whether it was still in its own lane as the other drew level)."""
    if not look:
        monkeypatch.setattr(World, "_lc_look_again", lambda self, veh: False)
    w = _bare()
    ln = _three_lane_stretch(w)
    lanes = w.map.lanes
    mid = lanes[ln.left]
    car = _veh(w, ln, 70.0, 0.0)
    car.cutin = True  # the kind of driver who takes a one-metre gap
    car.next_lc_check = 1e9  # (its own urge to change lane is not what is tested)
    passer = _veh(w, mid, (70.0 - 16.0) * mid.length / ln.length, 7.0)
    passer.scripted = True
    assert car.start_lane_change("left", lanes, 2.2)
    worst, home = 9.0, None
    for k in range(int(12.0 / 0.05)):
        passer.a_cmd = 0.0
        if passer_leaving and k == 20:
            assert passer.start_lane_change("left", lanes, 3.0)  # on its way out of that lane: still in it
        w.step()
        worst = min(worst, _clearance(car, passer))
        ps = passer.s * ln.length / passer.lane.length
        if home is None and ps > car.s - 1.0:
            home = car.lane is ln or abs(car.d) > abs(car.lc_d0) - 0.5
    return worst, home


@pytest.mark.parametrize("passer_leaving", [False, True])
def test_a_driver_who_decided_to_pull_out_looks_again_before_leaving_the_lane(monkeypatch, passer_leaving):
    """The crash of merge/clear 9104 on the designed city: a car that had braked to a standstill decided
    to move over while the next lane was clear, stood another second, and then steered out — into the
    side of the car that had come alongside in the meantime. Deciding is not going: until its front
    corner is over the line a driver keeps looking, and stays put when somebody is there or is closing
    too fast to stop — also somebody who is on their way out of that lane but has not left it yet."""
    worst, home = _pull_out_as_someone_passes(monkeypatch, True, passer_leaving)
    assert home, "it was already out of its lane when the other car drew level"
    assert worst > 1.0, f"came within {worst:.2f} m of the passing car"


def test_without_that_second_look_the_same_driver_is_in_the_way(monkeypatch):
    """(the control: this situation is the one the rule is for)"""
    worst, home = _pull_out_as_someone_passes(monkeypatch, False, False)
    assert not home or worst < 1.0


def _two_lane_stretch(w):
    lanes = w.map.lanes
    for ln in lanes.values():
        if ln.kind != "drive" or ln.is_bike or turn_path(ln) or ln.signal is not None or not ln.left:
            continue
        if ln.length > 140 and ln.lc_ok_until > 120 and _far(w, ln) and lanes[ln.left].successors \
                and not lanes[ln.left].is_bike and lanes[ln.left].kind == "drive":
            return ln
    raise AssertionError("no two-lane stretch")


@pytest.mark.parametrize("behind,v0,pulls_out", [(3.0, 0.0, False), (5.0, 1.2, False), (60.0, 9.0, True)])
def test_a_car_does_not_pull_out_into_the_corner_of_the_bus_it_stands_behind(behind, v0, pulls_out):
    """Three crashes of one kind on the designed city: a car comes to a stop a few metres behind a bus /
    truck that is standing, signals, and pulls out — into its corner. Coming up on it with road to spare
    it still moves over and goes by."""
    w = _bare()
    ln = _two_lane_stretch(w)
    bus = _veh(w, ln, 100.0, 0.0, "bus")
    bus.stall_until = w.t + 1e6  # broken down
    car = _veh(w, ln, 100.0 - (DIMS["bus"][0] + DIMS["car"][0]) / 2 - behind, v0)
    car.signal_habit = 1.0  # signals first, moves a moment later (the path that skipped the check)
    car.next_lc_check = 0.0
    changed = False
    for _ in range(int(40.0 / 0.05)):
        w.step()
        assert not _touch(bus, car), f"contact at t={w.t:.1f} (car {behind} m behind the bus)"
        changed |= car.lane is not ln
    assert w.npc_collisions == 0
    assert changed == pulls_out


def _behind_a_crawling_bus_that_stops(gap0, v0, t_stop):
    """A car follows a bus crawling at v0, gap0 m behind it, and wants to get by; t_stop seconds in the
    bus stops and stays. The car decides for itself. Returns (the longest it stood half in each lane,
    whether it got past)."""
    w = _bare()
    ln = _two_lane_stretch(w)
    bus = _veh(w, ln, 60.0, v0, "bus")
    bus.scripted = True
    car = _veh(w, ln, 60.0 - (DIMS["bus"][0] + DIMS["car"][0]) / 2 - gap0, v0)
    car.signal_habit = 0.0
    car.next_lc_check = 0.0
    car.cutin = True
    t0, stood, worst = w.t, 0.0, 0.0
    for _ in range(int(45.0 / 0.05)):
        bus.a_cmd = (-3.0 if bus.v > 0.0 else 0.0) if w.t - t0 >= t_stop else 0.0
        w.step()
        assert not _touch(bus, car), f"contact at t={w.t - t0:.1f}"
        mid = car.lc_T > 0.0 or abs(car.d) > 0.3
        stood = stood + 0.05 if (mid and car.v < 0.05) else 0.0
        worst = max(worst, stood)
    return worst, car.s * ln.length / car.lane.length > bus.s


@pytest.mark.parametrize("gap0,v0,t_stop", [(5.0, 2.5, 0.4), (4.0, 2.0, 0.6), (6.0, 3.0, 0.8)])
def test_nobody_pulls_out_from_close_behind_crawling_traffic_that_may_stop(gap0, v0, t_stop):
    """A jam on the Charlotte map (merge/rain 9203): a car pulled out 5 m behind a bus at walking pace, the
    bus stopped behind a left-turner, and the car stood for over a minute with its nose 0.6 m from the
    corner of the bus, half in each lane, blocking both — a car cannot steer on from a standstill, nor
    back. From close behind crawling traffic a driver pulls out only with room to finish if the one ahead
    stops."""
    worst, _ = _behind_a_crawling_bus_that_stops(gap0, v0, t_stop)
    assert worst < 2.0, f"stood half in each lane for {worst:.0f} s"


def test_taking_the_bus_to_keep_crawling_the_same_driver_is_wedged_behind_its_corner(monkeypatch):
    """(the control: this situation is the one the rule is for)"""
    monkeypatch.setattr(World, "PULL_OUT_LEAD_B", 1e-9)
    worst, _ = _behind_a_crawling_bus_that_stops(5.0, 2.5, 0.4)
    assert worst > 20.0


def test_with_road_to_spare_it_still_pulls_out_and_goes_by():
    worst, past = _behind_a_crawling_bus_that_stops(8.0, 4.0, 1.0)
    assert past and worst < 2.0


def _moving_over_towards_a_breakdown(kind="truck", v=16.0, pace_gap=8.0, ahead=52.0):
    """On a wet road a truck follows a car that keeps its pace, `pace_gap` m ahead, and moves over into
    the next lane — where a car has broken down `ahead` m further on. Returns the smallest gap between
    the truck and the broken-down car over the next 14 s (0 = it drove into it)."""
    w = _bare(weather="rain")
    ln = _two_lane_stretch(w)
    lanes = w.map.lanes
    left = lanes[ln.left]
    k = left.length / ln.length
    truck = _veh(w, ln, 30.0, v, kind)
    truck.next_lc_check = 1e9
    pace = _veh(w, ln, 30.0 + (DIMS[kind][0] + DIMS["car"][0]) / 2 + pace_gap, v)
    pace.scripted = True
    down = _veh(w, left, (30.0 + DIMS[kind][0] / 2 + ahead) * k, 0.0)
    down.stall_until = w.t + 1e6
    assert truck.start_lane_change("left", lanes, 5.2)
    worst = 99.0
    for _ in range(int(14.0 / 0.05)):
        pace.a_cmd = 0.0
        w.step()
        worst = min(worst, 0.0 if _touch(truck, down) else body_gap(
            truck.x, truck.y, truck.h, truck.length, truck.width, down.x, down.y, down.h, down.length, down.width))
        if worst == 0.0:
            break
    return worst


def test_moving_over_a_driver_brakes_for_the_car_standing_in_the_lane_it_is_taking():
    """The pile-up of merge/rain 9105 on the designed city: a truck moved over towards a car broken down
    52 m ahead in that lane and kept its speed, watching the car just ahead in the lane it was leaving
    (the nearer of the two) — until 20 m, on a wet road. Half-way through a lane change a driver goes by
    whichever of the two asks more of it."""
    assert _moving_over_towards_a_breakdown() > 1.0


def test_watching_only_the_nearer_of_the_two_it_drives_into_the_breakdown(monkeypatch):
    """(the control: this situation is the one the rule is for)"""
    monkeypatch.setattr(World, "_asks_more", staticmethod(lambda veh, g1, v1, g2, v2: g1 < g2))
    assert _moving_over_towards_a_breakdown() == 0.0


def test_nobody_chooses_a_lane_in_which_the_brakes_are_needed_at_once():
    """The same truck would not have been in that lane at all: the braking a driver accepts having to do
    straight after moving over is a comfortable 2.5 m/s² (less on a wet road), not an emergency stop."""
    w = _bare()
    ln = _two_lane_stretch(w)
    truck = _veh(w, ln, 30.0, 16.0, "truck")
    assert w._lc_brake_ok(truck, False) == 2.5 and w._lc_brake_ok(truck, True) == 5.0
    assert 16.0 ** 2 / (2.0 * (52.0 - 2.0)) > w._lc_brake_ok(truck, False)  # the gap it took: refused now


# ------------------------------------------------------------------ giving way where the paths meet
CHARLOTTE = "osm:charlotte_uptown"


def _slip_road(w):
    """(slip lane, its turn path, main lane, its turn path, the lane both lead into, where on the slip
    road's path the two meet): a slip road under a yield sign that meets the main road far beyond its line."""
    lanes = w.map.lanes
    for c in sorted((l for l in lanes.values() if l.kind == "connector" and l.control == "yield"), key=lambda l: l.id):
        cf = w.conflicts(c.id)
        if len(cf) != 1 or cf[0][0] < 30.0 or len(c.predecessors) != 1:
            continue  # (nothing else crosses it: a plain slip road)
        for s0, _, oid, _ in cf:
            o = lanes[oid]
            common = set(o.successors) & set(c.successors)
            if o.pri > c.pri and common and len(o.predecessors) == 1 and lanes[o.predecessors[0]].length > 60.0 \
                    and lanes[c.predecessors[0]].length > 40.0:
                return lanes[c.predecessors[0]], c, lanes[o.predecessors[0]], o, lanes[sorted(common)[0]], s0
    raise AssertionError("no slip road joining a main road under a yield sign on the Charlotte map")


def _joining_from_a_slip_road(v_stream, headway, secs=90.0, why=None):
    """One driver comes down the slip road; on the main road a stream at v_stream with a car every
    `headway` seconds. Everyone drives for themselves. Returns (seconds until the driver was past its
    line, until it had joined the main road, the hardest braking the driver really put the stream to:
    m/s2 — braking for the joining car, not for one another)."""
    w = _bare(CHARLOTTE)
    a_in, side, m_in, main, out, meet = _slip_road(w)
    me = _veh(w, a_in, a_in.length - 4.4, 0.0)
    me.route, me.next_lc_check = [side.id, out.id], 1e9
    stream = []

    def one_more(s):
        c = _veh(w, m_in, s, v_stream)
        c.v0, c.route, c.next_lc_check = v_stream, [main.id, out.id], 1e9
        stream.append(c)

    s = m_in.length - 6.0
    while s > 3.0:
        one_more(s)
        s -= v_stream * headway
    t0, t_line, t_in, hardest, due = w.t, None, None, 0.0, headway + (s - 3.0) / v_stream
    while w.t - t0 < secs and t_in is None:
        if w.t - t0 >= due:
            if stream[-1].lane is not m_in or stream[-1].s - 3.0 > 0.8 * v_stream * headway:
                one_more(3.0)  # (the next one arrives when there is room for it)
            due += headway
        w.step()
        for c in stream:
            if c.id in w.vehicles:
                assert not _touch(me, c), f"contact at t={w.t - t0:.1f}"
                if c.v > 0.3 and c.a < min(hardest, -1.0):
                    lead = w._npc_lead(c)[2]
                    ml = w._merge_leader(c)
                    if lead is me or (ml is not None and ml[1] is me):
                        hardest = c.a
                    if why is not None:
                        why.append((round(w.t - t0, 1), c.id, round(c.a, 1), round(c.v, 1), c.lane.id[-12:], round(c.s, 1),
                                    getattr(lead, "id", None), None if ml is None else ml[1].id, me.id, me.lane.id[-12:], round(me.s, 1), round(me.v, 1)))
        if t_line is None and me.lane.id == side.id:
            t_line = w.t - t0
        if me.lane.id == out.id or (me.lane.id == side.id and me.s + me.length / 2 > meet + 3.0):
            t_in = w.t - t0  # its nose is on the main road
    return t_line, t_in, hardest


def test_a_driver_on_a_slip_road_gives_way_where_it_meets_the_main_road_not_at_a_line_far_back():
    """Charlotte, merge/rain 9203: sixteen cars stood two minutes on a slip road. Its turn path meets the
    main road's 43 m beyond the yield line, and the driver at the line was waiting for a gap long enough
    to drive all of it — beside a main road moving at walking pace there never is one. People drive up to
    where the roads meet and are let in there, one at a time."""
    t_line, t_in, hardest = _joining_from_a_slip_road(1.3, 6.5)
    assert t_line is not None and t_line < 10.0
    assert t_in is not None, "never got onto the main road"
    assert hardest > -3.0, f"somebody in the stream had to brake at {hardest:.1f} m/s2"


def test_made_to_give_way_at_the_line_the_same_driver_never_leaves_it(monkeypatch):
    """(the control)"""
    monkeypatch.setattr(World, "GIVE_WAY_AT_LINE_M", 1e9)
    t_line, t_in, _ = _joining_from_a_slip_road(1.3, 6.5, secs=70.0)
    assert t_line is None and t_in is None


@pytest.mark.parametrize("v_stream,headway", [(5.0, 4.0), (8.0, 4.0), (12.0, 3.5)])
def test_into_moving_traffic_it_takes_a_gap_the_next_driver_can_fall_in_behind(v_stream, headway):
    """Where two paths join there is no "being out of the way before the next one arrives": the one who
    joins stays in front. The gap a driver takes is one the next driver can fall in behind with gentle
    braking — and nobody on the main road brakes for a car that is only waiting to give way (they did, at
    5 m/s2, taking it for the one going first because it was nearer the join), nor is an offered gap taken
    before the one offering it has slowed down."""
    _, t_in, hardest = _joining_from_a_slip_road(v_stream, headway, secs=45.0)
    assert t_in is not None, "found no gap in 45 s"
    assert hardest > -4.0, f"put the stream to {hardest:.1f} m/s2"


def test_asked_for_time_to_drive_the_whole_shared_stretch_it_waits_far_longer(monkeypatch):
    """(the control: the rule for paths that cross — be out of the shared space before the next one
    arrives — asks for a 10 s hole where the shared space is 45 m of merging lane)"""
    orig = World.cross_eta
    monkeypatch.setattr(World, "cross_eta", lambda self, conn, me, know_routes=True, join=None: orig(self, conn, me, know_routes))
    _, t_in, _ = _joining_from_a_slip_road(8.0, 4.0, secs=45.0)
    assert t_in is None


# ------------------------------------------------------------------ looking far enough down the road
def _long_taper(w):
    """(ramp lane, its path, main lane, its path, the lane both lead into): two paths without signs that
    run into one lane and are within a body's width of each other over the last 50 m or more."""
    lanes = w.map.lanes
    for m in sorted((l for l in lanes.values() if l.kind == "drive" and len(l.predecessors) == 2), key=lambda l: l.id):
        a, b = (lanes[q] for q in m.predecessors)
        if not (turn_path(a) and turn_path(b)) or a.control or b.control or a.signal is not None or b.signal is not None:
            continue
        if len(a.predecessors) != 1 or len(b.predecessors) != 1 \
                or not any(o == b.id and s1 - s0 >= 50.0 for s0, s1, o, _ in w.conflicts(a.id)):
            continue
        if a.length < b.length:
            a, b = b, a
        la, lb = lanes[a.predecessors[0]], lanes[b.predecessors[0]]
        if la.length > 60.0 and lb.length > 90.0 and a.length - b.length > 15.0:
            return la, a, lb, b, m
    raise AssertionError("no long tapered join on the Charlotte map")


def _level_into_a_taper():
    """A car has just come onto the ramp's path at 12 m/s; in the lane it will join a faster one
    (14.4 m/s) is 7 m further from the end of the taper — they reach it side by side unless one gives.
    Returns (did they touch, the hardest braking either was put to)."""
    w = _bare(CHARLOTTE)
    la, a, lb, b, m = _long_taper(w)
    ramp = _veh(w, a, 4.5, 11.9)
    ramp.v0, ramp.route, ramp.next_lc_check = 13.0, [m.id], 1e9
    main = _veh(w, lb, lb.length - (a.length - 4.5 + 6.9 - b.length), 14.4)
    main.v0, main.route, main.next_lc_check = 14.4, [b.id, m.id], 1e9
    hardest = 0.0
    for _ in range(int(12.0 / 0.05)):
        w.step()
        if _touch(ramp, main):
            return True, hardest
        hardest = min(hardest, ramp.a, main.a)
    return False, hardest


def test_two_drivers_level_with_each_other_sort_it_out_before_a_long_taper_not_inside_it():
    """Charlotte, merge/rain 9203, 6 s in: a car on a ramp and one in the lane beside it reached a 68 m
    taper level with each other and collided at 10 and 12 m/s, both braking flat out. Each looked for the
    other only within a set distance of where the two paths END — by then they had been side by side in
    the taper for 30 m. The distance is measured to where the paths close up."""
    touched, hardest = _level_into_a_taper()
    assert not touched
    assert hardest > -4.0, f"{hardest:.1f} m/s2"


def test_looking_only_towards_the_end_of_the_taper_they_meet_inside_it(monkeypatch):
    """(the control)"""
    monkeypatch.setattr(World, "_merge_close", lambda self, own, other: 0.0)
    touched, hardest = _level_into_a_taper()
    assert touched or hardest < -7.0


def _short_pieces(w):
    """(turn path, short lane, short turn path, lane): a turn of 20 m or more that leads into a string of
    short pieces — the two after it are under 16 m together."""
    lanes = w.map.lanes
    for l1 in sorted((l for l in lanes.values() if l.kind == "drive" and l.length <= 10.0), key=lambda l: l.id):
        for c2 in (lanes[q] for q in l1.successors):
            if c2.length > 8.0 or c2.signal is not None or c2.control or len(c2.successors) != 1:
                continue
            l2 = lanes[c2.successors[0]]
            for c1 in (lanes[q] for q in l1.predecessors):
                if turn_path(c1) and c1.length >= 20.0 and c1.signal is None and not c1.control and l2.length >= 12.0:
                    return c1, l1, c2, l2
    raise AssertionError("no string of short pieces after a turn on the Charlotte map")


def _bus_standing_beyond_two_short_pieces():
    """A car comes round a turn at 9 m/s; its next two pieces of road are 16 m together, and a bus
    stands just beyond them. Returns (did they touch, how fast the car came off the turn)."""
    w = _bare(CHARLOTTE)
    c1, l1, c2, l2 = _short_pieces(w)
    bus = _veh(w, l2, 2.5, 0.0, "bus")
    bus.scripted = True
    car = _veh(w, c1, 3.0, 9.0)
    car.v0, car.route, car.next_lc_check = 11.0, [l1.id, c2.id], 1e9
    v_off = None
    for _ in range(int(10.0 / 0.05)):
        bus.a_cmd = 0.0
        w.step()
        if _touch(car, bus):
            return True, v_off
        if v_off is None and car.lane is l1:
            v_off = car.v
    return False, v_off


def test_a_driver_sees_what_stands_beyond_the_next_two_pieces_of_road():
    """Charlotte, merge/clear 9202: a car came off a turn at 10 m/s and drove into the back of a bus
    standing 20 m on. Its route was kept two lanes long, the two were an 8 m lane and a 6 m turn path,
    and the road it looked down ended where its route did."""
    touched, v_off = _bus_standing_beyond_two_short_pieces()
    assert not touched
    assert v_off < 6.0, f"still doing {v_off:.1f} m/s 12 m from the bus"


def test_with_a_route_two_pieces_long_the_same_driver_hits_the_bus(monkeypatch):
    """(the control)"""
    orig = World._ensure_route
    monkeypatch.setattr(World, "_ensure_route", lambda self, veh, n=2, ahead=0.0: orig(self, veh, n))
    touched, v_off = _bus_standing_beyond_two_short_pieces()
    assert touched or v_off > 8.0


# ------------------------------------------------------------------ nobody is created behind someone crossing
def test_nobody_is_created_at_speed_behind_someone_who_is_crossing():
    w = _bare("city")
    lanes = w.map.lanes
    ln = next(l for l in lanes.values() if l.kind == "drive" and not l.is_bike and l.length > 90 and _far(w, l))
    x, y, _ = ln.poly.at(40.0)
    p = Ped(w._id(), float(x), float(y), next(iter(w.map.ped_nodes)))
    w.peds[p.id] = p
    assert w._people_ahead_speed(ln, 28.0, 12.0) == 12.0  # on the pavement as far as the sim knows: not in the road
    p.flags.add("jaywalk")
    assert w._people_ahead_speed(ln, 28.0, 12.0) <= math.sqrt(4.0 * 4.0) + 1e-6  # 12 m ahead: a crawl
    assert w._people_ahead_speed(ln, 34.0, 12.0) == 0.0  # right in front: it appears standing
    p.x, p.y = (float(q) for q in ln.poly.at(88.0)[:2])
    assert w._people_ahead_speed(ln, 20.0, 12.0) == 12.0  # 68 m ahead: room to stop from 12 m/s many times over


# ------------------------------------------------------------------ traffic on the bridge overhead
def test_traffic_on_the_bridge_overhead_does_not_keep_a_jaywalker_waiting():
    """Three people stood mid-block on 9th Street for two minutes "waiting for a gap" — in the traffic of
    the freeway that crosses overhead."""
    w = _bare()
    m, lanes = w.map, w.map.lanes
    assert w._multilevel
    spot = None
    for ln in lanes.values():
        if not ln.freeway or ln.kind != "drive" or ln.length < 60:
            continue
        for s in range(20, int(ln.length) - 20, 10):
            x, y, _ = ln.poly.at(float(s))
            x, y = float(x), float(y)
            node = min(m.ped_nodes, key=lambda k: (m.ped_nodes[k][0] - x) ** 2 + (m.ped_nodes[k][1] - y) ** 2)
            nx, ny = m.ped_nodes[node]
            if math.hypot(nx - x, ny - y) < 14.0:
                spot = (ln, float(s), node)
                break
        if spot:
            break
    assert spot, "no pavement under (or over) a freeway on the designed city"
    ln, s, node = spot
    car = _veh(w, ln, s - 9.0, 20.0)
    nx, ny = m.ped_nodes[node]
    p = Ped(w._id(), nx, ny, node)
    p.z = m.ped_z.get(node, 0.0)
    w.peds[p.id] = p
    assert w.levels_apart(p, car)
    ch, sh = math.cos(car.h), math.sin(car.h)
    ax, ay = car.x + 9.0 * ch + 3.0 * sh, car.y + 9.0 * sh - 3.0 * ch  # crossing its line a few metres ahead
    bx, by = car.x + 9.0 * ch - 3.0 * sh, car.y + 9.0 * sh + 3.0 * ch
    assert not w._ped_traffic_safe(ax, ay, bx, by)  # judged flat, that car is right on top of the crossing
    assert w._ped_traffic_safe(ax, ay, bx, by, p)  # ...but it is on the bridge
    assert w._ped_crosswalk_safe(ax, ay, bx, by, 0.0, p)


def test_a_jaywalker_who_never_gets_a_gap_walks_on_to_the_corner():
    w = _bare("city")
    m = w.map
    node, far, info = next((n, v, i) for n, links in m.ped_graph.items() for v, i in links
                           if i.get("type") == "walk" and i.get("opp"))
    nx, ny = m.ped_nodes[node]
    p = Ped(w._id(), nx, ny, node)
    p.jaywalk_p, p.legs_left = 1.0, 99
    w.peds[p.id] = p
    w._ped_plan(p)
    gate = next(q for q in p.waypoints if q[0] == "gate_jay")
    w._ped_traffic_safe = lambda *a, **k: False  # a road that never empties
    t_end = w.t + World.JAY_PATIENCE_S + 300.0
    reached, waited = False, 0.0
    while w.t < t_end and not reached:
        w.step()
        waited += 0.05 if p.waiting == "gap" else 0.0
        reached = p.node == far
        assert "jaywalk" not in p.flags  # they never stepped into the road
    assert World.JAY_PATIENCE_S - 1.0 < waited < World.JAY_PATIENCE_S + 1.0
    assert reached and gate not in p.waypoints


# ------------------------------------------------------------------ a bus that pauses on a crossing
def _turn_over_a_crossing(w):
    """(lane before, the turn, lane after, kerb node, far node, crossing): a turn whose path runs over a
    crossing without lights a few metres in — where a bus is still swinging round as it passes over it."""
    m, lanes = w.map, w.map.lanes
    turns = [l for l in lanes.values() if turn_path(l) and l.movement in ("left", "right") and l.length >= 12
             and len(l.successors) == 1 and _far(w, l) and w._long_fits(*DIMS["bus"], l)]
    for node, links in m.ped_graph.items():
        for far, info in links:
            if info.get("type") != "cross" or info["cw"].signal is not None:
                continue
            cw = info["cw"]
            mx, my = (cw.a[0] + cw.b[0]) / 2, (cw.a[1] + cw.b[1]) / 2
            for conn in turns:
                x0, y0, _ = conn.poly.at(0.0)
                if (float(x0) - mx) ** 2 + (float(y0) - my) ** 2 > 400.0:
                    continue
                s_, lat = conn.poly.project(mx, my)
                if not (1.5 < s_ < 7.0 and abs(lat) < 2.5):
                    continue
                # the kerb its tail swings towards: on the outside of the turn, where it begins
                at, side = conn.poly.project(*m.ped_nodes[node])
                if not (0.5 < at < 4.0 and (side if conn.movement == "left" else -side) > 2.0):
                    continue
                pre = [l for l in lanes.values() if conn.id in l.successors and l.length > 30]
                if pre:
                    return pre[0], conn, lanes[conn.successors[0]], node, far, cw
    raise AssertionError("no turn over an unsignalled crossing on the designed city")


def _bus_over_a_crossing(w, standing):
    """Someone at the kerb of that crossing and a bus on it, driven by hand (its body takes the corner as
    any bus's does): `standing` False — it rolls on to the crossing, all but stops for a moment and pulls
    away (what a bus held up half-way round a corner does); True — it has stood across the crossing for
    ten seconds and pulls away a second after the person has begun to walk round it.
    -> closest the two bodies came (m; below 0: contact), when they left the kerb, whether the bus was
       still over the crossing then, whether they got across, how often they stepped round it."""
    m, lanes = w.map, w.map.lanes
    ln, conn, on, node, far, cw = _turn_over_a_crossing(w)
    (nx, ny), (fx, fy) = m.ped_nodes[node], m.ped_nodes[far]
    p = Ped(w._id(), nx, ny, node)
    p.waypoints = [("gate_cw", cw), ("go", fx, fy, m.ped_z.get(far, 0.0)), ("node", far)]
    p.target_node, p.legs_left, p.z, p.speed = node, 99, m.ped_z.get(node, 0.0), 1.2
    w.peds[p.id] = p
    bus = _veh(w, conn, 3.9 if standing else 1.2, 0.0, "bus")
    bus.last_lane_id, bus.route = ln.id, [on.id]
    bus.update_pose(lanes)
    if standing:
        bus.stopped_since = w.t - 10.0
    strip = ((cw.a[0] + cw.b[0]) / 2, (cw.a[1] + cw.b[1]) / 2, math.atan2(cw.b[1] - cw.a[1], cw.b[0] - cw.a[0]),
             math.hypot(cw.b[0] - cw.a[0], cw.b[1] - cw.a[1]), 3.0)
    dt, t0 = 0.05, w.t
    out = dict(gap=9.0, left=None, under=None, across=False, round=0, go=None, stood=None)
    for _ in range(int(40.0 / dt)):
        tau = w.t - t0
        if standing:
            if out["go"] is None and p.detours >= 1:
                out["go"] = tau + 1.0
            bus.v = 0.0 if out["go"] is None or tau < out["go"] else min(0.9 * (tau - out["go"]), 5.0)
        elif tau < 2.75:
            bus.v = 1.9 - 1.81 / 2.75 * tau
        elif tau < 3.0:
            bus.v = 0.09
        elif tau < 4.75:
            bus.v = min(0.09 + 0.82 * (tau - 3.0), 0.5)
        else:
            bus.v = min(0.5 + 0.9 * (tau - 4.75), 5.0)
        bus.s += bus.v * dt
        if bus.s > bus.lane.length and bus.route:
            bus.last_lane_id, bus.s = bus.lane.id, bus.s - bus.lane.length
            bus.lane = lanes[bus.route.pop(0)]
            bus.route = list(bus.lane.successors[:1])
        bus.update_pose(lanes)
        bus.stopped_since = (bus.stopped_since if bus.stopped_since >= 0 else w.t) if bus.v < 0.1 else -1.0
        w.t += dt
        w.tick += 1
        w._step_peds(dt)
        out["gap"] = min(out["gap"], float(body_gap(bus.x, bus.y, bus.h, bus.length, bus.width,
                                                    p.x, p.y, p.h, p.length, p.width)))
        if out["left"] is None and p.crosswalk is not None:
            out["left"] = tau
            out["under"] = obb_overlap((bus.x, bus.y, bus.h, bus.length, bus.width), strip)
            out["stood"] = w._has_stood(bus)
        out["round"] = max(out["round"], p.detours)
        if out["gap"] < 0.0 or p.node == far:
            break
    out["across"] = p.node == far
    return out


def test_nobody_steps_off_under_a_bus_that_only_pauses_on_the_crossing():
    """Designed city, rush hour, rain: a bus held up half-way round a left turn dropped to walking pace on
    an unsignalled crossing; someone at the kerb took it for standing, stepped off beside it, started
    round its tail — and the tail swung over them as it pulled away. They wait for it now: it is still
    going somewhere."""
    r = _bus_over_a_crossing(_bare(), standing=False)
    assert r["gap"] > 0.3, f"the bus came within {r['gap']:.2f} m of them"
    assert r["left"] is not None and not r["under"], "they stepped off with the bus still on the crossing"
    assert r["across"], "they never got across after it had gone"


def test_taking_that_pause_for_standing_the_same_person_is_hit(monkeypatch):
    """(what the test above is worth: with "slow" read as "standing", as it was, the bus touches them)"""
    monkeypatch.setattr(World, "_has_stood", lambda self, veh: veh.v <= 0.5)
    monkeypatch.setattr(World, "_ped_keep_clear", lambda self, p: None)
    r = _bus_over_a_crossing(_bare(), standing=False)
    assert r["under"] and r["gap"] < 0.0


def test_someone_walking_round_a_standing_bus_backs_off_when_it_starts(monkeypatch):
    """A queue that has stood across a crossing does not close it: people walk round the cars. But what
    they are walking round may start to move — then they stop going round it, step back from its side and
    let it go; without that the flank of the bus brushes past them at a hand's width."""
    r = _bus_over_a_crossing(_bare(), standing=True)
    assert r["stood"] and r["under"], "they did not walk out between standing traffic any more"
    assert r["round"] >= 1 and r["go"] is not None
    assert r["gap"] > 0.3 and r["across"]
    monkeypatch.setattr(World, "_ped_keep_clear", lambda self, p: None)
    r0 = _bus_over_a_crossing(_bare(), standing=True)
    assert r0["gap"] < 0.15 < r["gap"]


def test_a_crossing_is_shut_while_a_body_on_it_is_rolling_or_has_only_just_stopped():
    w = _bare()
    lanes = w.map.lanes
    ln = next(l for l in lanes.values() if l.kind == "drive" and not l.is_bike and not turn_path(l) and not l.freeway
              and l.length > 90 and _far(w, l) and abs(float(l.poly.at(20.0)[2]) - float(l.poly.at(70.0)[2])) < 0.01)
    bus = _veh(w, ln, 45.0, 0.0, "bus")
    c, s_ = math.cos(bus.h), math.sin(bus.h)
    w.t = 100.0

    def crossing(back):  # a crossing over the lane, `back` m behind the middle of the bus
        mx, my = bus.x - back * c, bus.y - back * s_
        return mx + 4.0 * s_, my - 4.0 * c, mx - 4.0 * s_, my + 4.0 * c

    def safe(back, v, stood_s):
        bus.v, bus.stopped_since = v, (w.t - stood_s if v < 0.1 else -1.0)
        return w._ped_crosswalk_safe(*crossing(back))

    assert not safe(1.4, 0.2, 0.0)  # creeping over it
    assert not safe(1.4, 0.0, 0.5)  # stopped on it half a second ago: a pause
    assert safe(1.4, 0.0, 4.0)  # standing on it: a queue — people walk between the cars
    assert not safe(5.0, 1.0, 0.0)  # under the tail of a bus that is rolling
    assert safe(9.5, 1.0, 0.0)  # its tail is clear
    assert not safe(-9.0, 3.0, 0.0)  # three metres ahead of its bumper at 3 m/s: it is not stopping
    assert safe(-9.0, 0.0, 0.2)  # stopped short of the crossing: it is giving way


# ------------------------------------------------------------------ a double turn beside a truck
def _double_turn(w):
    """(approach, turn, exit) on the inside and on the outside of a double left turn."""
    lanes = w.map.lanes
    for c in sorted((l for l in lanes.values() if turn_path(l) and l.movement == "left"), key=lambda l: l.id):
        for cid in w._twin_turns(c):
            o = lanes[cid]
            inner, outer = (c, o) if lanes[c.predecessors[0]].left != o.predecessors[0] else (o, c)
            if lanes[inner.predecessors[0]].right == outer.predecessors[0] and inner.length > 12.0:
                return ((lanes[inner.predecessors[0]], inner, lanes[inner.successors[0]]),
                        (lanes[outer.predecessors[0]], outer, lanes[outer.successors[0]]))
    raise AssertionError("no double left turn on this map")


def _car_catching_up_a_truck_in_a_double_left(secs=30.0):
    """A truck stands 6 m into the outside lane of a double left, about to move off; a car comes up the
    inside lane at 3.5 m/s, 3 m short of the turn. -> (closest the two came, seconds until both were
    round, or None)."""
    w = _bare(CITY)
    (la, ia, xa), (lb, ib, xb) = _double_turn(w)
    for ln in (ia, ib, la, lb):
        ln.signal = None  # (no lights: only the two of them)
    truck = _veh(w, ib, 6.0, 0.0, kind="truck")
    truck.route, truck.v0, truck.next_lc_check = [xb.id], 9.0, 1e9
    car = _veh(w, la, la.length - 3.0, 3.5)
    car.route, car.v0, car.next_lc_check = [ia.id, xa.id], 9.0, 1e9
    closest = 9.0
    for k in range(int(secs / 0.05)):
        w.step()
        closest = min(closest, _clearance(car, truck))
        if car.lane is xa and car.s > car.length and truck.lane is xb and truck.s > truck.length:
            return closest, k * 0.05
    return closest, None


def test_a_car_does_not_draw_level_with_a_truck_going_round_a_double_turn():
    """Designed city, rush hour in the rain, seed 9303: a car caught up a truck in a double left and
    stopped beside it, 40 cm from its flank. The truck's body cuts in towards the inside lane the further
    round it goes; neither could move without touching the other, and they stood there for the rest of
    the run. The car lets it round and follows its tail."""
    closest, done = _car_catching_up_a_truck_in_a_double_left()
    assert done is not None and closest > 0.5, (closest, done)


def test_taking_only_its_own_lane_into_account_the_car_ends_up_pinned_beside_it(monkeypatch):
    """(the control)"""
    monkeypatch.setattr(World, "_behind_long_turner", lambda self, veh, px, py, ph, ps: (None, None))
    closest, done = _car_catching_up_a_truck_in_a_double_left()
    assert done is None or closest < 0.5, (closest, done)


# ------------------------------------------------------------------ a long crossing, crossed near one end
def _bus_at_a_long_crossing(y_line, x_front, v=13.0):
    """An unmarked crossing 15.5 m long running across the street (x = 0, y from 0 to 15.5); a bus drives
    along y = `y_line`, its front bumper at x = `x_front`. Would someone at the end of it step off?"""
    w = _bare()
    bus = SimpleNamespace(id=1, x=x_front - 6.0, y=y_line, h=0.0, length=12.0, width=2.5, v=v)
    w.vehicles = {1: bus}
    w._has_stood = lambda veh: veh.v < 0.1
    return w._ped_crosswalk_safe(0.0, 0.0, 0.0, 15.5, waited=2.0)


def test_nobody_steps_off_a_long_crossing_with_a_bus_driving_onto_it_near_their_end():
    """Charlotte, merge/clear 9202: a bus at 13 m/s reached a 15 m crossing 5 m from its middle. Measured
    from the middle, it looked like something passing beside the crossing, and the person at that end
    stepped off in front of it. The whole length of the crossing counts."""
    assert not _bus_at_a_long_crossing(2.0, -2.1)  # (its bumper 0.1 m short of the paint)
    assert not _bus_at_a_long_crossing(2.0, 0.5)  # ...and on it
    assert _bus_at_a_long_crossing(-14.0, -2.1)  # a street further along: not this crossing
    assert _bus_at_a_long_crossing(2.0, -2.1, v=0.0)  # standing short of it: yielding




# ------------------------------------------------------------------ the one at its line goes first
def _two_trucks_waiting_for_the_same_gap():
    """Charlotte, rush hour in the rain, seed 9201, t = 75 s: a truck turning left off the main street and
    a truck at the stop sign of the side street have both stood at their lines for one passing car. It has
    gone. Does the one at the stop sign wait for the other to go first?"""
    w = _bare(CHARLOTTE)
    L = w.map.lanes
    a = _veh(w, L["w337842696_2f:0"], L["w337842696_2f:0"].length - 4.75 - 1.5, 0.0, kind="truck")
    a.route = ["w337842696_2f:0~w16664245_1f:0", "w16664245_1f:0"]
    b = _veh(w, L["w16664245_1b:0"], L["w16664245_1b:0"].length - 4.75 - 1.2, 0.0, kind="truck")
    b.route = ["w16664245_1b:0~w337842696_3f:0", "w337842696_3f:0"]
    w.t = 80.0
    a.stopped_since = w.t - 6.0
    b.stop_lane, b.stop_t, b.stopped_since = b.lane.id, w.t - 6.0, w.t - 6.0
    w._rebuild_occ()
    w._rebuild_arrays()
    return w.give_way(b, L[b.route[0]], b.lane.length - b.s - b.length / 2)


def test_the_one_with_right_of_way_standing_at_its_line_goes_first_when_the_gap_comes():
    """Both had stood there more than 4 s, and 'standing still for a while' was taken to mean 'held up,
    not coming' — so both set off together when the gap came, and met in the junction."""
    assert _two_trucks_waiting_for_the_same_gap()


def test_taking_it_for_held_up_the_truck_at_the_stop_sign_pulls_out(monkeypatch):
    """(the control: without the line rule, as it was)"""
    w_cross = World.cross_eta

    def old(self, conn, me, know_routes=True, join=None):
        return w_cross(self, conn, me, False, join)  # (know_routes off: the line rule does not apply)
    monkeypatch.setattr(World, "cross_eta", old)
    assert not _two_trucks_waiting_for_the_same_gap()


# ------------------------------------------------------------------ a truck's flank on the corner
def _truck_turning_past_a_nose_in_the_corner(secs=40.0):
    """Charlotte, rush hour in the rain, seed 9201, t = 79.6 s: a truck is going round a left turn at 3.6 m/s;
    a truck stands at the end of the street it is turning into, its nose 4 m into the junction, where the
    turning truck's body will pass. -> (did they touch, did the turning truck get round)."""
    w = _bare(CHARLOTTE)
    L = w.map.lanes
    a = _veh(w, L["w337842696_2f:0~w16664245_1f:0"], 1.1, 3.6, kind="truck")
    a.route, a.v0 = ["w16664245_1f:0"], 9.0
    b = _veh(w, L["w16664245_1b:0"], 111.6, 0.0, kind="truck")
    b.route = ["w16664245_1b:0~w337842696_3f:0", "w337842696_3f:0"]
    b.stop_lane, b.stop_t, b.stopped_since, b.next_lc_check = b.lane.id, -10.0, -10.0, 1e9
    b.v0 = 0.0  # (it stays where it is: waiting for the turning truck)
    w._rebuild_occ()
    w._rebuild_arrays()
    for _ in range(int(secs / 0.05)):
        w.step()
        if _touch(a, b):
            return True, False
        if a.lane.id == "w16664245_1f:0" and a.s > a.length:
            return False, True
    return False, False


def test_a_turning_truck_does_not_sweep_its_side_over_a_nose_in_the_corner():
    """Its exact sweep said 'in the way' all along, but only what the corridor ahead of its bumper picked
    out was put to it — and the body cuts the corner along its flank, behind the bumper. Now everything
    standing near the turn is tried against the sweep, and the one in the corner backs up to let it round."""
    touched, round_ = _truck_turning_past_a_nose_in_the_corner()
    assert not touched
    assert round_


def test_looking_only_ahead_of_its_bumper_it_drives_its_side_into_it(monkeypatch):
    """(the control)"""
    monkeypatch.setattr(World, "_standing_in_sweep", lambda self, veh: (None, None))
    touched, round_ = _truck_turning_past_a_nose_in_the_corner()
    assert touched


def _two_trucks_and_the_first_pulls_away():
    """The same two trucks a moment later: the one with right of way has just pulled away from its line
    (0.8 m/s). Does the one at the stop sign still wait?"""
    w = _bare(CHARLOTTE)
    L = w.map.lanes
    a = _veh(w, L["w337842696_2f:0"], L["w337842696_2f:0"].length - 4.75 - 1.2, 0.8, kind="truck")
    a.route = ["w337842696_2f:0~w16664245_1f:0", "w16664245_1f:0"]
    b = _veh(w, L["w16664245_1b:0"], L["w16664245_1b:0"].length - 4.75 - 1.2, 0.0, kind="truck")
    b.route = ["w16664245_1b:0~w337842696_3f:0", "w337842696_3f:0"]
    w.t = 80.0
    b.stop_lane, b.stop_t, b.stopped_since = b.lane.id, w.t - 6.0, w.t - 6.0
    w._rebuild_occ()
    w._rebuild_arrays()
    return w.give_way(b, L[b.route[0]], b.lane.length - b.s - b.length / 2)


def test_one_just_pulling_away_is_not_taken_for_one_far_off():
    """Charlotte, rush hour, 9200: three cars waited at one junction for the same gap. The one with right of
    way went first; the two at stop signs saw it rolling at under 1 m/s, took it for 12 s away, went too,
    and the three locked in the middle. Drivers allow for someone pulling away picking up speed."""
    assert _two_trucks_and_the_first_pulls_away()


def test_judged_at_the_speed_it_has_it_looks_far_off(monkeypatch):
    """(the control)"""
    monkeypatch.setattr(World, "_eta_picking_up", classmethod(lambda cls, v0, d, vlim: d / max(v0, 1.0)))
    assert not _two_trucks_and_the_first_pulls_away()


def test_picking_up_speed_never_takes_longer_than_holding_it():
    for v0 in (0.0, 0.5, 1.8, 5.0, 13.0):
        for d in (2.0, 10.0, 40.0, 120.0):
            t = World._eta_picking_up(v0, d, 9.0)
            assert 0.0 < t <= d / max(v0, 1.0) + 1e-9


def _car_and_truck_turning_at_one_corner():
    """Designed city, rush hour, 9102: a car turning right and a truck turning left at the same corner came
    to a stop 20 cm apart. The car held for the truck (inside the room it normally keeps); the truck could
    not move without its body sweeping over the car. Both stood there for good."""
    w = _bare(CITY)
    L = w.map.lanes
    ca, cb = L["w5182_2b:0~w5186_1f:0"], L["w5186_1b:0~w5182_2f:0"]
    car = _veh(w, ca, ca.poly.project(-972.9, 829.9)[0], 0.0)
    car.route = [ca.successors[0]]
    trk = _veh(w, cb, cb.poly.project(-977.0, 828.1)[0], 0.0, kind="truck")
    trk.route = [cb.successors[0]]
    car.stopped_since = trk.stopped_since = w.t - 5.0
    w._rebuild_occ()
    w._rebuild_arrays()
    touched = False
    for _ in range(500):
        w.step()
        touched |= _touch(car, trk)
    return car, trk, ca, cb, touched


def test_a_car_edges_away_from_a_truck_it_clears_instead_of_standing_beside_it_for_good():
    car, trk, ca, cb, touched = _car_and_truck_turning_at_one_corner()
    assert car.lane.id != ca.id and trk.lane.id != cb.id  # both got round
    assert not touched


def test_keeping_its_usual_room_the_car_and_the_truck_stand_there_for_good(monkeypatch):
    """(the control)"""
    monkeypatch.setattr(World, "_clears", lambda self, veh, o, pad=0.1: False)
    car, trk, ca, cb, _ = _car_and_truck_turning_at_one_corner()
    assert car.lane.id == ca.id and trk.lane.id == cb.id


def test_nobody_is_created_overlapping_a_bus():
    """Designed city, rush hour, 9102: a bus was created 11 m from another bus's middle — inside it. The
    room kept round a new vehicle allows for how long the one already there is."""
    w = _bare(CITY)
    lane = max((ln for ln in w.map.lanes.values() if ln.kind == "drive"), key=lambda ln: ln.length)
    s0 = lane.length / 2
    bus = _veh(w, lane, s0, 0.0, kind="bus")
    w._rebuild_occ()
    w._rebuild_arrays()
    assert not w._spot_free(lane, s0 + 12.0)
    bus.kind, bus.length = "car", DIMS["car"][0]
    assert w._spot_free(lane, s0 + 12.0)


def _walk_comes_on_with_a_truck_still_clearing(v_truck):
    """Charlotte, merge in the rain, 9203: a truck went on the yellow at 11 m/s. The light turned red, WALK
    came on for the crossing it was heading for, and the person waiting there stepped off with it 5 m away.
    Does someone at the kerb step off the moment WALK comes on?"""
    w = _bare(CHARLOTTE)
    m = w.map
    cw = next(i["cw"] for n, links in m.ped_graph.items() for far, i in links
              if i.get("type") == "cross" and i["cw"].id == "cw_j1502_2")
    node, far = next((n, f) for n, links in m.ped_graph.items() for f, i in links
                     if n == "pc_j1502_4" and i.get("type") == "cross" and i["cw"].id == "cw_j1502_2")
    sg = m.signals[cw.signal]
    w.t = next(t / 10 for t in range(0, 3000) if sg.walk(cw.walk_group, t / 10) == "WALK")
    x, y = m.ped_nodes[node][:2]
    fx, fy = m.ped_nodes[far][:2]
    p = Ped(id=9001, x=x, y=y, node=node, z=m.ped_z.get(node, 0.0))  # (the junction is up on a deck)
    p.target_node, p.legs_left = far, 3
    p.waypoints = [("gate_cw", cw), ("go", fx, fy, m.ped_z.get(far, 0.0)), ("node", far)]
    w.peds[p.id] = p
    if v_truck is not None:
        ln = m.lanes["w804146898_1f:3~w111663662_1f:3"]
        trk = _veh(w, ln, 13.0, v_truck, kind="truck")
        trk.route = [ln.successors[0]]
    w._rebuild_occ()
    w._rebuild_arrays()
    w.step()
    return p.crosswalk is not None  # stepped off


def test_on_walk_nobody_steps_off_in_front_of_a_truck_still_clearing_the_junction():
    assert not _walk_comes_on_with_a_truck_still_clearing(10.8)
    assert _walk_comes_on_with_a_truck_still_clearing(None)  # (nobody coming: off they go)


def test_stepping_off_the_moment_walk_comes_on_they_walk_into_it(monkeypatch):
    """(the control)"""
    monkeypatch.setattr(World, "_ped_crosswalk_safe", lambda self, *a, **k: True)
    assert _walk_comes_on_with_a_truck_still_clearing(10.8)


def test_nobody_appears_just_in_front_of_a_car_coming_up_fast():
    """Designed city, merge in the rain, 9305: a car appeared at 13 m/s on a freeway lane 17 m in front of
    one doing 28 m/s. A vehicle only appears where whoever is coming up behind can fall in behind it."""
    w = _bare(CITY)
    lane = max((ln for ln in w.map.lanes.values() if ln.kind == "drive"), key=lambda ln: ln.length)
    s0 = lane.length / 2
    fast = _veh(w, lane, s0 - 25.0, 28.0)
    w._rebuild_occ()
    assert not w._room_behind(lane, s0, 13.0)
    fast.v = 13.0
    assert w._room_behind(lane, s0, 13.0)  # (one going the same speed 25 m back: room enough)


def _car_in_a_bus_swing_with_one_close_behind(bg=1.8):
    """Designed city, merge, 9304: a bus pulled out from a stop sign to turn left; a car on the main street,
    slowing to turn right into the same corner, stopped with its nose where the bus's body has to pass,
    and another car stopped 1.8 m behind it. Returns (did both get round, did the car ever touch the bus)."""
    w = _bare(CITY)
    L = w.map.lanes
    bus = _veh(w, L["w5202_5f:0~w5200_3b:0"], 1.3, 4.0, kind="bus")
    bus.route = ["w5200_3b:0"]
    cl = L["w5200_3f:0"]
    car = _veh(w, cl, 239.8, 1.4)
    car.route = ["w5200_3f:0~w5202_5b:0", "w5202_5b:0"]
    back = _veh(w, cl, 239.8 - 4.6 - bg, 1.4)
    back.route = list(car.route)
    w._rebuild_occ()
    w._rebuild_arrays()
    touched = False
    for _ in range(int(30.0 / 0.05)):
        w.step()
        touched |= _touch(car, bus)
    return car.lane.id == "w5202_5b:0" and bus.lane.id == "w5200_3b:0", touched


def test_the_car_behind_backs_up_too_so_the_one_in_the_bus_swing_can():
    through, touched = _car_in_a_bus_swing_with_one_close_behind()
    assert through and not touched


def test_with_nobody_asking_the_one_behind_they_all_stand_there(monkeypatch):
    """(the control)"""
    class Deaf(dict):
        def __setitem__(self, k, v):
            pass
    orig = World.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self._back_asks = Deaf()
    monkeypatch.setattr(World, "__init__", init)
    through, _ = _car_in_a_bus_swing_with_one_close_behind()
    assert not through
