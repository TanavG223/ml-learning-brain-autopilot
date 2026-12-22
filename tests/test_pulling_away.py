"""Pulling away: into a bend at the speed the bend allows, and never left standing on an open road.

Designed city, rush hour, seed 9102: a left turn on a flashing yellow arrow with nothing coming. The car
stood at the line for 25 s. Its normal way of driving on ("follow") ran 10 % over the speed it had itself
set for the bend, so that option was thrown out; the gentler ones lost to standing still by a small
"somebody is at the kerb" cost; and because the words it produced for standing there began with
"Slowing: too fast for curve" it did not even count itself as stalled."""
import math
import types

import numpy as np
import pytest

from brain.hdmap import Crosswalk as MapCrosswalk, turn_path
from brainview import sync
from planner.ego import PROFILES, Cand, EgoPlanner, K
from sim.agents import Ped
from sim.roadmap import Crosswalk
from sim.scenarios import place_ego
from harness.session import Session

CITY = "osm:queen_city"


@pytest.fixture(autouse=True)
def _fresh_maps():
    """Some tests paint a crosswalk on the map: neither side keeps it for the next test."""
    import brain.driver
    yield
    brain.driver._MAPS.clear()


def _empty(map_name=CITY):
    s = Session(map_name, "off", seed=3)
    w = s.world
    w._bubble = None
    for k in [k for k, o in w.vehicles.items() if not o.is_ego]:
        del w.vehicles[k]
    w.peds.clear()
    w._rebuild_occ()
    w._rebuild_arrays()
    return s


def _into_turns(s, v0s=(0.0, 3.0, 6.0), n=60, look=True):
    """Pull away / roll from the line into every kind of turn with nothing else on the road:
    -> the most sideways acceleration the 'follow' option plans, over what the bend allows, per turn."""
    w, P = s.world, s.planner
    lanes = P.world.map.lanes  # the brain's own map
    prof = P.cond.adapt(PROFILES[s.profile])
    seen, out = set(), []
    for ln in lanes.values():
        if ln.kind != "drive" or ln.is_bike or ln.length < 40 or not ln.successors:
            continue
        conn = lanes[ln.successors[0]]  # (no route: the path follows the first way on)
        if not turn_path(conn) or conn.movement not in ("left", "right") or conn.length < 8:
            continue
        shape = (conn.movement, round(conn.length), round(float(conn.poly.at(conn.length)[2] - conn.poly.at(0.0)[2]), 1))
        if shape in seen:
            continue
        seen.add(shape)
        for v0 in v0s:
            place_ego(w, ln.id, ln.length - w.ego.length / 2 - 0.3 - 2.0 * v0, v0)
            e = sync(s).ego
            o = P._make_option("keep", ln, e.s, np.zeros(K), None, prof, 45.0)
            o.stop_s, o.lead_gap, o.ped_cap = None, None, None  # the bend alone
            o.vcap = o.vcurve
            if not look:
                o.vcurve = None
            c = Cand("follow", o, "follow", 0.0)
            P._rollout(c, e, prof, 15.0)
            lat = c.v * c.v * np.interp(c.s, o.ps, o.kap)
            out.append((float(lat.max()) - prof["lat"], shape, v0))
        if len(seen) >= n:
            break
    assert len(seen) >= 10, "too few turns on this map to say anything"
    return out


def test_pulling_away_into_a_turn_keeps_to_the_speed_the_bend_allows():
    worst = max(_into_turns(_empty()))
    assert worst[0] <= 0.5, f"{worst[0]:.2f} m/s2 over the limit into {worst[1]} from {worst[2]} m/s"


def test_without_looking_ahead_along_the_bend_it_runs_wide_of_its_own_limit():
    """(what the test above is worth: the old follow rule fails it)"""
    over = [r for r in _into_turns(_empty(), look=False) if r[0] > 0.5]
    assert over, "no turn on this map is tight enough to show the difference"


@pytest.mark.parametrize("words", ["Slowing: too fast for curve (6.4 m/s² lateral)", "Slowing: lane ends"])
def test_standing_on_an_open_road_counts_as_stalled_whatever_words_came_out(monkeypatch, words):
    s = _empty("city")
    w, P = s.world, s.planner
    ln = max((l for l in w.map.lanes.values() if l.kind == "drive" and not l.is_bike and l.signal is None),
             key=lambda l: l.length)
    assert ln.length > 60
    place_ego(w, ln.id, 10.0, 0.0)
    monkeypatch.setattr(type(P), "_explain", lambda self, *a, **k: (words, []))
    P._stall_since = None
    s.plan = None
    s.step()
    assert P._stall_since is not None


# ---- a crosswalk that lies at an angle ---------------------------------------------------------------------
def _slanted_crossing(v_ego, back, ped_side=4.0, toward=True):
    """A crosswalk painted at 45 degrees across our lane, its middle `back` m ahead of us, with someone on it
    `ped_side` m to the left of our path walking towards it (or away): the option to keep the lane."""
    s = _empty("city")
    w, P = s.world, s.planner
    ln = max((l for l in w.map.lanes.values() if l.kind == "drive" and not l.is_bike and l.signal is None),
             key=lambda l: l.length)
    place_ego(w, ln.id, 12.0, v_ego)
    e = w.ego
    c, sn = math.cos(e.h), math.sin(e.h)
    mx, my = e.x + back * c, e.y + back * sn
    a = e.h + math.pi / 4  # the way the crossing runs
    ua, va = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    poly = [(mx + i * 10.0 * ua[0] + j * 1.5 * va[0], my + i * 10.0 * ua[1] + j * 1.5 * va[1])
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    cw = Crosswalk("cw_slanted", "n", None, "ns", (mx - 10 * ua[0], my - 10 * ua[1]), (mx + 10 * ua[0], my + 10 * ua[1]), poly)
    w.map.crosswalks.append(cw)
    w.map._cw_grid = None
    bm = P.world.map  # ... painted on the brain's map as well: it is what the car knows of the road
    bm.crosswalks.append(MapCrosswalk(cw.id, cw.node, cw.signal, cw.walk_group, cw.a, cw.b, cw.poly))
    bm._cw_grid = None
    P._index_crosswalks()
    d = ped_side / math.sin(math.pi / 4)  # along the crossing, so that they are `ped_side` off our path
    p = Ped(w._id(), mx + d * ua[0], my + d * ua[1], next(iter(w.map.ped_nodes)))
    p.crosswalk = cw.id
    sp = -1.3 if toward else 1.3
    p.vx, p.vy, p.v = sp * ua[0], sp * ua[1], 1.3
    w.peds[p.id] = p
    w._rebuild_arrays()
    e = sync(s).ego
    prof = P.cond.adapt(PROFILES[s.profile])
    P._v_des = 11.0  # (what a plan would have set: the speed it wants on this road)
    return P._make_option("keep", P.world.map.lanes[ln.id], e.s, np.zeros(K), None, prof, 45.0), e


def test_stops_before_the_paint_of_a_slanted_crosswalk_for_someone_walking_into_our_way():
    """Charlotte, rush hour: the box round a crosswalk lying at an angle reaches metres beyond its paint.
    Taking the box for the crossing, the car thought it was 'already on it' while still short of it and
    drove on to clear it — across the front of someone walking back into its path."""
    o, e = _slanted_crossing(v_ego=2.5, back=7.0)
    assert o.stop_s is not None and "pedestrian" in o.stop_why
    assert 0.3 < o.stop_s < 7.0 - e.length / 2  # short of the paint, not 'here, now'


def test_taking_the_box_round_it_for_the_crossing_it_drives_on(monkeypatch):
    """(what the test above is worth: with only the boxes, as it was, nothing asks it to stop)"""
    index = EgoPlanner._index_crosswalks

    def boxes_only(self):
        index(self)
        self._cw_edges = [(N, b + 1e9) for N, b in self._cw_edges]

    monkeypatch.setattr(EgoPlanner, "_index_crosswalks", boxes_only)
    o, e = _slanted_crossing(v_ego=2.5, back=7.0)
    assert o.stop_s is None


def test_someone_walking_away_from_our_path_on_it_does_not_hold_us():
    o, e = _slanted_crossing(v_ego=2.5, back=7.0, ped_side=7.5, toward=False)
    assert o.stop_s is None


# ---- a stop sign ---------------------------------------------------------------------------------------------
def test_a_crawl_is_not_a_stop_at_a_stop_sign():
    s = _empty("city")
    w, P = s.world, s.planner
    conn = types.SimpleNamespace(id="turn_x", control="stop", pri=0)
    bw = sync(s)
    bw.conflicts = lambda cid: []
    e = bw.ego
    e.v = 0.17
    assert P._sign_wait(conn, 4.0, 1.5, e) == "stop sign"  # creeping up to the line: not stopped yet
    e.v = 0.0
    assert P._sign_wait(conn, 4.0, 1.5, e) is None  # at rest at the line: now it may go
    e.v = 1.0
    assert P._sign_wait(conn, 2.0, 0.2, e) is None  # ...and pulling away it does not stop again
    assert P._sign_wait(types.SimpleNamespace(id="turn_y", control="stop", pri=0), 4.0, 1.5, e) == "stop sign"
