"""Route lane preparation: the router has to know that a lane change needs room, say which lane the
route will need before the last block, and never plan a change where the dashed line has run out."""
import math

from nav.router import LC_COST, Route, lc_cost
from sim.geometry import Polyline
from sim.roadmap import Destination, Lane, RoadMap


def _two_lane_street(blocks, room_last, left_turn_from="b"):
    """`blocks` blocks of a two-lane street (lane a on the right, lane b on the left), joined by short
    straight connectors; after the last block only lane b can make the left turn to the destination.
    `room_last` = dashed line (m) on the last block."""
    m = RoadMap("test")
    x = 0.0
    prev = None
    for i in range(blocks):
        L = 100.0
        for k, y in (("a", 0.0), ("b", 3.5)):
            ln = Lane(f"{k}{i}", Polyline([(x, y), (x + L, y)]), 3.5, "drive", "Main St", 11.0)
            ln.lc_ok_until = room_last if i == blocks - 1 else L - 25.0
            m.add_lane(ln)
        m.lanes[f"a{i}"].left = f"b{i}"
        m.lanes[f"b{i}"].right = f"a{i}"
        if prev is not None:
            for k, y in (("a", 0.0), ("b", 3.5)):
                c = Lane(f"{k}{prev}~{k}{i}", Polyline([(x - 15.0, y), (x, y)]), 3.5, "connector", "Main St", 11.0)
                c.lc_ok_until = -1.0
                c.movement = "straight"
                m.add_lane(c)
                m.link(f"{k}{prev}", c.id)
                m.link(c.id, f"{k}{i}")
        prev = i
        x += L + 15.0
    xe = x - 15.0
    # past the last block: lane a can only go straight on (a long way round), lane b turns left
    m.add_lane(Lane("turn", Polyline([(xe, 3.5), (xe + 8.0, 8.0), (xe + 10.0, 20.0)]), 3.5, "connector", "Side St", 8.0))
    m.lanes["turn"].movement = "left"
    m.lanes["turn"].lc_ok_until = -1.0
    m.add_lane(Lane("side", Polyline([(xe + 10.0, 20.0), (xe + 10.0, 120.0)]), 3.5, "drive", "Side St", 11.0))
    m.add_lane(Lane("on", Polyline([(xe, 0.0), (xe + 900.0, 0.0)]), 3.5, "drive", "Main St", 11.0))
    m.add_lane(Lane("back", Polyline([(xe + 900.0, 0.0), (xe + 10.0, 20.0)]), 3.5, "drive", "Loop", 11.0))
    m.link(f"{left_turn_from}{blocks - 1}", "turn")
    m.link("turn", "side")
    m.link(f"a{blocks - 1}", "on")
    m.link("on", "back")
    m.link("back", "side")
    dest = Destination("d", "Side St", "side", 80.0)
    return m, Route(m, dest)


def test_lane_change_cost_grows_as_room_runs_out():
    assert lc_cost(200.0) == LC_COST
    assert lc_cost(40.0) > lc_cost(80.0) > lc_cost(200.0) - 1e-9
    assert math.isinf(lc_cost(3.0))


def test_route_names_the_needed_lane_blocks_ahead():
    m, r = _two_lane_street(3, 75.0)
    # in the right lane, two blocks before the left turn
    need = r.lane_need("a0", 10.0)
    assert need is not None and need[0] == "left" and need[1] == 1
    assert 250.0 < need[2] < 330.0  # metres to the last place the change can begin
    # the lane beside us is already the one the turn needs: change here, not on the last block
    assert r.early_lane_change("a0", 10.0) == "left"
    # once in it there is nothing to prepare, and no pull back to the right
    assert r.lane_need("b0", 10.0) is None
    assert r.early_lane_change("b0", 10.0) is None
    assert r.wanted_lane_change("b0", 10.0) is None


def test_no_lane_change_is_planned_where_the_dashed_line_has_run_out():
    # last block has no room at all: the change has to be made a block earlier, and the router says so
    m, r = _two_lane_street(3, 2.0)
    assert r.wanted_lane_change("a2", 0.0) is None
    assert r.wanted_lane_change("a1", 5.0) == "left"
    need = r.lane_need("a0", 10.0)
    assert need is not None and need[3] == "a1"
    # having failed to, the route honestly costs the long way round (no phantom change on block 3)
    assert r.cost("a2", 0.0) > r.cost("b2", 0.0) + 500.0


def test_lanes_that_both_lead_there_ask_for_nothing():
    m, r = _two_lane_street(3, 75.0)
    r2 = Route(m, Destination("far", "Main St", "on", 500.0))
    # going straight on from lane a: from lane b we need to come right, from lane a nothing
    assert r2.early_lane_change("a0", 10.0) is None and r2.lane_need("a0", 10.0) is None
    assert r2.early_lane_change("b0", 10.0) == "right"


# ---- a turn two lanes over -----------------------------------------------------------------------------------
def _three_lane_block(router):
    """One long block of three lanes (a right, b middle, c left); only lane a turns right to the destination,
    the others go straight on for a long way round. -> (map, route)."""
    m = RoadMap("test3")
    for k, y in (("a", 0.0), ("b", 3.5), ("c", 7.0)):
        ln = Lane(k, Polyline([(0.0, y), (400.0, y)]), 3.5, "drive", "Main St", 11.0)
        ln.lc_ok_until = 380.0
        m.add_lane(ln)
    m.lanes["a"].left, m.lanes["b"].right = "b", "a"
    m.lanes["b"].left, m.lanes["c"].right = "c", "b"
    m.add_lane(Lane("turn", Polyline([(400.0, 0.0), (408.0, -4.0), (410.0, -15.0)]), 3.5, "connector", "Side St", 8.0))
    m.lanes["turn"].movement, m.lanes["turn"].lc_ok_until = "right", -1.0
    m.add_lane(Lane("side", Polyline([(410.0, -15.0), (410.0, -115.0)]), 3.5, "drive", "Side St", 11.0))
    for k, y in (("b", 3.5), ("c", 7.0)):
        m.add_lane(Lane(f"{k}on", Polyline([(400.0, y), (2400.0, y)]), 3.5, "drive", "Main St", 11.0))
        m.link(k, f"{k}on")
    m.add_lane(Lane("loop", Polyline([(2400.0, 7.0), (410.0, -15.0)]), 3.5, "drive", "Loop", 11.0))
    m.link("bon", "loop")
    m.link("con", "loop")
    m.link("loop", "side")
    m.link("a", "turn")
    m.link("turn", "side")
    return m, router(m, Destination("d", "Side St", "side", 80.0))


def test_a_turn_two_lanes_over_is_wanted_from_the_far_lane():
    """Two lane changes away from the turn, the lane beside us is no better than ours by a single change
    (it needs another one too) — so the router used to say 'no change needed' until one lane away, and
    the referee counted the ~1 km jump in cost on reaching the next road as a missed turn (Queen City,
    snow, seed 9701). Both routers count a run of changes one way."""
    from sim.nav import Route as RefereeRoute
    for router in (Route, RefereeRoute):
        m, r = _three_lane_block(router)
        assert r.wanted_lane_change("c", 20.0) == "right"
        need = r.lane_need("c", 20.0)
        assert need is not None and need[0] == "right" and need[1] == 2
        # the cost from the far lane is the turn plus two lane changes, not the long way round
        assert r.cost("c", 20.0) < r.cost("a", 20.0) + 2 * lc_cost(360.0) + 1.0
        assert r.cost("c", 20.0) < r.follow_cost("c", 20.0) - 500.0
