"""Real-world OSM maps (sim/maps/osm.py): build, lane-graph integrity, routing, and a headless episode each."""
import json
import math
import multiprocessing as mp
import os
import time
import traceback

import numpy as np
import pytest

from nav.router import Route
from sim.maps.osm import LOCATIONS, available, build_osm

LOCS = available()
pytestmark = pytest.mark.skipif(not LOCS, reason="no OSM extracts in datasets/osm/")
EPISODE_S = 60.0

_maps: dict = {}


def _map(name):
    if name not in _maps:
        _maps[name] = build_osm(name)
    return _maps[name]


@pytest.mark.parametrize("name", LOCS)
def test_no_conflicting_greens(name):
    """Two streets that cross (or merge into the same lane) never have green together: at every signal,
    through / left movements sharing a phase come from the same street (same way or oncoming)."""
    from sim.maps.osm import _cross
    m = _map(name)
    by_sig = {}
    for ln in m.lanes.values():
        if ln.kind == "connector" and ln.signal and getattr(ln, "movement", "") in ("straight", "left"):
            by_sig.setdefault(ln.signal, []).append(ln)
    bad = []
    for sid, cs in by_sig.items():
        for a in cs:
            for b in cs:
                if a.id >= b.id or a.phase.replace("_left", "") != b.phase.replace("_left", ""):
                    continue
                pa, pb = next(iter(a.predecessors), None), next(iter(b.predecessors), None)
                if pa is None or pb is None or pa.split(":")[0] == pb.split(":")[0]:
                    continue
                d = abs((m.lanes[pa].poly.hv[-1] - m.lanes[pb].poly.hv[-1] + math.pi) % (2 * math.pi) - math.pi)
                if d < math.radians(35) or d > math.radians(145):
                    continue  # the same street
                if (set(a.successors) & set(b.successors)) or _cross(a.poly.pts, b.poly.pts):
                    bad.append((sid, a.id, b.id, a.phase))
    assert len({q[0] for q in bad}) <= max(1, len(by_sig) // 100), bad[:6]


def test_registry_is_complete():
    for name, loc in LOCATIONS.items():
        assert {"file", "state", "city", "bbox", "desc"} <= set(loc), name
        s, w, n, e = loc["bbox"]
        assert s < n and w < e
        # small enough to drive around: ≤ ~1.5 km² (lat/lon box → metres)
        area = (n - s) * 111.2 * (e - w) * 111.2 * math.cos(math.radians((s + n) / 2))
        # whole-city maps (downtown + its interstates) are allowed to be big: traffic lives in a bubble
        assert area < (40.0 if loc.get("whole_city") else 1.6), (name, area)
    assert len(LOCATIONS) >= 10


@pytest.mark.parametrize("name", LOCS)
def test_location_builds(name):
    t0 = time.perf_counter()
    m = build_osm(name)
    dt = time.perf_counter() - t0
    drive = [l for l in m.lanes.values() if l.kind == "drive"]
    conn = [l for l in m.lanes.values() if l.kind == "connector"]
    assert len(drive) > 100 and len(conn) > 100
    assert m.name == f"osm:{name}"
    assert len(m.destinations) >= 6
    assert m.spawn_lanes and m.ego_spawn_lanes
    assert dt < 60.0  # whole city with real terrain, 10k buildings and right-of-way: ~23 s idle, ~35 s on a busy machine
    # every lane's speed limit is a sane US value and lane widths are 3.4–3.7 m
    for ln in drive:
        assert 5 * 0.44704 <= ln.speed_limit <= 70 * 0.44704
        assert 3.4 <= ln.width <= 3.7
    # the visualizer payload serialises
    json.dumps(m.to_json())


@pytest.mark.parametrize("name", LOCS)
def test_lane_graph_consistency(name):
    m = _map(name)
    lanes = m.lanes
    hx, hy = m.bounds[2] - 30.0, m.bounds[3] - 30.0  # bbox half-extent (bounds = bbox ± 30 m)
    for ln in lanes.values():
        assert ln.length > 0.5, ln.id
        for s in ln.successors:
            assert s in lanes, (ln.id, s)
            assert ln.id in lanes[s].predecessors
            gap = np.hypot(*(lanes[s].poly.pts[0] - ln.poly.pts[-1]))
            assert gap < 0.5, (ln.id, s, gap)
        for p in ln.predecessors:
            assert p in lanes, (ln.id, p)
            assert ln.id in lanes[p].successors
        assert len(set(ln.successors)) == len(ln.successors)
        if ln.left:
            assert lanes[ln.left].right == ln.id and lanes[ln.left].kind == ln.kind
        if ln.right:
            assert lanes[ln.right].left == ln.id and lanes[ln.right].kind == ln.kind
        if ln.kind == "connector":
            a, b = ln.id.split("~")
            assert ln.predecessors == [a] and ln.successors == [b]
            assert ln.movement in ("straight", "left", "right") and ln.node
            assert ln.lc_ok_until < 0
            if ln.signal is not None:
                sp = m.signals[ln.signal]
                assert ln.phase in {p for p, _ in sp.phases}
        else:
            assert ln.signal is None
        if not ln.successors:  # only lanes leaving the map may end: no dead ends mid-map
            x, y = ln.poly.pts[-1]
            assert max(abs(x) - hx, abs(y) - hy) > -12.0, (ln.id, x, y)
    names = {p for sp in m.signals.values() for p, _ in sp.phases}
    groups = ("ns", "ew", "p3", "p4", "p5")  # one per street; p3.. only where three or more streets cross
    assert names <= {g + sfx for g in groups for sfx in ("", "_Y", "_left", "_left_Y")} | {"AR"}
    for cw in m.crosswalks:
        assert cw.walk_group in groups
        if cw.signal is None:  # stop-sign / residential corner: a legal, unpainted crossing
            assert not cw.marked
            continue
        assert cw.signal in m.signals and cw.marked
        assert cw.walk_group in {p for p, _ in m.signals[cw.signal].phases}
    for u, edges in m.ped_graph.items():
        assert u in m.ped_nodes
        for v, info in edges:
            assert v in m.ped_nodes
            if info["type"] == "walk":
                assert all(q in m.ped_nodes for q in info["edge"] + (info["opp"] or ()))
    for e1, e2 in m.ped_road_edges:
        assert all(q in m.ped_nodes for q in e1 + e2)
    for d in m.destinations:
        assert d.lane in lanes and 0.0 <= d.s <= lanes[d.lane].length
    for lid in m.spawn_lanes:
        assert lid in lanes and not lanes[lid].predecessors and lanes[lid].kind == "drive"
    for lid in m.ego_spawn_lanes:
        assert lid in lanes and lanes[lid].kind == "drive"


@pytest.mark.parametrize("name", LOCS)
def test_router_reaches_destinations(name):
    m = _map(name)
    routes = [Route(m, d) for d in m.destinations]
    # destinations sit on the strongly connected core: reachable from every ego start
    for r in routes:
        assert all(r.cost(l, 0.0) < float("inf") for l in m.ego_spawn_lanes[:25]), r.dest.id
    # traffic entering at the map edge can get to them too
    best = max(m.spawn_lanes, key=lambda sp: sum(r.cost(sp, 0.0) < float("inf") for r in routes))
    reached = [r for r in routes if r.cost(best, 0.0) < float("inf")]
    assert len(reached) >= 3, [r.dest.id for r in reached]
    # turn-by-turn walk all the way to the destination lane. (Route.walk only looks one lane change
    # ahead, so trips that need two lane changes in a row before a turn can loop: not all arrive.)
    arrived = []
    for r in reached:
        steps = list(r.walk(best, 0.0, max_dist=1e6))
        if steps[-1][0] == "arrive":
            assert steps[-1][1] == r.dest.lane
            arrived.append(r.dest.id)
    assert len(arrived) >= 3, arrived


def _episode(name: str) -> dict:
    try:
        from harness.session import Session
        from sim.world import DT

        s = Session(f"osm:{name}", "normal", 7)
        for _ in range(int(EPISODE_S / DT)):
            s.step()
        w = s.world
        return {"name": name, "t": w.t, "distance_m": s.distance_m, "collisions": len(w.ego_collisions),
                "vehicles": len(w.vehicles), "peds": len(w.peds), "signals": len(s.state_json()["signals"])}
    except Exception:
        return {"name": name, "error": traceback.format_exc()}


def test_headless_episodes_run():
    """60 s planner-driven Session on every location (normal stress) runs without exceptions."""
    workers = max(1, min(len(LOCS), (os.cpu_count() or 2) - 1))
    if workers > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            results = pool.map(_episode, LOCS)
    else:
        results = [_episode(n) for n in LOCS]
    errors = [f"{r['name']}:\n{r['error']}" for r in results if "error" in r]
    assert not errors, "\n".join(errors)
    for r in results:
        assert r["t"] >= EPISODE_S - 0.1
        assert r["vehicles"] > 10, r  # traffic spawned and kept flowing in from the map edges


# ---------------------------------------------------------------- lanes keep their order where roads join
def test_lane_links_keep_the_order_and_leave_no_lane_out():
    """Side-by-side roads against the one road they join (or leave): every lane on both sides is linked, no
    link crosses another, and where two lanes must share one they are neighbours at the seam of two roads."""
    from sim.maps.osm import _Builder

    assert _Builder._lane_links([3, 1], 4) == [(0, 0), (1, 1), (2, 2), (3, 3)]  # the ramp adds a lane
    assert _Builder._lane_links([3, 1], 3) == [(0, 0), (1, 1), (2, 2), (3, 2)]  # the ramp joins the right lane
    assert _Builder._lane_links([1, 3], 3) == [(0, 0), (1, 0), (2, 1), (3, 2)]  # ... from the left: the left lane
    for counts in ([1, 1], [2, 1], [1, 2], [3, 1], [1, 3], [2, 2], [4, 1], [2, 1, 1], [1, 3, 1], [3, 2]):
        m = sum(counts)
        for n in range(1, 7):
            links = _Builder._lane_links(counts, n)
            assert {i for i, _ in links} == set(range(m)), (counts, n, links)
            assert {j for _, j in links} == set(range(n)), (counts, n, links)
            s = sorted(links)
            assert all(a[1] <= b[1] for a, b in zip(s, s[1:])), (counts, n, links)
            if 0 < m - n <= len(counts) - 1:  # a seam for every lane too many: lanes only share across one
                seams = set(np.cumsum(counts)[:-1] - 1)
                shared = [i for (i, j), (i2, j2) in zip(s, s[1:]) if j == j2]
                assert set(shared) <= seams, (counts, n, links)


def _needless_crossings(m) -> list:
    """Straight-through connectors of one junction, from the same road or into the same road, whose paths
    cross: traffic that swaps sides for no reason on its way through a merge or a fork."""
    by_node: dict = {}
    for l in m.lanes.values():
        if l.kind == "connector" and getattr(l, "movement", None) == "straight" and getattr(l, "node", None):
            by_node.setdefault(l.node, []).append(l)

    def pts(l):
        return np.array([l.poly.at(float(s))[:2] for s in np.linspace(0, l.length, max(6, int(l.length / 2)))],
                        dtype=float)

    def cross(A, B):
        for i in range(len(A) - 1):
            p, r = A[i], A[i + 1] - A[i]
            for j in range(len(B) - 1):
                q, s = B[j], B[j + 1] - B[j]
                den = r[0] * s[1] - r[1] * s[0]
                if abs(den) < 1e-9:
                    continue
                t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
                u = ((q[0] - p[0]) * r[1] - (q[1] - p[1]) * r[0]) / den
                if 0.02 < t < 0.98 and 0.02 < u < 0.98:
                    return True
        return False

    found = []
    for L in by_node.values():
        P = {l.id: pts(l) for l in L} if len(L) > 1 else {}
        for i in range(len(L)):
            for j in range(i + 1, len(L)):
                (ia, oa), (ib, ob) = L[i].id.split("~"), L[j].id.split("~")
                if ia == ib or oa == ob:
                    continue
                if ia.rsplit(":", 1)[0] != ib.rsplit(":", 1)[0] and oa.rsplit(":", 1)[0] != ob.rsplit(":", 1)[0]:
                    continue  # two different roads crossing each other: a real crossing
                if cross(P[L[i].id], P[L[j].id]):
                    found.append((L[i].id, L[j].id))
    return found


@pytest.mark.parametrize("name,most", [("queen_city", 0), ("charlotte_uptown", 5)])
def test_merging_and_forking_lanes_do_not_swap_sides(name, most):
    """Where a ramp joins or a road splits, the lanes keep their left-to-right order through the junction
    (matched lane by nearest lane, Charlotte had 94 of these crossings, 69 of them on its freeways)."""
    if name not in LOCS:
        pytest.skip(f"no extract for {name}")
    found = _needless_crossings(_map(name))
    assert len(found) <= most, found[:10]


# ---------------------------------------------------------------- geometry a vehicle can actually drive
def _tightest(P, over=4.0) -> float:
    """Tightest radius of a polyline, measured over `over` metres of it."""
    d = np.diff(P, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
    ss = np.arange(0.0, s[-1], 1.0)
    X, Y = np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])
    h = np.unwrap(np.arctan2(np.diff(Y), np.diff(X)))
    n = int(over)
    return over / max(float(np.abs(h[n:] - h[:-n]).max()), 1e-9) if len(h) > n else 1e9


def test_a_square_corner_in_a_street_is_rounded_to_what_a_vehicle_can_take():
    """A street drawn as two straight legs: the importer's general smoothing leaves a corner of a few metres'
    radius (a truck's tail swings into the oncoming lane on it); eased, the bend is one a vehicle can take,
    and the street is not moved anywhere else."""
    from sim.maps.osm import _ease, _resample, _smooth

    P = _smooth(_resample(np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 60.0]])))
    assert _tightest(P) < 6.0  # control: as it was
    Q = _ease(P, 10.0)
    assert _tightest(Q) > 8.5
    assert np.allclose(Q[0], P[0]) and np.allclose(Q[-1], P[-1])
    far = np.hypot(P[:, 0] - 60.0, P[:, 1]) > 30.0
    assert float(np.abs(Q[far] - P[far]).max()) < 0.05
    t = np.linspace(0.0, math.pi / 2, 60)
    gentle = _resample(30.0 * np.c_[np.sin(t), 1.0 - np.cos(t)])
    assert np.allclose(_ease(gentle, 10.0), gentle)  # a bend that already passes is not touched


def test_a_turn_that_doubles_back_in_a_hook_is_told_from_a_turn():
    """Two roads meeting in a narrow V: the 'left' from one into the other runs 60 m along it and then turns
    back on the spot. No car steers that; an ordinary left across a junction or a right round a kerb it does."""
    from sim.geometry import Polyline
    from sim.maps.osm import _cubic, _hooked

    assert _hooked(Polyline(_cubic((0.0, 0.0), 0.0, (58.0, 5.0), math.radians(166), k=0.39)))
    assert not _hooked(Polyline(_cubic((0.0, 0.0), 0.0, (12.0, 12.0), math.pi / 2, k=0.39)))
    assert not _hooked(Polyline(_cubic((0.0, 0.0), 0.0, (6.5, -6.5), -math.pi / 2, k=0.39)))


def _nose_to_nose(m) -> set:
    """Pairs of road lanes (not turn paths) on the same level that run in opposite directions on the same
    strip of road: within 1.5 m of each other for 4 m or more."""
    rows = []
    for lid, ln in m.lanes.items():
        if ln.kind not in ("drive", "ramp"):
            continue
        ss = np.arange(1.0, max(ln.length - 1.0, 1.1), 2.0)
        x, y, h = ln.poly.at(ss)
        rows += [(lid, float(a), float(b), float(c)) for a, b, c in zip(x, y, h)]
    g: dict = {}
    for r in rows:
        g.setdefault((int(r[1] // 6), int(r[2] // 6)), []).append(r)
    n: dict = {}
    for r in rows:
        la = m.lanes[r[0]]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in g.get((int(r[1] // 6) + dx, int(r[2] // 6) + dy), ()):
                    lb = m.lanes[q[0]]
                    if q[0] <= r[0] or (la.level is not None and lb.level is not None and la.level != lb.level):
                        continue
                    if math.hypot(r[1] - q[1], r[2] - q[2]) < 1.5 \
                            and abs((r[3] - q[3] + math.pi) % (2 * math.pi) - math.pi) > 2.6:
                        n[(r[0], q[0])] = n.get((r[0], q[0]), 0) + 1
    return {k for k, v in n.items() if v >= 2}


@pytest.mark.parametrize("name,most", [("queen_city", 0), ("charlotte_uptown", 3)])
def test_no_two_road_lanes_run_nose_to_nose_on_one_strip(name, most):
    """The two halves of a divided road drawn closer together than they are wide used to put their inner
    lanes on one line, head-on (11 pairs on the Charlotte map; two cars stood bumper to bumper there for
    good). They are moved apart like any other overlapping carriageways."""
    if name not in LOCS:
        pytest.skip(f"no extract for {name}")
    found = _nose_to_nose(_map(name))
    assert len(found) <= most, sorted(found)[:10]


@pytest.mark.parametrize("name", ["queen_city", "charlotte_uptown"])
def test_no_lane_has_another_turn_path_of_its_junction_on_top_of_it_before_it_ends(name):
    """Where a slip road joins, its lanes are set back further than the main road's, and its turn path ran
    alongside the main road's last 15-20 m closer than two cars are wide: two lanes on one strip, and the
    drivers on them told nothing about each other until the junction (18 turn paths on the Charlotte map).
    The overlapped lane now ends before the first such place. What is left is pieces of road too short to
    set back (a few metres between two junctions)."""
    if name not in LOCS:
        pytest.skip(f"no extract for {name}")
    from sim.maps.osm import STRIP_KEEP, _on_one_strip
    m = _map(name)
    left = _on_one_strip(m)
    if name == "queen_city":
        assert not left
    for (eid, end), need in left.items():
        ls = [l for l in m.lanes.values() if l.kind == "drive" and l.id.rsplit(":", 1)[0][:-1] == eid]
        assert ls and max(l.length for l in ls) <= STRIP_KEEP + 1.0, (eid, end, round(need, 1), [round(l.length, 1) for l in ls])
    assert len(left) <= 10, sorted(left)


@pytest.mark.parametrize("name", ["queen_city", "charlotte_uptown"])
def test_no_road_lane_has_a_bend_no_vehicle_can_take(name):
    """Inside a road (not a turn path) no lane bends tighter than 5 m radius (48 lanes on the Charlotte map
    were under 6 m before street corners were eased; the designed city has none under 10 m)."""
    if name not in LOCS:
        pytest.skip(f"no extract for {name}")
    bad = []
    for lid, ln in _map(name).lanes.items():
        if ln.kind == "drive" and ln.length >= 12.0:
            x, y, _ = ln.poly.at(np.arange(0.0, ln.length + 1e-6, 1.0))
            r = _tightest(np.c_[x, y])
            if r < 5.0:
                bad.append((lid, round(r, 1)))
    assert not bad, bad[:10]
