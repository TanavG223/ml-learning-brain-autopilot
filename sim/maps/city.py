"""Procedural signalised city grid: 2 lanes each way, bike lanes, sidewalks, crosswalks."""
from __future__ import annotations

import math
import random

import numpy as np

from ..geometry import Polyline, bezier2, line_intersection, sample_line
from ..roadmap import MPH, Crosswalk, Destination, Lane, RoadMap, SignalPlan

BLOCK = 150.0
LANE_W = 3.5
BIKE_OFF = 7.75
CURB = 8.5
SIDEWALK = 12.0
STOP = 13.0  # stop line distance from node centre
CW = 10.5  # crosswalk / corner offset
EW_NAMES = ["1st St", "2nd St", "3rd St", "4th St", "5th St", "6th St"]
NS_NAMES = ["Oak Ave", "Pine Ave", "Maple Ave", "Cedar Ave", "Elm Ave", "Birch Ave"]
PLACES = [
    ("d_city_hall", "City Hall", (1, 1), (2, 1)),
    ("d_library", "Central Library", (3, 2), (3, 3)),
    ("d_station", "Union Station", (4, 4), (3, 4)),
    ("d_park", "Riverside Park", (2, 4), (2, 3)),
    ("d_hospital", "Memorial Hospital", (4, 1), (4, 2)),
    ("d_market", "Market Square", (2, 2), (3, 2)),
    ("d_campus", "Tech Campus", (1, 3), (1, 4)),
    ("d_stadium", "Stadium", (3, 1), (2, 1)),
]


def nid(n):
    return f"n{n[0]}_{n[1]}"


def build_city(n: int = 4, seed: int = 0, origin=(0.0, 0.0), name: str = "city") -> RoadMap:
    rng = random.Random(seed)
    m = RoadMap(name)
    ox, oy = float(origin[0]), float(origin[1])
    limit = 25 * MPH

    def interior(p):
        return 1 <= p[0] <= n and 1 <= p[1] <= n

    def exists(p):
        i, j = p
        if interior(p):
            return True
        bi = i in (0, n + 1)
        bj = j in (0, n + 1)
        return (bi ^ bj) and (1 <= i <= n or 1 <= j <= n)

    def pos(p):
        return np.array([ox + p[0] * BLOCK, oy + p[1] * BLOCK], float)

    nodes = [(i, j) for i in range(n + 2) for j in range(n + 2) if exists((i, j))]
    roads = []
    for a in nodes:
        for d in ((1, 0), (0, 1)):
            b = (a[0] + d[0], a[1] + d[1])
            if exists(b) and (interior(a) or interior(b)):
                roads.append((a, b))

    def road_name(a, b):
        return EW_NAMES[a[1] - 1] if a[1] == b[1] else NS_NAMES[a[0] - 1]

    dl: dict = {}
    surfaces_sidewalk, surfaces_road, surfaces_bike, marks, labels, stoplines = [], [], [], [], [], []

    def strip(a, b, u, r, d0, d1):
        return [list(map(lambda v: round(float(v), 2), p)) for p in
                (a + r * d0, b + r * d0, b + r * d1, a + r * d1)]

    for (a, b) in roads:
        pa, pb = pos(a), pos(b)
        u = (pb - pa) / np.linalg.norm(pb - pa)
        r = np.array([u[1], -u[0]])
        name = road_name(a, b)
        # render: sidewalks/road over whole segment, extended into nodes
        ea = pa - u * (SIDEWALK if interior(a) else 0)
        eb = pb + u * (SIDEWALK if interior(b) else 0)
        surfaces_sidewalk.append({"kind": "sidewalk", "poly": strip(ea, eb, u, r, -SIDEWALK, SIDEWALK)})
        surfaces_road.append({"kind": "road", "poly": strip(pa, pb, u, r, -CURB, CURB)})
        ta = pa + u * (STOP if interior(a) else 0)
        tb = pb - u * (STOP if interior(b) else 0)
        for side in (1, -1):
            surfaces_bike.append({"kind": "bike", "poly": strip(ta, tb, u, r, side * 7.0, side * CURB)})
            marks.append({"pts": [list(np.round(ta + r * side * LANE_W, 2)), list(np.round(tb + r * side * LANE_W, 2))],
                          "color": "white", "style": "dashed"})
            marks.append({"pts": [list(np.round(ta + r * side * 7.0, 2)), list(np.round(tb + r * side * 7.0, 2))],
                          "color": "white", "style": "solid"})
        marks.append({"pts": [list(np.round(ta, 2)), list(np.round(tb, 2))], "color": "yellow", "style": "double"})
        mid = (pa + pb) / 2 + r * 0.0
        labels.append({"text": name, "x": round(float(mid[0]), 2), "y": round(float(mid[1]), 2),
                       "heading": round(math.atan2(u[1], u[0]), 4)})

        for (A, B) in ((a, b), (b, a)):
            PA, PB = pos(A), pos(B)
            uu = (PB - PA) / np.linalg.norm(PB - PA)
            rr = np.array([uu[1], -uu[0]])
            s0 = PA + uu * (STOP if interior(A) else 0.0)
            s1 = PB - uu * (STOP if interior(B) else 0.0)
            for k, off, w in ((0, 1.75, LANE_W), (1, 5.25, LANE_W), ("b", BIKE_OFF, 1.5)):
                lid = f"{nid(A)}>{nid(B)}:{k}"
                pts = sample_line(s0 + rr * off, s1 + rr * off, 2.0)
                is_bike = k == "b"
                ln = Lane(lid, Polyline(pts), w, "bike" if is_bike else "drive", name,
                          (15 * MPH) if is_bike else limit, is_bike=is_bike)
                L = ln.length
                ln.lc_ok_until = L - 25.0 if interior(B) else L - 5.0
                m.add_lane(ln)
                dl[(A, B, k)] = lid
                if not interior(A):
                    (m.bike_spawn_lanes if is_bike else m.spawn_lanes).append(lid)
            m.lanes[dl[(A, B, 0)]].right = dl[(A, B, 1)]
            m.lanes[dl[(A, B, 1)]].left = dl[(A, B, 0)]
            if interior(B):
                stoplines.append({"pts": [list(np.round(s1, 2)), list(np.round(s1 + rr * 7.0, 2))]})

    # intersections: signals, connectors, crosswalks
    surfaces_int = []
    nbrs = {p: [q for q in nodes if abs(q[0] - p[0]) + abs(q[1] - p[1]) == 1] for p in nodes}
    for P in nodes:
        if not interior(P):
            continue
        pp = pos(P)
        sid = f"sig_{P[0]}_{P[1]}"
        heads = []
        surfaces_int.append({"kind": "intersection", "poly": [
            [pp[0] - CURB, pp[1] - CURB], [pp[0] + CURB, pp[1] - CURB],
            [pp[0] + CURB, pp[1] + CURB], [pp[0] - CURB, pp[1] + CURB]]})
        for A in nbrs[P]:
            u_in = (pp - pos(A)) / BLOCK
            r_in = np.array([u_in[1], -u_in[0]])
            group = "ew" if abs(u_in[0]) > 0.5 else "ns"
            # US style: head on the FAR side of the intersection, over the lanes it controls
            hp = pp + u_in * 10.0 + r_in * 3.5
            heads.append({"x": round(float(hp[0]), 2), "y": round(float(hp[1]), 2),
                          "heading": round(math.atan2(-u_in[1], -u_in[0]), 4), "group": group})
            for C in nbrs[P]:
                if C == A:
                    continue
                u_out = (pos(C) - pp) / BLOCK
                if np.dot(u_in, u_out) > 0.9:
                    mv, ks = "straight", (0, 1, "b")
                elif np.dot(u_out, r_in) > 0.9:
                    mv, ks = "right", (1, "b")
                else:
                    mv, ks = "left", (0,)
                for k in ks:
                    lin = m.lanes[dl[(A, P, k)]]
                    lout = m.lanes[dl[(P, C, k)]]
                    p0 = lin.poly.pts[-1]
                    p2 = lout.poly.pts[0]
                    if mv == "straight":
                        pts = sample_line(p0, p2, 1.0)
                    else:
                        c = line_intersection(p0, u_in, p2, u_out)
                        pts = bezier2(p0, c, p2, 0.75)
                    cid = f"{lin.id}~{lout.id}"
                    is_bike = k == "b"
                    cn = Lane(cid, Polyline(pts), lin.width, "bike" if is_bike else "connector", lout.road,
                              lin.speed_limit, is_bike=is_bike)
                    cn.signal = sid
                    cn.phase = group + ("_left" if mv == "left" else "")
                    cn.movement = mv
                    cn.node = nid(P)
                    cn.lc_ok_until = -1.0
                    m.add_lane(cn)
                    m.link(lin.id, cid)
                    m.link(cid, lout.id)
        m.signals[sid] = SignalPlan(sid, float(pp[0]), float(pp[1]), offset=rng.uniform(0, 84.0), heads=heads)

        # crosswalks on the four legs
        for leg, (ax, ay, bx, by, grp) in {
            "e": (CW, CW, CW, -CW, "ns"), "w": (-CW, CW, -CW, -CW, "ns"),
            "n": (-CW, CW, CW, CW, "ew"), "s": (-CW, -CW, CW, -CW, "ew"),
        }.items():
            a = (pp[0] + ax, pp[1] + ay)
            b = (pp[0] + bx, pp[1] + by)
            if grp == "ns":
                x0, x1 = a[0] - 1.5, a[0] + 1.5
                y0, y1 = pp[1] - CURB, pp[1] + CURB
            else:
                x0, x1 = pp[0] - CURB, pp[0] + CURB
                y0, y1 = a[1] - 1.5, a[1] + 1.5
            poly = [(round(x0, 2), round(y0, 2)), (round(x1, 2), round(y0, 2)),
                    (round(x1, 2), round(y1, 2)), (round(x0, 2), round(y1, 2))]
            m.crosswalks.append(Crosswalk(f"cw_{P[0]}_{P[1]}_{leg}", nid(P), sid, grp, a, b, poly))

    # pedestrian graph (corners of interior intersections)
    def corner(P, qx, qy):
        return f"c{P[0]}_{P[1]}_{'p' if qx > 0 else 'm'}{'p' if qy > 0 else 'm'}"

    def add_edge(u, v, info):
        m.ped_graph.setdefault(u, []).append((v, info))
        m.ped_graph.setdefault(v, []).append((u, info))

    for P in nodes:
        if not interior(P):
            continue
        pp = pos(P)
        for qx in (1, -1):
            for qy in (1, -1):
                m.ped_nodes[corner(P, qx, qy)] = (pp[0] + qx * CW, pp[1] + qy * CW)
    cw_by_id = {c.id: c for c in m.crosswalks}
    for P in nodes:
        if not interior(P):
            continue
        i, j = P
        add_edge(corner(P, 1, 1), corner(P, 1, -1), {"type": "cross", "cw": cw_by_id[f"cw_{i}_{j}_e"]})
        add_edge(corner(P, -1, 1), corner(P, -1, -1), {"type": "cross", "cw": cw_by_id[f"cw_{i}_{j}_w"]})
        add_edge(corner(P, -1, 1), corner(P, 1, 1), {"type": "cross", "cw": cw_by_id[f"cw_{i}_{j}_n"]})
        add_edge(corner(P, -1, -1), corner(P, 1, -1), {"type": "cross", "cw": cw_by_id[f"cw_{i}_{j}_s"]})
        Q = (i + 1, j)
        if interior(Q):
            e1 = (corner(P, 1, 1), corner(Q, -1, 1))
            e2 = (corner(P, 1, -1), corner(Q, -1, -1))
            add_edge(*e1, {"type": "walk", "edge": e1, "opp": e2})
            add_edge(*e2, {"type": "walk", "edge": e2, "opp": e1})
            m.ped_road_edges.append((e1, e2))
        Q = (i, j + 1)
        if interior(Q):
            e1 = (corner(P, 1, 1), corner(Q, 1, -1))
            e2 = (corner(P, -1, 1), corner(Q, -1, -1))
            add_edge(*e1, {"type": "walk", "edge": e1, "opp": e2})
            add_edge(*e2, {"type": "walk", "edge": e2, "opp": e1})
            m.ped_road_edges.append((e1, e2))

    for did, place, A, B in PLACES:
        if (A, B, 1) not in dl:
            continue
        lid = dl[(A, B, 1)]
        ln = m.lanes[lid]
        m.destinations.append(Destination(did, f"{place} ({ln.road})", lid, ln.length * 0.5))

    W = (n + 1) * BLOCK
    m.bounds = (ox - 30.0, oy - 30.0, ox + W + 30.0, oy + W + 30.0)
    m.render = {
        "surfaces": [{"kind": "grass", "poly": [[ox - 60, oy - 60], [ox + W + 60, oy - 60], [ox + W + 60, oy + W + 60], [ox - 60, oy + W + 60]]}]
        + surfaces_sidewalk + surfaces_road + surfaces_int + surfaces_bike,
        "marks": marks,
        "stoplines": stoplines,
        "labels": labels,
    }
    m.finalize()
    return m
