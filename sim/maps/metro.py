"""Metro map: the city grid joined to the highway by two ramp connectors.

Layout (metres, +y = north):
  * straight highway along y≈0 (eastbound lanes at y≈-5..-16, ramps fan out to y≈-71)
  * 4×4 city grid with origin (900, -900): its north border row sits at y=-150, x=900..1650
  * "Exit 12 – Maple Rd" off-ramp (ramp_off_3) curves into the city, entering southbound on 4th Ave
  * city northbound on 2nd Ave leaves the grid and feeds the "Harbor Dr" on-ramp (ramp_on_5)
So a trip can go city → highway → exit → city, with lane changes, merges and exits on the way.
"""
from __future__ import annotations

import numpy as np

from ..geometry import Polyline
from ..roadmap import MPH, Lane, RoadMap
from .city import build_city
from .highway import build_highway

CITY_ORIGIN = (900.0, -900.0)


def _cubic(p0, h0, p3, h3, n=60, k=0.4):
    p0, p3 = np.asarray(p0, float), np.asarray(p3, float)
    d = float(np.linalg.norm(p3 - p0))
    p1 = p0 + k * d * np.array([np.cos(h0), np.sin(h0)])
    p2 = p3 - k * d * np.array([np.cos(h3), np.sin(h3)])
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def _ribbon(poly: Polyline, half: float):
    nrm = np.stack([np.sin(poly.hv), -np.cos(poly.hv)], 1)
    left = poly.pts - half * nrm
    right = poly.pts + half * nrm
    return left, right


def _find(m: RoadMap, prefix: str, suffix: str):
    for lid in m.lanes:
        if lid.startswith(prefix) and lid.endswith(suffix):
            return m.lanes[lid]
    raise KeyError(prefix + "…" + suffix)


def build_metro(seed: int = 0) -> RoadMap:
    hw = build_highway(seed=seed, amp=0.0, y0=0.0)
    city = build_city(seed=seed, origin=CITY_ORIGIN)
    m = RoadMap("metro")
    m.ruleset = city.ruleset
    for src in (city, hw):
        m.lanes.update(src.lanes)
        m.signals.update(src.signals)
        m.crosswalks += src.crosswalks
        m.destinations += src.destinations
        m.spawn_lanes += src.spawn_lanes
        m.bike_spawn_lanes += src.bike_spawn_lanes
        m.ped_graph.update(src.ped_graph)
        m.ped_nodes.update(src.ped_nodes)
        m.ped_road_edges += src.ped_road_edges

    # --- connectors (keep the inbound/outbound city stubs; just give them a neighbour)
    off = m.lanes["ramp_off_3"]
    city_in = _find(m, "n4_5>n4_4", ":1")       # southbound into the grid on the east side
    city_out = _find(m, "n2_4>n2_5", ":1")      # northbound out of the grid
    on = m.lanes["ramp_on_5"]
    conns = []
    x0, y0, h0 = off.poly.at(off.length)
    x1, y1, h1 = city_in.poly.at(0.0)
    pts = _cubic((x0, y0), float(h0), (x1, y1), float(h1))
    c1 = Lane("conn_exit12_city", Polyline(pts), 3.6, "ramp", "Maple Rd", 30 * MPH)
    c1.lc_ok_until = -1.0
    x0, y0, h0 = city_out.poly.at(city_out.length)
    x1, y1, h1 = on.poly.at(0.0)
    pts = _cubic((x0, y0), float(h0), (x1, y1), float(h1))
    c2 = Lane("conn_city_harbor", Polyline(pts), 3.6, "ramp", "Harbor Dr", 35 * MPH)
    c2.lc_ok_until = -1.0
    for c in (c1, c2):
        m.add_lane(c)
        conns.append(c)
    m.link("ramp_off_3", c1.id)
    m.link(c1.id, city_in.id)
    m.link(city_out.id, c2.id)
    m.link(c2.id, "ramp_on_5")
    # the city stub is no longer a map entry point for traffic, and the on-ramp is fed from the city
    for lid in (city_in.id, "ramp_on_5"):
        if lid in m.spawn_lanes and lid != "ramp_on_5":
            m.spawn_lanes.remove(lid)

    # --- render: union of both maps + connector ribbons
    xs0, ys0, xs1, ys1 = zip(city.bounds, hw.bounds)
    b = (min(city.bounds[0], hw.bounds[0]), min(city.bounds[1], hw.bounds[1]),
         max(city.bounds[2], hw.bounds[2]), max(city.bounds[3], hw.bounds[3]))
    surfaces = [{"kind": "grass", "poly": [[b[0] - 80, b[1] - 80], [b[2] + 80, b[1] - 80],
                                           [b[2] + 80, b[3] + 80], [b[0] - 80, b[3] + 80]]}]
    surfaces += [s for s in city.render["surfaces"] if s["kind"] != "grass"]
    surfaces += [s for s in hw.render["surfaces"] if s["kind"] != "grass"]
    marks = city.render["marks"] + hw.render["marks"]
    for c in conns:
        left, right = _ribbon(c.poly, c.width / 2 + 0.5)
        surfaces.append({"kind": "ramp", "poly": np.round(np.vstack([left, right[::-1]]), 2).tolist()})
        marks.append({"pts": np.round(left[::3], 2).tolist(), "color": "white", "style": "solid"})
        marks.append({"pts": np.round(right[::3], 2).tolist(), "color": "white", "style": "solid"})
    labels = city.render.get("labels", []) + hw.render.get("labels", [])
    m.render = {"surfaces": surfaces, "marks": marks,
                "stoplines": city.render.get("stoplines", []) + hw.render.get("stoplines", []),
                "labels": labels}
    m.bounds = b
    m.finalize()
    return m
