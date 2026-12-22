"""Real US street networks from OpenStreetMap → lane-level RoadMap.

    m = build_osm("chicago_loop")          # or World("osm:chicago_loop", ...)

Pipeline (details and limitations: docs/osm_maps.md)
  1. parse the .osm XML with the stdlib (iterparse; cached per file)
  2. project to local metres (equirectangular about the bbox centre, +x east, +y north) and
     clip every drivable way to the location's bbox (boundary crossings become map entry/exit points)
  3. split ways at shared nodes, merge pass-through nodes, cluster nearby junction nodes (dual
     carriageways, offset T's) into one intersection, trim road ends back from each intersection
  4. per-direction lanes offset from the (smoothed) way centreline, right-hand traffic, lane 0 = leftmost
  5. connector lanes "in~out" across every intersection (cubic Béziers), movement straight/left/right
  6. keep the largest strongly connected lane component (+ the lanes feeding it / fed by it)
  7. OSM traffic_signals → SignalPlan (two approach groups ns/ew + protected lefts), crosswalks on
     every leg of a signalised junction + pedestrian graph
  8. destinations from named OSM places (fallback: named street corners), spawn lanes at the bbox
     boundary, render layers (roads, sidewalks, markings, stop lines, street-name labels)

Only signalised junctions get any traffic control. Unsignalised junctions are uncontrolled in the sim
(no stop / yield signs yet) — see docs/osm_maps.md.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import pickle
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..geometry import Polyline, offset_points
from ..roadmap import MPH, ZSTEP, Crosswalk, Destination, Lane, RoadMap, SignalPlan
from . import queen_city as _qc
from . import worldgen as _wg

ROOT = Path(__file__).resolve().parents[2]
OSM_DIR = ROOT / "datasets" / "osm"
EARTH_R = 6371008.8


def _bbox(lat: float, lon: float, half: float = 600.0):
    """(south, west, north, east) of a square of ±`half` metres around a point."""
    dlat = math.degrees(half / EARTH_R)
    dlon = dlat / math.cos(math.radians(lat))
    return (round(lat - dlat, 5), round(lon - dlon, 5), round(lat + dlat, 5), round(lon + dlon, 5))


# name -> where the extract is and which part of it becomes the sim map (bbox: S, W, N, E in degrees)
class _Locations(dict):
    """The registered places, plus every generated world (`world_<seed>`, sim/maps/worldgen.py): there is no
    end to those, so they are looked up on demand and never listed."""

    def __missing__(self, name):
        loc = _wg.location(name) if isinstance(name, str) else None
        if loc is None:
            raise KeyError(name)
        return loc

    def __contains__(self, name):
        return dict.__contains__(self, name) or (isinstance(name, str) and _wg.seed_of(name) is not None)

    def get(self, name, default=None):
        return self[name] if name in self else default


LOCATIONS: dict[str, dict] = _Locations({
    "boston_downtown": {
        "file": "boston_downtown.osm", "state": "MA", "city": "Boston", "bbox": _bbox(42.3555, -71.0600),
        "desc": "Downtown Crossing / Financial District: irregular colonial street pattern, many one-ways"},
    "chicago_loop": {
        "file": "chicago_loop.osm", "state": "IL", "city": "Chicago", "bbox": _bbox(41.8800, -87.6300),
        "desc": "The Loop: dense signalised grid of one-way streets under the 'L'"},
    "dc_downtown": {
        "file": "dc_downtown.osm", "state": "DC", "city": "Washington", "bbox": _bbox(38.9010, -77.0330),
        "desc": "Downtown DC: L'Enfant grid cut by diagonal avenues and traffic circles"},
    "la_downtown": {
        "file": "la_downtown.osm", "state": "CA", "city": "Los Angeles", "bbox": _bbox(34.0470, -118.2520),
        "desc": "Historic Core / Broadway: rotated grid of wide multi-lane arterials"},
    "manhattan_lower_midtown": {
        "file": "manhattan_lower_midtown.osm", "state": "NY", "city": "New York", "bbox": _bbox(40.7505, -73.9890),
        "desc": "Herald Square / 34th St: one-way avenues and cross streets plus Broadway's diagonal"},
    "miami_downtown": {
        "file": "miami_downtown.osm", "state": "FL", "city": "Miami", "bbox": _bbox(25.7745, -80.1930),
        "desc": "Downtown Miami: grid with one-way pairs and Biscayne Blvd"},
    "ngsim_lankershim": {
        "file": "ngsim_lankershim.osm", "state": "CA", "city": "Los Angeles (Universal City)",
        "bbox": _bbox(34.1415, -118.3620),
        "desc": "NGSIM Lankershim Blvd study corridor: signalised suburban arterial next to US-101"},
    "ngsim_peachtree": {
        "file": "ngsim_peachtree.osm", "state": "GA", "city": "Atlanta", "bbox": _bbox(33.7841, -84.3838),
        "desc": "NGSIM Peachtree St study corridor (10th–14th St), Midtown Atlanta"},
    "philly_center_city": {
        "file": "philly_center_city.osm", "state": "PA", "city": "Philadelphia", "bbox": _bbox(39.9510, -75.1620),
        "desc": "Center City around City Hall: Penn's grid of narrow one-way streets"},
    "phoenix_downtown": {
        "file": "phoenix_downtown.osm", "state": "AZ", "city": "Phoenix", "bbox": _bbox(33.4495, -112.0720),
        "desc": "Downtown Phoenix: wide Sun Belt grid with light rail couplet"},
    "pittsburgh_downtown": {
        "file": "pittsburgh_downtown.osm", "state": "PA", "city": "Pittsburgh", "bbox": _bbox(40.4410, -79.9980),
        "desc": "Golden Triangle: two skewed grids meeting at odd angles between the rivers"},
    "seattle_downtown": {
        "file": "seattle_downtown.osm", "state": "WA", "city": "Seattle", "bbox": _bbox(47.6075, -122.3360),
        "desc": "Downtown Seattle: steep one-way grid, two grids meeting along Pine/Stewart"},
    "sf_downtown": {
        "file": "sf_downtown.osm", "state": "CA", "city": "San Francisco", "bbox": _bbox(37.7895, -122.4010),
        "desc": "Financial District / SoMa edge: Market St splits two grids at 36°"},
    # --- fetched from Overpass for this module (extract slightly larger than the ≤1.5 km² sim bbox)
    "plano_preston": {
        "file": "plano_preston.osm", "state": "TX", "city": "Plano", "bbox": _bbox(33.0270, -96.7939),
        "desc": "Suburban arterials: Preston Rd × Park Blvd, 3+3 lanes, 40-45 mph, big signalised junctions"},
    "irvine_jamboree": {
        "file": "irvine_jamboree.osm", "state": "CA", "city": "Irvine", "bbox": _bbox(33.6850, -117.8508),
        "desc": "Suburban business district: Jamboree Rd × Main St, wide divided arterials"},
    "seattle_capitol_hill": {
        "file": "seattle_capitol_hill.osm", "state": "WA", "city": "Seattle",
        "bbox": _bbox(47.6152, -122.3212, half=580.0),
        "desc": "Capitol Hill: hillside residential grid with Broadway / Pike-Pine arterials"},
    "slc_downtown": {
        "file": "slc_downtown.osm", "state": "UT", "city": "Salt Lake City", "bbox": _bbox(40.7650, -111.8910),
        "desc": "Downtown Salt Lake City: 200 m blocks and extra-wide 132-ft streets"},
    "marfa_tx": {
        "file": "marfa_tx.osm", "state": "TX", "city": "Marfa", "bbox": _bbox(30.3095, -104.0225),
        "desc": "Rural West Texas: US-90 / US-67 two-lane highways through a small town grid"},
    # a whole downtown with its interstates: Uptown's grid inside the I-277 loop, I-77 on the west side
    "charlotte_uptown": {
        "file": "charlotte_uptown.osm", "state": "NC", "city": "Charlotte", "whole_city": True,
        "bbox": (35.2005, -80.8725, 35.2495, -80.8175),
        "desc": "Uptown Charlotte: Tryon/Trade grid, the I-277 inner loop (Brookshire + Belk Fwys) and I-77",
        # curated trip ends (real landmarks); freeway trip ends are added automatically
        "places": [("Bank of America Stadium", 35.2258, -80.8528), ("Spectrum Center", 35.2251, -80.8392),
                   ("Truist Field", 35.2283, -80.8483), ("Charlotte Convention Center", 35.2219, -80.8395),
                   ("Discovery Place Science", 35.2296, -80.8411), ("Atrium Health Carolinas Medical Center", 35.2052, -80.8384),
                   ("Johnson C. Smith University", 35.2435, -80.8590), ("CPCC Central Campus", 35.2178, -80.8290),
                   ("Elizabeth Ave", 35.2140, -80.8230), ("Wesley Heights", 35.2330, -80.8660)],
        "freeway_dests": 6},
    # a city drawn by sim/maps/queen_city.py instead of imported: Charlotte's layout (grid inside a loop
    # freeway, the interstate beside it, a cloverleaf, a trumpet, diamonds) with nothing a survey got wrong
    "queen_city": {
        "file": "queen_city.osm", "state": "NC", "city": "Queen City", "whole_city": True, "designed": True,
        "bbox": _qc.BBOX, "places": _qc.places(),
        "desc": "Queen City (designed): a Charlotte-style downtown grid inside a loop freeway, an interstate, "
                "a cloverleaf, a trumpet, diamond interchanges, overpasses and a lake bridge",
        "freeway_dests": 6},
})
_GENERATED = {"queen_city": _qc.ensure}  # locations whose files are written by code: (re)written when it changes


def _ensure(name: str) -> None:
    gen = _GENERATED.get(name)
    if gen is not None:
        gen()
    elif _wg.seed_of(name) is not None and not (OSM_DIR / LOCATIONS[name]["file"]).exists():
        _wg.generate(name)


def _beside(loc: dict, tail: str) -> Path:
    """A file that goes with a location's extract (<extract>_buildings.json, ...)."""
    f = OSM_DIR / loc["file"]
    return f.with_name(f.stem + tail)


HW_CLASSES = {
    "motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
}
# US default limits (mph) when maxspeed is missing; typical urban posted values per class
DEFAULT_MPH = {
    "motorway": 55, "motorway_link": 35, "trunk": 45, "trunk_link": 30, "primary": 35, "primary_link": 25,
    "secondary": 30, "secondary_link": 25, "tertiary": 30, "tertiary_link": 25, "residential": 25,
    "unclassified": 25,
}
LANES_TWO_WAY = {"motorway": 2, "trunk": 2, "primary": 2}  # per direction; everything else 1
LANES_ONE_WAY = {"motorway": 2, "trunk": 2, "primary": 2, "secondary": 2, "tertiary": 2}  # everything else 1
POI_KEYS = ("tourism", "amenity", "shop", "leisure", "historic", "office")
POI_SKIP = {"amenity": {"parking", "parking_entrance", "bench", "waste_basket", "bicycle_parking", "atm",
                        "post_box", "vending_machine", "telephone", "fuel", "charging_station", "toilets",
                        "drinking_water", "bicycle_rental", "car_sharing", "motorcycle_parking", "clock"}}
MAX_LANES = 6
SAMPLE = 2.0  # centreline resampling step (m)
MIN_EDGE = 8.0  # shortest drivable road piece between two intersections after trimming (m)
LC_BEFORE_JUNCTION = 25.0  # solid line: no lane changes in the last 25 m before an intersection
SIDEWALK_W = 3.0
CW_HALF = 1.5  # crosswalk stripe half-width
CW_ROOM = 2.0  # extra junction setback on street legs so crossings fit outside the cross street


# --------------------------------------------------------------------------- parsing
@functools.lru_cache(maxsize=4)
def _parse(path: str):
    """Stream the .osm XML. Returns nodes {id: (lat, lon)}, signal node ids, POIs and drivable ways."""
    nodes: dict[int, tuple[float, float]] = {}
    signals: set[int] = set()
    pois: list[tuple[str, str, list[int]]] = []  # (name, kind, node refs)
    ways: list[tuple[int, list[int], dict]] = []
    keep = ("highway", "oneway", "lanes", "lanes:forward", "lanes:backward", "maxspeed", "name", "ref",
            "junction", "area", "access", "motor_vehicle", "width", "layer", "bridge", "tunnel", "fsd:stub")
    for _, el in ET.iterparse(path, events=("end",)):
        tag = el.tag
        if tag == "node":
            nid = int(el.get("id"))
            nodes[nid] = (float(el.get("lat")), float(el.get("lon")))
            if len(el):
                t = {c.get("k"): c.get("v") for c in el if c.tag == "tag"}
                if t.get("highway") == "traffic_signals":
                    signals.add(nid)
                kind = _poi_kind(t)
                if kind:
                    pois.append((t["name"], kind, [nid]))
            el.clear()
        elif tag == "way":
            t = {c.get("k"): c.get("v") for c in el if c.tag == "tag"}
            refs = [int(c.get("ref")) for c in el if c.tag == "nd"]
            hw = t.get("highway")
            if hw in HW_CLASSES:
                if (t.get("area") != "yes" and t.get("access") not in ("no", "private")
                        and t.get("motor_vehicle") not in ("no", "private")):
                    ways.append((int(el.get("id")), refs, {k: t[k] for k in keep if k in t}))
            else:
                kind = _poi_kind(t)
                if kind:
                    pois.append((t["name"], kind, refs))
            el.clear()
        elif tag == "relation":
            el.clear()
    return nodes, frozenset(signals), pois, ways


def _poi_kind(t: dict):
    name = t.get("name")
    if not name or "highway" in t:
        return None
    for k in POI_KEYS:
        v = t.get(k)
        if v and v not in POI_SKIP.get(k, ()):
            return f"{k}={v}"
    return None


def _int(v):
    if not v:
        return 0
    m = re.match(r"\s*(\d+)", str(v))
    return int(m.group(1)) if m else 0


def _speed_mph(tags: dict) -> float:
    hw = tags["highway"]
    v = tags.get("maxspeed")
    if v:
        m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph)?", v)
        if m:
            val = float(m.group(1))
            unit = m.group(2)
            # OSM's unitless default is km/h, but US mappers sometimes omit "mph": treat small values as mph
            if unit in ("km/h", "kmh", "kph") or (unit is None and val > 85):
                val /= 1.609344
            if 5 <= val <= 85:
                return round(val)
    return DEFAULT_MPH.get(hw, 25)


def _lane_config(tags: dict):
    """-> (lanes forward, lanes backward, oneway?, reverse geometry?)"""
    hw = tags["highway"]
    base = hw.replace("_link", "")
    ow_tag = tags.get("oneway", "")
    rev = ow_tag == "-1"
    oneway = rev or ow_tag in ("yes", "true", "1") or (
        ow_tag != "no" and (hw in ("motorway", "motorway_link") or tags.get("junction") in ("roundabout", "circular")))
    total = _int(tags.get("lanes"))
    fwd = _int(tags.get("lanes:forward"))
    bwd = _int(tags.get("lanes:backward"))
    if oneway:
        n = (bwd if rev and bwd else fwd) or total or (1 if hw.endswith("_link") else LANES_ONE_WAY.get(base, 1))
        return min(n, MAX_LANES), 0, True, rev
    if fwd and bwd:
        pass
    elif total:
        if fwd:
            bwd = max(1, total - fwd)
        elif bwd:
            fwd = max(1, total - bwd)
        else:
            fwd = bwd = max(1, total // 2)  # odd totals: the extra lane is usually a centre turn lane
    else:
        fwd = bwd = 1 if hw.endswith("_link") else LANES_TWO_WAY.get(base, 1)
    return min(fwd, MAX_LANES), min(bwd, MAX_LANES), False, False


def _lane_width(hw: str) -> float:
    base = hw.replace("_link", "")
    if base in ("motorway", "trunk"):
        return 3.65
    if base in ("primary", "secondary"):
        return 3.5
    return 3.4


# --------------------------------------------------------------------------- geometry helpers
def _arc(pts):
    d = np.hypot(*np.diff(pts, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(d)])


def _resample(pts, step=SAMPLE):
    s = _arc(pts)
    L = s[-1]
    n = max(2, int(math.ceil(L / step)) + 1)
    ss = np.linspace(0.0, L, n)
    return np.stack([np.interp(ss, s, pts[:, 0]), np.interp(ss, s, pts[:, 1])], 1)


def _smooth(pts, iters=6):
    p = pts.copy()
    if len(p) < 3:
        return p
    for _ in range(iters):
        p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return p


def _ease(pts, r_min, iters=80):
    """Round off the bends of a centreline (points ~2 m apart) that are tighter than r_min: the same
    averaging as _smooth, but only around the bends that need it and only until they pass — the rest of the
    road stays where it was drawn, and so do its two ends."""
    p = pts.copy()
    n = len(p)
    if n < 6:
        return p
    for _ in range(iters):
        d = np.diff(p, axis=0)
        h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        seg = np.hypot(d[:, 0], d[:, 1])
        # turning over two points' worth of road (4 m): one point's kink in a straight is not a bend
        turn = np.abs(h[2:] - h[:-2])
        run = np.maximum(seg[:-2] / 2 + seg[1:-1] + seg[2:] / 2, 1e-6)
        bad = np.nonzero(turn / run > 1.0 / r_min)[0]
        if not len(bad):
            break
        m = np.zeros(n, bool)
        for i in bad:
            m[max(i - 2, 1):min(i + 6, n - 1)] = True
        q = p.copy()
        q[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
        p[m] = q[m]
    return p


def _sub(pts, s, a, b):
    """Piece of a polyline between arc lengths a < b (endpoints interpolated)."""
    xa = np.array([np.interp(a, s, pts[:, 0]), np.interp(a, s, pts[:, 1])])
    xb = np.array([np.interp(b, s, pts[:, 0]), np.interp(b, s, pts[:, 1])])
    mid = pts[(s > a + 0.3) & (s < b - 0.3)]
    return np.vstack([xa, mid, xb])


def _dense(pts, step):
    """Polyline with extra points so no segment is longer than step."""
    P = np.asarray(pts, float)
    out = [P[0]]
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        k = max(1, int(math.ceil(math.hypot(*(b - a)) / step)))
        for j in range(1, k + 1):
            out.append(a + (b - a) * (j / k))
    return np.asarray(out)


class _E:
    """Just enough of an edge (pts + arc) for _trim."""
    __slots__ = ("pts", "s")

    def __init__(self, pts, s):
        self.pts, self.s = pts, s


def _headings(pts):
    d = np.diff(pts, axis=0)
    hd = np.arctan2(d[:, 1], d[:, 0])
    if len(hd) > 1 and float(np.abs(np.diff(hd)).max()) > math.pi:
        hd = np.unwrap(hd)
    hv = np.empty(len(pts))
    hv[0], hv[-1] = hd[0], hd[-1]
    if len(hd) > 1:
        hv[1:-1] = 0.5 * (hd[:-1] + hd[1:])
    return hv


def _offset(pts, d, idx=False):
    """Offset a centreline to the right by d (left if negative), dropping folded-back points on tight bends.

    idx=True also returns the centreline index of every kept point."""
    hv = _headings(pts)
    off = offset_points(pts, hv, d)
    if abs(d) < 1e-6:
        return (off, np.arange(len(off))) if idx else off
    v = np.diff(off, axis=0)
    if len(v) and bool(np.all((v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1] >= 0.09)
                              & (v[:, 0] * np.cos(hv[1:]) + v[:, 1] * np.sin(hv[1:]) > 0.0))):
        return (off, np.arange(len(off))) if idx else off  # nothing folds back: every point is kept
    keep = [0]
    for i in range(1, len(off)):
        v = off[i] - off[keep[-1]]
        if v[0] * v[0] + v[1] * v[1] < 0.09:
            continue
        if v[0] * math.cos(hv[i]) + v[1] * math.sin(hv[i]) <= 0.0:
            continue
        keep.append(i)
    if keep[-1] != len(off) - 1:
        if len(keep) > 1:
            keep[-1] = len(off) - 1
        else:
            keep.append(len(off) - 1)
    return (off[keep], np.asarray(keep)) if idx else off[keep]


def _cubic(p0, h0, p3, h3, k=0.4, handle=None):
    p0, p3 = np.asarray(p0, float), np.asarray(p3, float)
    d = float(np.hypot(*(p3 - p0)))
    hl = handle if handle is not None else k * d
    p1 = p0 + hl * np.array([math.cos(h0), math.sin(h0)])
    p2 = p3 - hl * np.array([math.cos(h3), math.sin(h3)])
    n = max(6, int(math.ceil((d + 2 * hl) * 0.8)) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


HOOK_R = 3.0  # m: a turn path tighter than this over 3 m of its length is a hook, not a turn (a car steers ~5 m)


def _hooked(poly) -> bool:
    """Does this turn path turn more sharply, somewhere along it, than any car can steer?"""
    if poly.length < 3.0:
        return False
    h = np.unwrap(np.asarray(poly.at(np.arange(0.0, poly.length + 1e-6, 1.0))[2], float))
    return len(h) > 3 and float(np.abs(h[3:] - h[:-3]).max()) > 3.0 / HOOK_R


def _hull(points):
    pts = sorted(set((round(float(x), 2), round(float(y), 2)) for x, y in points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _r2(p):
    return [round(float(p[0]), 2), round(float(p[1]), 2)]


def _ribbon(pts, d0, d1, z=None):
    """Polygon between two offsets of a centreline (right-positive).

    With a per-point height z: (polygon, per-vertex z or None if flat, index where the 2nd side starts)."""
    a, ia = _offset(pts, d0, idx=True)
    b, ib = _offset(pts, d1, idx=True)
    if len(a) < 2 or len(b) < 2:
        return None if z is None else (None, None, 0)
    poly = np.round(np.vstack([a, b[::-1]])[:, :2], 2).tolist()
    if z is None:
        return poly
    if not np.any(z > 0.05):
        return poly, None, len(a)
    zz = np.concatenate([z[ia], z[ib][::-1]])
    return poly, np.round(zz, 2).tolist(), len(a)


def _cross(P, Q):
    """Do two polylines properly cross each other?"""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    if (P[:, 0].max() < Q[:, 0].min() or Q[:, 0].max() < P[:, 0].min() or P[:, 1].max() < Q[:, 1].min()
            or Q[:, 1].max() < P[:, 1].min()):
        return False
    c, d = Q[:-1], Q[1:]
    s_ = d - c
    for i in range(len(P) - 1):
        a = P[i]
        r = P[i + 1] - a
        den = r[0] * s_[:, 1] - r[1] * s_[:, 0]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        t = ((c[:, 0] - a[0]) * s_[:, 1] - (c[:, 1] - a[1]) * s_[:, 0]) / den
        u = ((c[:, 0] - a[0]) * r[1] - (c[:, 1] - a[1]) * r[0]) / den
        if np.any(ok & (t > 0.02) & (t < 0.98) & (u > 0.02) & (u < 0.98)):
            return True
    return False


def _convex_overlap(A, B):
    """Area where two convex polygons overlap (Sutherland-Hodgman)."""
    def signed(P):
        return 0.5 * float(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))
    A, B = np.asarray(A, float), np.asarray(B, float)
    if (A[:, 0].max() < B[:, 0].min() or B[:, 0].max() < A[:, 0].min() or A[:, 1].max() < B[:, 1].min()
            or B[:, 1].max() < A[:, 1].min()):
        return 0.0
    if signed(A) < 0:
        A = A[::-1]
    if signed(B) < 0:
        B = B[::-1]
    out = list(A)
    for i in range(len(B)):
        p, q = B[i], B[(i + 1) % len(B)]
        e = q - p
        inp, out = out, []
        for j in range(len(inp)):
            a, b = inp[j - 1], inp[j]
            ia = e[0] * (a[1] - p[1]) - e[1] * (a[0] - p[0]) >= 0
            ib = e[0] * (b[1] - p[1]) - e[1] * (b[0] - p[0]) >= 0
            if ia != ib:
                d1 = b - a
                den = d1[0] * e[1] - d1[1] * e[0]
                t = ((p[0] - a[0]) * e[1] - (p[1] - a[1]) * e[0]) / den if abs(den) > 1e-12 else 1.0
                out.append(a + d1 * t)
            if ib:
                out.append(b)
        if len(out) < 3:
            return 0.0
    P = np.asarray(out)
    return abs(signed(P))


H_LEVEL = 7.0  # metres per grade level (deck + clearance)


def _sstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:28] or "place"


class OSMRoadMap(RoadMap):
    """RoadMap with a nearest-lane query that stays fast on large real maps (argpartition, not argsort)."""

    def nearest_lane(self, x, y, kinds=("drive", "ramp")):
        d2 = (self._idx_pts[:, 0] - x) ** 2 + (self._idx_pts[:, 1] - y) ** 2
        k = min(200, len(d2))
        idx = np.argpartition(d2, k - 1)[:k]
        for i in idx[np.argsort(d2[idx])]:
            ln = self.lanes[self._lane_ids[self._idx_owner[i]]]
            if ln.kind in kinds:
                return ln, float(self._idx_s[i])
        return None, 0.0


# --------------------------------------------------------------------------- graph building
class _Edge:
    __slots__ = ("id", "ring", "way", "pts", "a", "b", "nf", "nb", "oneway", "W", "mph", "name", "hw", "s", "level",
                 "trim_a", "trim_b", "cpts", "lanes_f", "lanes_b", "zp", "zfix", "sa", "sb")

    def __init__(self, eid, way, pts, a, b, tags, cfg):
        self.id = eid
        self.way = way
        self.pts = pts
        self.a, self.b = a, b
        self.nf, self.nb, self.oneway, _ = cfg
        self.hw = tags["highway"]
        self.W = _lane_width(self.hw)
        self.mph = _speed_mph(tags)
        self.name = tags.get("name") or tags.get("ref") or self.hw.replace("_", " ").title()
        try:
            lv = int(str(tags.get("layer", "")).split(";")[0])
        except ValueError:
            lv = None
        if lv is None:
            br = tags.get("bridge", "no") not in ("no", "")
            tn = tags.get("tunnel", "no") not in ("no", "")
            lv = 1 if br else (-1 if tn else 0)
        self.level = lv
        self.s = None
        self.trim_a = self.trim_b = 0.0
        self.ring = tags.get("junction") == "roundabout"
        self.sa = self.sb = False  # designed maps: this end is tied to its junction node by a stub (see edges)
        self.cpts = None
        self.lanes_f: list[str] = []
        self.lanes_b: list[str] = []
        self.zp = None  # height profile (base, z at a, z at b, taper, length, flat at a, flat at b); None = ground
        self.zfix = None  # (arc samples, additive height correction): ramp ends riding on a through road

    @property
    def length(self):
        return float(self.s[-1])

    def reverse(self):
        self.pts = self.pts[::-1].copy()
        self.a, self.b = self.b, self.a
        self.nf, self.nb = self.nb, self.nf
        self.sa, self.sb = self.sb, self.sa

    def half_widths(self):
        """(left extent, right extent) of the carriageway relative to the centreline, forward direction."""
        if self.oneway:
            h = self.nf * self.W / 2
            return h, h
        return self.nb * self.W, self.nf * self.W

    def lane_offset(self, direction: str, k: int) -> float:
        """Right-offset of lane k (0 = leftmost) from the centreline taken in the lane's own direction."""
        if self.oneway:
            return (k - (self.nf - 1) / 2) * self.W
        return (k + 0.5) * self.W


class _Cluster:
    __slots__ = ("id", "members", "c", "rad", "kind", "ends", "R", "signal", "group_axis", "ins", "outs")

    def __init__(self, cid, members):
        self.id = cid
        self.members = members
        self.c = None
        self.rad = 0.0
        self.kind = "junction"
        self.ends: list[tuple[_Edge, int]] = []  # (edge, 0=edge start here | 1=edge end here)
        self.R: dict = {}
        self.signal = False
        self.group_axis = 0.0
        self.ins: list[dict] = []
        self.outs: list[dict] = []


class _Builder:
    def __init__(self, name: str, seed: int):
        self.name = name
        self.loc = LOCATIONS[name]
        self.rng = random.Random(seed)
        path = OSM_DIR / self.loc["file"]
        if not path.exists():
            raise FileNotFoundError(f"OSM extract missing: {path} (see docs/osm_maps.md to fetch it)")
        self.nodes, self.signal_nodes, self.pois, self.ways = _parse(str(path))
        s, w, n, e = self.loc["bbox"]
        self.lat0, self.lon0 = (s + n) / 2, (w + e) / 2
        self.ky = EARTH_R * math.pi / 180
        self.kx = self.ky * math.cos(math.radians(self.lat0))
        self.hx = (e - w) / 2 * self.kx
        self.hy = (n - s) / 2 * self.ky
        self.pos: dict = {}  # node key -> (x, y)
        self.boundary: set = set()
        self._bk = 0
        self.set_back: dict = {}  # (edge id, end) -> extra metres its lanes stop short (see _on_one_strip)
        self.strip_check = False

    def proj(self, lat, lon):
        return ((lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky)

    # ---------------------------------------------------------------- 1. clip ways to the bbox
    def _clip(self, p, q):
        """Liang–Barsky: parameter range [t0, t1] of segment p→q inside the box, or None."""
        t0, t1 = 0.0, 1.0
        dx, dy = q[0] - p[0], q[1] - p[1]
        for pp, qq in ((-dx, p[0] + self.hx), (dx, self.hx - p[0]), (-dy, p[1] + self.hy), (dy, self.hy - p[1])):
            if abs(pp) < 1e-12:
                if qq < 0:
                    return None
                continue
            r = qq / pp
            if pp < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                return None
        return t0, t1

    def _bnode(self, p):
        self._bk += 1
        k = f"B{self._bk}"
        self.pos[k] = (float(p[0]), float(p[1]))
        self.boundary.add(k)
        return k

    def runs(self):
        hx, hy = self.hx, self.hy
        out = []
        for wid, refs, tags in self.ways:
            cfg = _lane_config(tags)
            coords = []
            for r in refs:
                ll = self.nodes.get(r)
                if ll is None:
                    continue
                if r not in self.pos:
                    self.pos[r] = self.proj(*ll)
                coords.append(r)
            if len(coords) < 2:
                continue
            if cfg[3]:
                coords.reverse()
            cur: list = []

            def inside(k):
                x, y = self.pos[k]
                return -hx <= x <= hx and -hy <= y <= hy

            for i in range(len(coords) - 1):
                ra, rb = coords[i], coords[i + 1]
                ina, inb = inside(ra), inside(rb)
                if ina and inb:
                    if not cur:
                        cur = [ra]
                    cur.append(rb)
                    continue
                pa, pb = np.array(self.pos[ra]), np.array(self.pos[rb])
                seg = self._clip(pa, pb)
                if ina:
                    if not cur:
                        cur = [ra]
                    t1 = seg[1] if seg else 0.0
                    cur.append(self._bnode(pa + (pb - pa) * t1))
                    out.append((wid, cur, tags, cfg))
                    cur = []
                elif inb:
                    t0 = seg[0] if seg else 1.0
                    cur = [self._bnode(pa + (pb - pa) * t0), rb]
                elif seg is not None and seg[1] - seg[0] > 1e-6:
                    out.append((wid, [self._bnode(pa + (pb - pa) * seg[0]), self._bnode(pa + (pb - pa) * seg[1])],
                                tags, cfg))
            if len(cur) >= 2:
                out.append((wid, cur, tags, cfg))
        return out

    # ---------------------------------------------------------------- 2. split into edges between junction nodes
    def edges(self, runs):
        count = Counter()
        ends = set()
        for _, keys, _, _ in runs:
            count.update(keys)
            ends.add(keys[0])
            ends.add(keys[-1])
        edges = []
        piece = Counter()
        for wid, keys, tags, cfg in runs:
            start = 0
            # designed maps ("fsd:stub" = a / b / ab): a way is drawn where its lanes really are, which at a
            # lane addition, a lane drop or a ramp join is beside the junction node, not on it. Its first /
            # last segment then only ties it to that node: the road itself starts at the next point, so
            # lanes line up across the join with no sideways step
            stub = tags.get("fsd:stub", "")
            for i in range(1, len(keys)):
                k = keys[i]
                if i == len(keys) - 1 or count[k] > 1 or k in ends:
                    sub = keys[start:i + 1]
                    pts = np.array([self.pos[q] for q in sub], float)
                    sa = "a" in stub and start == 0 and sub[0] not in self.boundary and len(pts) > 2
                    if sa:
                        pts = pts[1:]
                    sb = "b" in stub and i == len(keys) - 1 and sub[-1] not in self.boundary and len(pts) > 2
                    if sb:
                        pts = pts[:-1]
                    keep = np.ones(len(pts), bool)
                    keep[1:] = np.hypot(*np.diff(pts, axis=0).T) > 0.05
                    pts = pts[keep]
                    if len(pts) >= 2 and sub[0] != sub[-1]:
                        piece[wid] += 1
                        edges.append(_Edge(f"w{wid}_{piece[wid]}", wid, pts, sub[0], sub[-1], tags, cfg))
                        edges[-1].sa, edges[-1].sb = sa, sb
                    start = i
        return edges

    # ---------------------------------------------------------------- 3. merge pass-through nodes
    def merge_chains(self, edges):
        inc = defaultdict(list)
        for e in edges:
            inc[e.a].append(e)
            inc[e.b].append(e)
        alive = set(map(id, edges))
        changed = True
        while changed:
            changed = False
            for node in list(inc):
                es = [e for e in inc[node] if id(e) in alive]
                inc[node] = es
                if node in self.boundary or len(es) != 2 or es[0] is es[1]:
                    continue
                e1, e2 = es
                if e1.oneway != e2.oneway or e1.W != e2.W or e1.mph != e2.mph or e1.level != e2.level:
                    continue  # (a bridge / tunnel stays its own edge: its level must survive the merge)
                if e1.sa or e1.sb or e2.sa or e2.sb:
                    continue  # (ends drawn beside their node: the join is designed as it is)
                # orient: e1 ends at node, e2 starts at node
                if e1.b != node:
                    if e2.b == node:
                        e1, e2 = e2, e1
                    elif not e1.oneway:
                        e1.reverse()
                    else:
                        continue
                if e2.a != node:
                    if e2.oneway:
                        continue
                    e2.reverse()
                if e1.b != node or e2.a != node or (e1.nf, e1.nb) != (e2.nf, e2.nb) or e1.a == e2.b:
                    continue
                l1 = float(np.hypot(*np.diff(e1.pts, axis=0).T).sum())
                l2 = float(np.hypot(*np.diff(e2.pts, axis=0).T).sum())
                e1.pts = np.vstack([e1.pts, e2.pts[1:]])
                if l2 > l1:
                    e1.name, e1.hw = e2.name, e2.hw
                e1.b = e2.b
                alive.discard(id(e2))
                inc[node] = []
                inc[e2.b] = [e1 if x is e2 else x for x in inc[e2.b]]
                changed = True
        out = [e for e in edges if id(e) in alive]
        for e in out:
            e.pts = _smooth(_resample(e.pts))
            if not e.sa and not e.sb:
                # (a street drawn with a square corner in it: its inside lane must still be a curve a vehicle
                # can steer round — 8 m — without its tail in the lane coming the other way)
                e.pts = _ease(e.pts, 8.0 + max(e.half_widths()) - e.W / 2)
            e.s = _arc(e.pts)
        return [e for e in out if e.length > 1.0]

    # ---------------------------------------------------------------- 4. intersections (clusters of junction nodes)
    def clusters(self, edges):
        inc = defaultdict(list)
        for e in edges:
            inc[e.a].append((e, 0))
            inc[e.b].append((e, 1))
        jn = [k for k in inc if k not in self.boundary]
        parent = {k: k for k in jn}
        members = {k: [k] for k in jn}

        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        def diameter(ms):
            P = np.array([self.pos[m] for m in ms])
            return float(np.max(np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1)))) if len(P) > 1 else 0.0

        def union(a, b, dmax):
            ra, rb = find(a), find(b)
            if ra == rb:
                return False
            ms = members[ra] + members[rb]
            if diameter(ms) > dmax:
                return False
            parent[rb] = ra
            members[ra] = ms
            del members[rb]
            return True

        for e in edges:
            if e.a in parent and e.b in parent and e.length < 22.0 and len(inc[e.a]) >= 2 and len(inc[e.b]) >= 2:
                union(e.a, e.b, 60.0)

        for _ in range(6):
            cl = self._make_clusters(edges, inc, members, find)
            short = []
            for e in edges:
                ca, cb = cl.get(e.a), cl.get(e.b)
                if ca is not None and ca is cb:
                    continue
                if e.trim_b - e.trim_a < MIN_EDGE and ca is not None and cb is not None:
                    short.append(e)
            merged = False
            for e in short:
                ca, cb = cl[e.a], cl[e.b]
                if ca.kind in ("deadend", "split") or cb.kind in ("deadend", "split"):
                    continue  # diverges / merges stay separate; short pieces next to them get shrunk setbacks
                merged |= union(e.a, e.b, 70.0)
            if not merged:
                break
        else:
            cl = self._make_clusters(edges, inc, members, find)
        # pieces still too short between two capped clusters: shrink both setbacks instead of merging more
        for e in edges:
            ca, cb = cl.get(e.a), cl.get(e.b)
            if ca is None or cb is None or ca is cb or e.trim_b - e.trim_a >= MIN_EDGE:
                continue
            want = min(MIN_EDGE, 0.6 * e.length)
            mid = min(max((e.trim_a + e.trim_b) / 2, want / 2), e.length - want / 2)
            e.trim_a, e.trim_b = mid - want / 2, mid + want / 2
        self.cl_of = cl
        return {id(c): c for c in cl.values()}

    def _make_clusters(self, edges, inc, members, find):
        cl: dict = {}
        out = []
        for ms in members.values():
            c = _Cluster(None, ms)
            P = np.array([self.pos[m] for m in ms])
            c.c = P.mean(axis=0)
            c.rad = float(np.max(np.hypot(*(P - c.c).T)))
            out.append(c)
            for m in ms:
                cl[m] = c
        for e in edges:
            for node, end in ((e.a, 0), (e.b, 1)):
                c = cl.get(node)
                if c is not None:
                    c.ends.append((e, end))
        # internal edges (both ends in the same cluster and short) don't count as legs
        for c in out:
            legs = [(e, end) for e, end in c.ends if not (cl.get(e.a) is cl.get(e.b) and e.length < 120.0)]
            c.ends = legs
            n = len(legs)
            c.kind = "deadend" if n == 1 else ("transition" if n == 2 else "junction")
            if c.kind == "junction" and self._is_split(legs, cl, c):
                c.kind = "split"
        out.sort(key=lambda c: (round(float(c.c[0]), 1), round(float(c.c[1]), 1)))
        for i, c in enumerate(out):
            c.id = f"j{i}"
        # setbacks: how far each leg's lanes stop short of the cluster centre
        streets = {c.id: sum(1 for e, _ in c.ends if not e.hw.startswith(("motorway", "trunk_link")))
                   for c in out}
        for c in out:
            dirs = []
            for e, end in c.ends:
                # outward direction of the leg from the junction
                p = e.pts[0] if end == 0 else e.pts[-1]
                q = e.pts[min(4, len(e.pts) - 1)] if end == 0 else e.pts[max(-5, -len(e.pts))]
                v = q - p
                n = math.hypot(*v)
                dirs.append(v / n if n > 1e-6 else np.array([1.0, 0.0]))
            for i, (e, end) in enumerate(c.ends):
                lh, rh = e.half_widths()
                half_e = max(lh, rh)
                if c.kind == "deadend":
                    R = 1.0
                elif c.kind in ("transition", "split"):
                    R = c.rad + 5.0 if c.kind == "transition" else c.rad + 6.0
                else:
                    need = 0.0
                    for j, (o, _) in enumerate(c.ends):
                        if j == i:
                            continue
                        cosang = float(np.dot(dirs[i], dirs[j]))
                        if cosang < -0.85:  # straight-through continuation
                            continue
                        sn = max(math.sqrt(max(0.0, 1 - cosang * cosang)), 0.5)
                        half_o = max(o.half_widths())
                        need = max(need, half_o / sn + half_e * max(cosang, 0.0) / sn)
                    R = min(c.rad + need + 2.5, 45.0)
                    R = max(R, c.rad + 6.0)
                    if streets[c.id] >= 2 and not e.hw.startswith(("motorway", "trunk_link")):
                        R += CW_ROOM  # the crossing sits between the stop line and the cross street
                c.R[(id(e), end)] = R
        # trimmed extent of every edge
        for e in edges:
            L = e.length
            a = b = None
            ca, cb = cl.get(e.a), cl.get(e.b)
            if ca is not None and (id(e), 0) in ca.R:
                a = self._trim(e, ca.c, ca.R[(id(e), 0)], 0)
            if cb is not None and (id(e), 1) in cb.R:
                b = self._trim(e, cb.c, cb.R[(id(e), 1)], 1)
            e.trim_a = 0.0 if a is None else a
            e.trim_b = L if b is None else b
        return cl

    @staticmethod
    def _is_split(legs, cl, c) -> bool:
        """Diverge / merge / start of a median: every possible movement continues within 50° of straight."""
        ins, outs = [], []
        for e, end in legs:
            p = e.pts[0] if end == 0 else e.pts[-1]
            q = e.pts[min(4, len(e.pts) - 1)] if end == 0 else e.pts[max(-5, -len(e.pts))]
            v = q - p
            n = math.hypot(*v)
            if n < 1e-6:
                return False
            d = v / n  # outward
            fwd_out = e.nf > 0 if end == 0 else e.nb > 0
            fwd_in = e.nb > 0 if end == 0 else e.nf > 0
            if fwd_in:
                ins.append((id(e), -d))
            if fwd_out:
                outs.append((id(e), d))
        pairs = [(a, b) for ea, a in ins for eb, b in outs if ea != eb]
        cos50 = math.cos(math.radians(50))
        return bool(pairs) and all(float(np.dot(a, b)) >= cos50 for a, b in pairs)

    @staticmethod
    def _trim(e, c, R, end):
        d = np.hypot(e.pts[:, 0] - c[0], e.pts[:, 1] - c[1])
        s = e.s
        if end == 0:
            idx = np.nonzero(d >= R)[0]
            if len(idx) == 0:
                return s[-1]
            i = idx[0]
            if i == 0:
                return 0.0
            f = (R - d[i - 1]) / max(d[i] - d[i - 1], 1e-9)
            return float(s[i - 1] + np.clip(f, 0, 1) * (s[i] - s[i - 1]))
        idx = np.nonzero(d >= R)[0]
        if len(idx) == 0:
            return 0.0
        i = idx[-1]
        if i == len(d) - 1:
            return float(s[-1])
        f = (R - d[i + 1]) / max(d[i] - d[i + 1], 1e-9)
        return float(s[i + 1] - np.clip(f, 0, 1) * (s[i + 1] - s[i]))

    # ---------------------------------------------------------------- 4b. converging carriageways
    def _separate(self, edges):
        """OSM draws a ramp (or a parallel carriageway such as express lanes) converging on the freeway's
        centre line long before the gore, so for up to ~150 m its lane lies on top of the freeway's outer
        lane and cars on the two drive through each other. Move the narrower roadway sideways until the two
        just touch (tapering in, like a real acceleration / deceleration lane), and lengthen its junction
        approach so the final merge into the shared lane is a gentle taper, not a sideways jump."""
        T_TAPER, GAP, PER_M = 50.0, 0.2, 12.0
        cl = self.cl_of
        segs = defaultdict(list)  # grid of centreline segments
        for e in edges:
            P = e.pts
            for i in range(len(P) - 1):
                a, b = P[i], P[i + 1]
                for ix in range(int(min(a[0], b[0]) // 20), int(max(a[0], b[0]) // 20) + 1):
                    for iy in range(int(min(a[1], b[1]) // 20), int(max(a[1], b[1]) // 20) + 1):
                        segs[(ix, iy)].append((e, i))

        def rank(e):
            return (e.nf + e.nb, 0 if e.hw.endswith("_link") else 1, e.id)

        moved = 0
        for e in edges:
            if e.length < 20.0:
                continue
            P = _dense(e.pts, 3.0)
            S = _arc(P)
            H = _headings(P)
            nr = np.stack([np.sin(H), -np.cos(H)], 1)  # right normal
            lh_e, rh_e = e.half_widths()
            delta = np.zeros(len(P))
            for i in range(len(P)):
                if not (e.trim_a <= S[i] <= e.trim_b):
                    continue
                p = P[i]
                best = 0.0
                seen = set()
                for (o, j) in segs.get((int(p[0] // 20), int(p[1] // 20)), ()):
                    if o is e or o.level != e.level or (id(o), j) in seen:
                        continue
                    seen.add((id(o), j))
                    if rank(o) <= rank(e):
                        continue  # the other one is the narrower: it moves, not us
                    a, b = o.pts[j], o.pts[j + 1]
                    v = b - a
                    L = math.hypot(*v)
                    if L < 1e-6:
                        continue
                    u = v / L
                    t = float(np.dot(p - a, u))
                    if t < 0.0 or t > L:
                        continue
                    ho = math.atan2(u[1], u[0])
                    dh = abs((H[i] - ho + math.pi) % (2 * math.pi) - math.pi)
                    par = dh < 0.5
                    if not par and dh <= math.pi - 0.5:
                        continue  # (head-on counts too: the two halves of a divided road drawn closer together
                        # than they are wide put their inner lanes on one line, nose to nose)
                    d = float(u[0] * (p[1] - a[1]) - u[1] * (p[0] - a[0]))  # + = left of o
                    lh_o, rh_o = o.half_widths()
                    ext_o = lh_o if d > 0 else rh_o
                    # e's side facing o: o is right of p (in o's direction) when p is left of o
                    ext_e = (rh_e if d > 0 else lh_e) if par else (lh_e if d > 0 else rh_e)
                    need = ext_o + ext_e + GAP - abs(d)
                    if need <= 0.05:
                        continue
                    D = need * (1 if d > 0 else -1) * np.array([-u[1], u[0]])  # away from o
                    dd = float(np.dot(D, nr[i]))
                    if abs(dd) > abs(best):
                        best = dd
                delta[i] = best
            if not np.any(np.abs(delta) > 0.05):
                continue
            # smooth: every push tapers in/out over T_TAPER (max-preserving per side)
            pos = np.zeros(len(P))
            neg = np.zeros(len(P))
            for k in np.nonzero(np.abs(delta) > 0.05)[0]:
                w = np.clip(1.0 - np.abs(S - S[k]) / T_TAPER, 0.0, 1.0)
                if delta[k] > 0:
                    pos = np.maximum(pos, delta[k] * w)
                else:
                    neg = np.minimum(neg, delta[k] * w)
            dl = np.where(pos >= -neg, pos, neg)
            # lengthen the junction approach at an end that is still pushed out, so its turn path tapers;
            # only ever this end, and only as far as leaves a >= 20 m lane (earlier setback fixes stay)
            Eg = _E(P, S)
            ta, tb = e.trim_a, e.trim_b  # arc positions; P is e.pts densified, so its arc is the same
            for end in (0, 1):
                c = cl.get(e.a if end == 0 else e.b)
                key = (id(e), end)
                if c is None or c.kind in ("transition", "deadend") or key not in c.R:
                    continue
                d_end = float(np.interp(ta if end == 0 else tb, S, dl))
                if abs(d_end) < 0.3:
                    continue
                t = self._trim(Eg, c.c, c.R[key] + min(PER_M * abs(d_end), 60.0), end)
                if end == 0:
                    ta = max(ta, min(t, tb - 20.0))
                else:
                    tb = min(tb, max(t, ta + 20.0))
            # the road still meets each junction centre: fade the push out inside the junction zones along
            # a smooth S (no corner where the lane starts)
            f = np.ones(len(P))
            if ta > 0.0:
                f = np.minimum(f, _sstep(S / ta))
            if tb < S[-1]:
                f = np.minimum(f, _sstep((S[-1] - S) / max(S[-1] - tb, 1e-6)))
            dl = dl * f
            e.pts = P + nr * dl[:, None]
            S2 = _arc(e.pts)
            e.s = S2
            e.trim_a, e.trim_b = float(np.interp(ta, S, S2)), float(np.interp(tb, S, S2))
            moved += 1
        return moved

    # ---------------------------------------------------------------- 4c. lane-shift tapers
    def _taper(self, edges, clusters):
        """Lanes sit symmetrically about each OSM way, so where the lane count changes (4 -> 3, a ramp
        joining) every lane must shift sideways by about half a lane at the join. Squeezed into a 12 m
        junction that is a ~13 m radius kink that makes freeway traffic brake to walking pace. Give the
        join enough length to shift at a comfortable lateral acceleration (A_LAT) at road speed."""
        A_LAT = 1.5
        cl = self.cl_of
        n = 0
        for c in clusters.values():
            if c.kind not in ("transition", "split") or len(c.ends) < 2:
                continue
            ins, outs = [], []
            for e, end in c.ends:
                P = e.pts
                node = P[0] if end == 0 else P[-1]
                q = P[min(3, len(P) - 1)] if end == 0 else P[max(-4, -len(P))]
                v = q - node
                L = math.hypot(*v)
                if L < 1e-6:
                    continue
                outward = v / L
                # arriving lanes travel toward the node, leaving lanes away from it
                arr_dir, n_arr = (("f", e.nf) if end == 1 else ("b", e.nb))
                dep_dir, n_dep = (("b", e.nb) if end == 1 else ("f", e.nf))
                spd = e.mph * MPH
                if n_arr > 0:
                    t = -outward
                    r = np.array([t[1], -t[0]])
                    ins.append((e, t, [node + r * e.lane_offset(arr_dir, k) for k in range(n_arr)], spd))
                if n_dep > 0:
                    t = outward
                    r = np.array([t[1], -t[0]])
                    outs.append((e, t, [node + r * e.lane_offset(dep_dir, k) for k in range(n_dep)], spd))
            worst, vmax = 0.0, 0.0
            if self.loc.get("designed"):
                # every lane is drawn where it runs, so a lane only moves sideways where it has no partner
                # across the join (it opens up or runs out there), whatever else leaves or joins beside it
                cos50 = math.cos(math.radians(50))
                # across the road = across the widest roadway here (a ramp that curls away from the join
                # has a direction of its own over its first metres, which is not a lane shift)
                main = max(ins + outs, key=lambda r: (len(r[2]), r[0].length))[1]
                nrm = np.array([main[1], -main[0]])

                def unmatched(src, dst):
                    w = 0.0
                    for e1, t1, p1, _ in src:
                        for a in p1:
                            d = [abs(float(np.dot(b - a, nrm))) for e2, t2, p2, _ in dst
                                 if e2 is not e1 and float(np.dot(t1, t2)) >= cos50 for b in p2]
                            if d:
                                w = max(w, min(d))
                    return w

                worst = max(unmatched(ins, outs), unmatched(outs, ins))
                vmax = max([v for *_, v in ins + outs], default=0.0)
                if worst < 0.6:  # (a ramp's own curve over its first metres is not a lane shift)
                    continue
            else:
                for ei, ti, pi, vi in ins:
                    for eo, to, po, vo in outs:
                        if eo is ei or float(np.dot(ti, to)) < math.cos(math.radians(50)):
                            continue
                        nrm = np.array([ti[1], -ti[0]])
                        lat = [[abs(float(np.dot(b - a, nrm))) for b in po] for a in pi]
                        worst = max(worst, max(min(row) for row in lat), max(min(col) for col in zip(*lat)))
                        vmax = max(vmax, vi, vo)
                if worst < 0.3:
                    continue
            need = 2.0 * vmax * math.sqrt(worst * 1.5 / (A_LAT * 1.5))  # total join length for a cubic S
            for e, end in c.ends:
                key = (id(e), end)
                if key not in c.R:
                    continue
                want = min(c.rad + need / 2.0, 70.0)
                if want <= c.R[key] + 0.5:
                    continue
                # keep room to change lanes before the junction at the far end (turn pockets stay reachable);
                # only this end moves, so earlier setback fixes at the far end stay as they are
                far = cl.get(e.b if end == 0 else e.a)
                keep = LC_BEFORE_JUNCTION + 15.0 if (far is not None and far.kind == "junction") else 25.0
                if e.trim_b - e.trim_a <= keep:
                    continue
                t = self._trim(e, c.c, want, end)
                if end == 0:
                    nt = max(e.trim_a, min(t, e.trim_b - keep))
                    if nt > e.trim_a + 0.5:
                        e.trim_a = nt
                        n += 1
                else:
                    nt = min(e.trim_b, max(t, e.trim_a + keep))
                    if nt < e.trim_b - 0.5:
                        e.trim_b = nt
                        n += 1
        return n

    # ---------------------------------------------------------------- build
    def build(self) -> RoadMap:
        t0 = time.perf_counter()
        m = OSMRoadMap(f"osm:{self.name}")
        loc = self.loc
        m.ruleset = f"US-generic (sim) · {loc['city']}, {loc['state']}"
        runs = self.runs()
        edges = self.merge_chains(self.edges(runs))
        clusters = self.clusters(edges)
        cl = self.cl_of
        # (a designed map draws every roadway where it belongs: nothing lies on top of anything else)
        self.n_separated = 0 if os.environ.get("FSD_NO_SEPARATE") or self.loc.get("designed") else self._separate(edges)
        self.n_tapered = 0 if os.environ.get("FSD_NO_TAPER") else self._taper(edges, clusters)
        room = {}  # how much further each road end could still be set back
        for e in edges:
            for end in (0, 1):
                x = min(self.set_back.get((e.id, end), 0.0), (e.trim_b - e.trim_a) - STRIP_KEEP)
                if x > 0.5:
                    if end == 0:
                        e.trim_a += x
                    else:
                        e.trim_b -= x
            room[(e.id, 0)] = room[(e.id, 1)] = (e.trim_b - e.trim_a) - STRIP_KEEP
        self.m = m

        # ---- 5. lanes
        ed_recs = []  # edge-direction records
        kept_edges = []
        for e in edges:
            ca, cb = cl.get(e.a), cl.get(e.b)
            if ca is not None and ca is cb and e.length < 120.0:
                continue  # internal to an intersection
            if e.trim_b - e.trim_a < 2.0:
                continue
            e.cpts = _sub(e.pts, e.s, e.trim_a, e.trim_b)
            if len(e.cpts) < 2 or _arc(e.cpts)[-1] < 2.0:
                continue
            kept_edges.append(e)
            speed = e.mph * MPH
            for direction, n, pts, c_from, c_to, b_start, b_end in (
                    ("f", e.nf, e.cpts, ca, cb, e.a in self.boundary, e.b in self.boundary),
                    ("b", e.nb, e.cpts[::-1].copy(), cb, ca, e.b in self.boundary, e.a in self.boundary)):
                if n <= 0:
                    continue
                ids = []
                for k in range(n):
                    lid = f"{e.id}{direction}:{k}"
                    lp = _offset(pts, e.lane_offset(direction, k))
                    try:
                        poly = Polyline(lp)
                    except ValueError:
                        ids = []
                        break
                    ln = Lane(lid, poly, e.W, "drive", e.name, speed)
                    ln.freeway = e.hw in ("motorway", "motorway_link")
                    ln.level = e.level
                    L = ln.length
                    if c_to is not None and c_to.kind == "junction":
                        ln.lc_ok_until = L - LC_BEFORE_JUNCTION
                    elif c_to is not None and c_to.kind in ("transition", "split"):
                        ln.lc_ok_until = L - 10.0
                    else:
                        ln.lc_ok_until = L - 5.0
                    m.add_lane(ln)
                    ids.append(lid)
                if not ids:
                    continue
                for k in range(len(ids) - 1):
                    m.lanes[ids[k]].right = ids[k + 1]
                    m.lanes[ids[k + 1]].left = ids[k]
                (e.lanes_f if direction == "f" else e.lanes_b).extend(ids)
                hv = _headings(pts)
                rec = {"edge": e, "dir": direction, "lanes": ids, "from": c_from, "to": c_to,
                       "start_h": float(hv[0]), "end_h": float(hv[-1]), "start_p": pts[0], "end_p": pts[-1],
                       "b_start": b_start, "b_end": b_end}
                ed_recs.append(rec)
                if c_to is not None:
                    c_to.ins.append(rec)
                if c_from is not None:
                    c_from.outs.append(rec)

        # ---- 6. connectors
        lanes = m.lanes
        conn_by_cluster = defaultdict(list)
        for c in clusters.values():
            self._connect(m, c, conn_by_cluster[c.id])
        if self.strip_check:
            # lanes that a turn path of their own junction lies on top of: set them back and lay the lanes
            # out again (only what has been built so far is done twice)
            more = {k: x for k, x in _on_one_strip(m).items() if room.get(k, 0.0) > 0.5}
            if more:
                raise _SetBack(more)

        # ---- 7. keep the largest strongly connected component (+ feeders / exits)
        exits = {lid for r in ed_recs if r["b_end"] for lid in r["lanes"]}
        keep = self._prune(m, exits)
        for r in ed_recs:
            r["lanes"] = [lid for lid in r["lanes"] if lid in keep]
        for c in clusters.values():
            c.ins = [r for r in c.ins if r["lanes"]]
            c.outs = [r for r in c.outs if r["lanes"]]
        for e in kept_edges:
            e.lanes_f = [lid for lid in e.lanes_f if lid in keep]
            e.lanes_b = [lid for lid in e.lanes_b if lid in keep]
        ed_recs = [r for r in ed_recs if r["lanes"]]
        self.scc = self._scc_ids

        # ---- 8. signals, crosswalks, pedestrians
        stoplines = []
        self._signals(m, clusters, conn_by_cluster, stoplines)

        # ---- spawn points
        m.spawn_lanes = sorted(r["lanes"][k] for r in ed_recs if r["b_start"] for k in range(len(r["lanes"]))
                               if not lanes[r["lanes"][k]].predecessors)
        margin = 80.0
        ego = []
        for lid in sorted(self.scc):
            ln = lanes[lid]
            if ln.kind != "drive" or ln.right is not None or ln.length < 40.0:
                continue
            if not any(q in self.scc for q in ln.successors):
                continue  # starts that can follow their lane into the core without a lane change
            x, y, _ = ln.poly.at(0.0)
            if abs(x) < self.hx - margin and abs(y) < self.hy - margin:
                ego.append(lid)
        if not ego:
            ego = sorted(l for l in self.scc if lanes[l].kind == "drive" and lanes[l].length >= 20.0)
        m.ego_spawn_lanes = ego  # read by World._spawn_ego

        # ---- destinations
        self._destinations(m, clusters)

        # ---- heights (bridges / overpasses), then render
        self._elevate(m, kept_edges, clusters, stoplines)
        self._render(m, kept_edges, clusters, stoplines)
        self._buildings(m)
        self._terrain_grid(m)
        areas = _beside(loc, "_areas.json")
        if areas.exists():  # water and parks: ground cover only (nothing drives or walks on them)
            m.render["areas"] = json.loads(areas.read_text())
        if loc.get("generated"):
            m.render["env"] = _wg.env(_wg.seed_of(self.name))  # (how the 3D view dresses it)
        m.bounds = (-self.hx - 30.0, -self.hy - 30.0, self.hx + 30.0, self.hy + 30.0)
        for ln in m.lanes.values():  # level is firm only away from ends that join another level
            if ln.level is None:
                continue
            if any(m.lanes[q].level != ln.level for q in ln.predecessors if q in m.lanes):
                ln.lvl_s0 = min(6.0, ln.length / 4)
            if any(m.lanes[q].level != ln.level for q in ln.successors if q in m.lanes):
                ln.lvl_s1 = ln.length - min(6.0, ln.length / 4)
        m.finalize()
        m.osm_meta = {
            "location": self.name, **{k: v for k, v in loc.items()},
            "lanes": sum(1 for l in lanes.values() if l.kind == "drive"),
            "connectors": sum(1 for l in lanes.values() if l.kind == "connector"),
            "signals": len(m.signals), "crosswalks": len(m.crosswalks),
            "destinations": len(m.destinations), "spawn_lanes": len(m.spawn_lanes),
            "junctions": sum(1 for c in clusters.values() if c.kind == "junction" and c.ins),
            "ped_clean": getattr(self, "stats_ped_clean", {}),
            "priority": getattr(self, "stats_priority", {}),
            "terrain": getattr(self, "stats_terrain", {}),
            "buildings": getattr(self, "stats_buildings", {}),
            "build_s": round(time.perf_counter() - t0, 3),
        }
        return m

    # ---------------------------------------------------------------- connectors
    def _connect(self, m: RoadMap, c: _Cluster, out: list):
        """Connector lanes across one intersection. Straight-ish movements map lanes by lateral position
        (handles lane drops/adds, turn pockets, slip-lane diverges and merges); turns use the leftmost /
        rightmost lane; every approach lane gets at least one way out."""
        lanes = m.lanes
        straightish = c.kind in ("transition", "split")
        plan = []  # (I, [(O, mv)])
        for I in c.ins:
            deps, uturns = [], []
            for O in c.outs:
                same = O["edge"] is I["edge"]
                if c.kind == "deadend":
                    if same:
                        deps.append((O, "left"))  # turnaround at the end of a dead-end street
                    continue
                if same:
                    uturns.append((O, "left"))  # turn around on the same street: last resort only
                    continue
                ang = _wrap(O["start_h"] - I["end_h"])
                if straightish or abs(ang) <= math.radians(35):
                    mv = "straight"
                elif abs(ang) >= math.radians(160):
                    uturns.append((O, "left"))  # U-turn across a divided road: last resort only
                    continue
                else:
                    mv = "left" if ang > 0 else "right"
                deps.append((O, mv))
            plan.append((I, deps or uturns))

        def end_pt(I, k):
            return lanes[I["lanes"][k]].poly.pts[-1]

        def start_pt(O, j):
            return lanes[O["lanes"][j]].poly.pts[0]

        def node_pt(R, arriving):
            e = R["edge"]
            at_b = (R["dir"] == "f") == arriving  # arriving forward / leaving backward: the b end
            return e.pts[-1] if at_b else e.pts[0]

        def lateral(I, k, O, j):
            h = I["end_h"]
            if c.kind == "transition":
                # the way runs on through the node: compare where the lanes sit across the road AT the node
                # (a long lane-shift taper on a curve would skew a comparison of the far-apart lane ends)
                nrm = np.array([math.sin(h), -math.cos(h)])  # right of travel
                o_in = I["edge"].lane_offset(I["dir"], k)
                o_out = O["edge"].lane_offset(O["dir"], j) + float(np.dot(node_pt(O, False) - node_pt(I, True), nrm))
                return abs(o_out - o_in)
            d = start_pt(O, j) - end_pt(I, k)
            return abs(d[0] * math.sin(h) - d[1] * math.cos(h))

        pairs = []  # (I, k_in, O, k_out, mv)
        fed = set()
        for I, deps in plan:
            n_i = len(I["lanes"])
            has = {mv for _, mv in deps}
            straight = [O for O, mv in deps if mv == "straight"]
            for O, mv in deps:
                n_o = len(O["lanes"])
                if mv == "left":
                    pairs.append((I, 0, O, 0, mv))
                elif mv == "right":
                    pairs.append((I, n_i - 1, O, n_o - 1, mv))
            if not straight:
                continue
            excluded = set()
            n_main = max(len(O["lanes"]) for O in straight)
            if c.kind == "junction":  # extra approach lanes at a junction are turn pockets
                if n_i > n_main and "right" in has:
                    excluded.add(n_i - 1)
                if n_i - len(excluded) > n_main and "left" in has:
                    excluded.add(0)
            for k in range(n_i):
                if k in excluded:
                    continue
                O, j = min(((O, j) for O in straight for j in range(len(O["lanes"]))),
                           key=lambda oj: (round(lateral(I, k, oj[0], oj[1]), 1), oj[1]))
                pairs.append((I, k, O, j, "straight"))
                fed.add((id(O), j))
        # every departure lane of a straight-ish movement gets a feeder (fans out lane additions)
        for O in c.outs:
            srcs = [(I, k) for I, deps in plan for O2, mv in deps if O2 is O and mv == "straight"
                    for k in range(len(I["lanes"]))]
            if not srcs:
                continue
            for j in range(len(O["lanes"])):
                if (id(O), j) not in fed:
                    I, k = min(srcs, key=lambda ik: lateral(ik[0], ik[1], O, j))
                    pairs.append((I, k, O, j, "straight"))
        # approach lanes still without a way out: nearest sensible movement
        served = {(id(I), k) for I, k, *_ in pairs}
        for I, deps in plan:
            n_i = len(I["lanes"])
            for k in range(n_i):
                if (id(I), k) in served or not deps:
                    continue
                pick = None
                for want in (("left",) if k < n_i / 2 else ("right",)) + ("right", "left", "straight"):
                    cand = [O for O, mv in deps if mv == want]
                    if cand:
                        pick = (cand[0], want)
                        break
                O, mv = pick
                n_o = len(O["lanes"])
                ko = min(k, n_o - 1) if mv != "right" else max(0, n_o - 1 - (n_i - 1 - k))
                pairs.append((I, k, O, ko, mv))
        pairs = self._keep_order(pairs, end_pt, start_pt)
        seen = set()
        made = []
        for I, ki, O, ko, mv in pairs:
            lin = lanes[I["lanes"][ki]]
            lout = lanes[O["lanes"][ko]]
            cid = f"{lin.id}~{lout.id}"
            if cid in seen:
                continue
            seen.add(cid)
            x0, y0, h0 = lin.poly.at(lin.length)
            x3, y3, h3 = lout.poly.at(0.0)
            if math.hypot(x3 - x0, y3 - y0) < 0.5:
                continue
            if c.kind == "deadend":
                pts = _cubic((x0, y0), float(h0), (x3, y3), float(h3), handle=7.0)
            else:
                pts = _cubic((x0, y0), float(h0), (x3, y3), float(h3), k=0.33 if mv == "straight" else 0.39)
            try:
                poly = Polyline(pts)
            except ValueError:
                continue
            made.append((I, lin, lout, cid, mv, poly, c.kind != "deadend" and _hooked(poly)))
        # a turn that doubles back on itself in a hook no car can steer round (two roads meeting in a narrow
        # V: the 'left' from one into the other is a U-turn on the spot) is not a movement anyone makes: it
        # goes, wherever its lane has another way out and the lane it leads to another way in
        ways_out, ways_in = defaultdict(int), defaultdict(int)
        for _, lin, lout, _, _, _, hook in made:
            if not hook:
                ways_out[lin.id] += 1
                ways_in[lout.id] += 1
        for I, lin, lout, cid, mv, poly, hook in made:
            if hook and ways_out[lin.id] and ways_in[lout.id]:
                continue
            cn = Lane(cid, poly, lin.width, "connector", lout.road, min(lin.speed_limit, lout.speed_limit))
            cn.movement = mv
            cn.freeway = lin.freeway and lout.freeway
            cn.level = lin.level if lin.level == lout.level else None
            cn.node = c.id
            cn.lc_ok_until = -1.0
            m.add_lane(cn)
            m.link(lin.id, cid)
            m.link(cid, lout.id)
            out.append((cn, I))

    @staticmethod
    def _lane_links(counts, n):
        """Lanes of several roads lying side by side (`counts` lanes each, left to right) against the `n`
        lanes of the one road they join or come from: (index among the many, index among the n) links that
        keep the order across the road, leave no lane out on either side, and where lanes must share put
        that at the seam between two roads — the ramp lane joins the lane beside it."""
        m = sum(counts)
        if m < n:
            return [(min(j * m // n, m - 1), j) for j in range(n)]
        e = m - n
        ends = np.cumsum(counts)[:-1] - 1  # the last lane of every road but the rightmost
        seams = sorted(range(len(ends)), key=lambda b: min(counts[b], counts[b + 1]))
        share = {int(ends[b]) for b in seams[:e]}
        if len(share) < e:
            return [(i, min(i * n // m, n - 1)) for i in range(m)]
        out, j = [], 0
        for i in range(m):
            out.append((i, j))
            j += i not in share
        return out

    def _keep_order(self, pairs, end_pt, start_pt):
        """Roads that merge into one, or one that forks: traffic keeps its order across the road. Matching
        every lane to the 'nearest' lane of the other road goes wrong when the lane ends lie a hundred
        metres apart on converging roads — the ramp on the right was wired to the left lane of the road it
        joins, straight across the other three (94 such crossings on the Charlotte map; cars ran into each
        other there at speed). Where the straight-through links into one road, or out of one road, are out
        of order they are laid out again from left to right over the same lanes; links that were in order
        are left exactly as they were."""

        def straight_links(pairs):
            st = [q for q in pairs if q[4] == "straight"]
            outs_of, ins_of, road = {}, {}, {}
            for I, k, O, j, _ in st:
                outs_of.setdefault(id(I), set()).add(id(O))
                ins_of.setdefault(id(O), set()).add(id(I))
                road[id(I)], road[id(O)] = I, O
            return st, outs_of, ins_of, road

        def side(R, pt, origin, h):  # how far left of the axis a road's lanes lie, on average
            P = [pt(R, k) for k in range(len(R["lanes"]))]
            return float(np.mean([-(q[0] - origin[0]) * math.sin(h) + (q[1] - origin[1]) * math.cos(h) for q in P]))

        def in_order(links):  # links: (rank on the many-road side, lane on the one-road side)
            links = sorted(links)
            return all(links[i][1] <= links[i + 1][1] for i in range(len(links) - 1))

        st, outs_of, ins_of, road = straight_links(pairs)
        if len(st) < 2:
            return pairs
        drop, add = set(), []
        for oid, iids in ins_of.items():  # merges: several roads into O (their lanes that go there)
            if len(iids) < 2:
                continue
            O = road[oid]
            n_o = len(O["lanes"])
            origin = np.mean([start_pt(O, j) for j in range(n_o)], axis=0)
            # (across the line from where they all come from to where they join: the road they join may
            # bend away right after the join, and its own heading there says little about the approach)
            back = np.mean([end_pt(road[i], k) for i in iids for k in range(len(road[i]["lanes"]))], axis=0)
            axis = math.atan2(origin[1] - back[1], origin[0] - back[0])
            roads = sorted((road[i] for i in iids), key=lambda R: -side(R, end_pt, origin, axis))
            grp = [q for q in st if q[2] is O]
            used = [sorted({q[1] for q in grp if q[0] is R}) for R in roads]
            flat = [(R, k) for R, ks in zip(roads, used) for k in ks]
            rank = {(id(R), k): n for n, (R, k) in enumerate(flat)}
            if in_order([(rank[(id(q[0]), q[1])], q[3]) for q in grp]):
                continue
            drop.update(id(q) for q in grp)
            add += [(flat[i][0], flat[i][1], O, j, "straight") for i, j in self._lane_links([len(u) for u in used], n_o)]
        if drop:
            pairs = [q for q in pairs if id(q) not in drop] + add
            st, outs_of, ins_of, road = straight_links(pairs)
        drop, add = set(), []
        for iid, oids in outs_of.items():  # forks: I into several roads (the lanes of theirs it feeds)
            if len(oids) < 2:
                continue
            I = road[iid]
            grp = [q for q in st if q[0] is I]
            ks = sorted({q[1] for q in grp})
            origin = np.mean([end_pt(I, k) for k in range(len(I["lanes"]))], axis=0)
            ahead = np.mean([start_pt(road[o], j) for o in oids for j in range(len(road[o]["lanes"]))], axis=0)
            axis = math.atan2(ahead[1] - origin[1], ahead[0] - origin[0])
            roads = sorted((road[o] for o in oids), key=lambda R: -side(R, start_pt, origin, axis))
            used = [sorted({q[3] for q in grp if q[2] is R}) for R in roads]
            flat = [(R, j) for R, js in zip(roads, used) for j in js]
            rank = {(id(R), j): n for n, (R, j) in enumerate(flat)}
            if in_order([(rank[(id(q[2]), q[3])], ks.index(q[1])) for q in grp]):
                continue
            drop.update(id(q) for q in grp)
            add += [(I, ks[i], flat[n][0], flat[n][1], "straight")
                    for n, i in self._lane_links([len(u) for u in used], len(ks))]
        if drop:
            pairs = [q for q in pairs if id(q) not in drop] + add
        return pairs

    # ---------------------------------------------------------------- pruning
    def _prune(self, m: RoadMap, exits: set):
        lanes = m.lanes
        # 1. lanes that dead-end inside the map (one-way streets ending in excluded service roads, OSM
        #    tagging errors, ...) and the connectors / lanes that only lead into them
        alive = set(lanes)
        while True:
            dead = {lid for lid in alive if lid not in exits
                    and not any(q in alive for q in lanes[lid].successors)}
            if not dead:
                break
            alive -= dead
        # 2. largest strongly connected component (successors + usable lane changes)
        ids = [lid for lid in lanes if lid in alive]
        index = {lid: i for i, lid in enumerate(ids)}
        adj = [[] for _ in ids]
        for i, lid in enumerate(ids):
            ln = lanes[lid]
            adj[i] = [index[q] for q in ln.successors if q in index]
            if ln.lc_ok_until > 2.0:  # only lanes long enough to actually change lanes in
                adj[i] += [index[nb] for nb in (ln.left, ln.right) if nb in index]
        comp = _tarjan(len(ids), adj)
        size = defaultdict(float)
        for i, c in enumerate(comp):
            size[c] += lanes[ids[i]].length
        best = max(size, key=size.get)
        scc = {i for i, c in enumerate(comp) if c == best}
        radj = [[] for _ in ids]
        for i, js in enumerate(adj):
            for j in js:
                radj[j].append(i)

        def closure(graph, start):
            seen = set(start)
            stack = list(start)
            while stack:
                i = stack.pop()
                for j in graph[i]:
                    if j not in seen:
                        seen.add(j)
                        stack.append(j)
            return seen

        # 3. core + everything that feeds it + everything reachable from those (traffic entering at a
        #    corner of the bbox can still drive through and leave; nothing kept dead-ends mid-map)
        keep_ids = {ids[i] for i in closure(adj, closure(radj, scc))}
        for lid in list(lanes):
            if lid not in keep_ids:
                del lanes[lid]
        for ln in lanes.values():
            ln.successors = [q for q in ln.successors if q in keep_ids]
            ln.predecessors = [q for q in ln.predecessors if q in keep_ids]
            if ln.left not in keep_ids:
                ln.left = None
            if ln.right not in keep_ids:
                ln.right = None
        self._scc_ids = {ids[i] for i in scc}
        return keep_ids

    # ---------------------------------------------------------------- signals + crosswalks + peds
    def _signals(self, m: RoadMap, clusters, conn_by_cluster, stoplines):
        lanes = m.lanes
        juncs = [c for c in clusters.values() if c.kind == "junction" and c.ins]
        if not juncs:
            return
        C = np.array([c.c for c in juncs])
        sig_cl = set()
        for nid in self.signal_nodes:
            ll = self.nodes.get(nid)
            if ll is None:
                continue
            x, y = self.pos.get(nid) or self.proj(*ll)
            if abs(x) > self.hx + 20 or abs(y) > self.hy + 20:
                continue
            c = self.cl_of.get(nid)
            if c is not None and c.kind == "junction" and c.ins:
                sig_cl.add(id(c))
                continue
            d = np.hypot(C[:, 0] - x, C[:, 1] - y)
            i = int(np.argmin(d))
            if d[i] < max(juncs[i].R.values(), default=10.0) + 12.0:
                sig_cl.add(id(juncs[i]))
        for c in juncs:
            if id(c) not in sig_cl:
                continue
            conns = [(cn, I) for cn, I in conn_by_cluster.get(c.id, ()) if cn.id in lanes]
            if not conns:
                continue
            c.signal = True
            # which approaches share a green: the two directions of one street go together; any two
            # approaches whose paths cross or merge (right turns aside) never do. Worked out from the
            # turn paths themselves, so skewed, rotated and 5-way junctions get it right too.
            ins = list(c.ins)
            k_of = {id(I): k for k, I in enumerate(ins)}
            cons = defaultdict(list)
            for cn, I in conns:
                if id(I) in k_of:
                    cons[k_of[id(I)]].append(cn)

            def clash(i, j, same=False):
                """same=True: only like against like (straight v straight, left v left) - what must not
                clash between the two directions of one street (a left across oncoming traffic is fine:
                it yields or has its own arrow)."""
                for a_ in cons[i]:
                    if a_.movement == "right":
                        continue
                    for b_ in cons[j]:
                        if b_.movement == "right" or (same and a_.movement != b_.movement):
                            continue
                        if (set(a_.successors) & set(b_.successors)) or _cross(a_.poly.pts, b_.poly.pts):
                            return True
                return False
            par = list(range(len(ins)))

            def find(q):
                while par[q] != q:
                    par[q] = par[par[q]]
                    q = par[q]
                return q
            for i in range(len(ins)):
                best = None
                for j in range(len(ins)):
                    if j == i:
                        continue
                    dev = abs(_wrap(ins[j]["end_h"] - ins[i]["end_h"] - math.pi))
                    if dev < math.radians(40) and (best is None or dev < best[0]) and not clash(i, j, True):
                        best = (dev, j)
                if best is not None:
                    par[find(i)] = find(best[1])
            roots = sorted({find(i) for i in range(len(ins))})
            mem = {r: [i for i in range(len(ins)) if find(i) == r] for r in roots}
            adj = {r: set() for r in roots}
            for x_ in range(len(roots)):
                for y_ in range(x_ + 1, len(roots)):
                    ra, rb = roots[x_], roots[y_]
                    if any(clash(i, j) for i in mem[ra] for j in mem[rb]):
                        adj[ra].add(rb)
                        adj[rb].add(ra)
            colour = {}
            for r in sorted(roots, key=lambda r: (-len(adj[r]), r)):
                if not adj[r]:
                    continue
                used_c = {colour[q] for q in adj[r] if q in colour}
                colour[r] = next(k for k in range(len(roots) + 1) if k not in used_c)

            def axis(r):
                hs = [ins[i]["end_h"] for i in mem[r]]
                return 0.5 * math.atan2(sum(math.sin(2 * h) for h in hs), sum(math.cos(2 * h) for h in hs))

            def axdev(a_, b_):
                return abs(_wrap(2 * (a_ - b_))) / 2
            for r in roots:  # approaches that conflict with nobody: go with the most parallel street
                if r not in colour:
                    done_ = [q for q in roots if q in colour]
                    colour[r] = colour[min(done_, key=lambda q: axdev(axis(q), axis(r)))] if done_ else 0
            ncol = max(colour.values()) + 1
            # names: the more north-south of the first two groups is "ns", the other "ew"; then p3, p4...
            col_axis = {}
            for k in range(ncol):
                hs = [ins[i]["end_h"] for r in roots if colour[r] == k for i in mem[r]]
                col_axis[k] = 0.5 * math.atan2(sum(math.sin(2 * h) for h in hs), sum(math.cos(2 * h) for h in hs))
            th = col_axis[0]
            if ncol >= 2:
                ns_k = 0 if abs(math.sin(col_axis[0])) >= abs(math.sin(col_axis[1])) else 1
                name = {ns_k: "ns", 1 - ns_k: "ew"}
            else:
                name = {0: "ns" if abs(math.sin(th)) > abs(math.cos(th)) else "ew"}
            for k in range(2, ncol):
                name[k] = f"p{k + 1}"
            grp = {i: name[colour[find(i)]] for i in range(len(ins))}
            c.group_axis = col_axis[next(k for k, v in name.items() if v == name[0])] if 0 in name else th
            names = [name[k] for k in sorted(name)]
            if "ns" not in names or "ew" not in names:  # a spare phase: the pedestrians' turn
                names = sorted(set(names) | {"ns", "ew"}, key=lambda q: (q.startswith("p"), q))

            def group(h, ins=ins, grp=grp):
                """Signal group of the approach whose street runs most nearly along bearing h."""
                i = min(range(len(ins)), key=lambda i: abs(_wrap(2 * (ins[i]["end_h"] - h))))
                return grp[i]

            def walk_of(h, ins=ins, grp=grp, names=names):
                """Phase in which people cross the leg at bearing h: its own street is stopped - the
                green of the most nearly perpendicular other street (or the spare phase)."""
                g = group(h)
                others = [i for i in range(len(ins)) if grp[i] != g]
                if not others:
                    return next(q for q in names if q != g)
                i = max(others, key=lambda i: abs(_wrap(2 * (ins[i]["end_h"] - h))))
                return grp[i]

            sid = f"sig_{c.id}"
            used = set()
            for cn, I in conns:
                k = k_of.get(id(I))
                g = grp[k] if k is not None else group(I["end_h"])
                # a left turn only needs its own protected phase if oncoming traffic exists
                # (one-way streets and T-junction stems turn left with the through phase)
                opposed = any(abs(_wrap(J["end_h"] - I["end_h"] - math.pi)) < math.radians(45)
                              for j, J in enumerate(ins) if J is not I and grp[j] == g)
                cn.signal = sid
                cn.phase = g + ("_left" if cn.movement == "left" and opposed else "")
                used.add(cn.phase)
            phases = []
            for g in names:
                phases += [(g, 26.0), (g + "_Y", 3.5), ("AR", 1.5)]
                if g + "_left" in used:
                    phases += [(g + "_left", 7.0), (g + "_left_Y", 3.0), ("AR", 1.5)]
            heads = []
            for I in c.ins:
                ls = [lanes[l] for l in I["lanes"]]
                ends = np.array([l.poly.pts[-1] for l in ls])
                pm = ends.mean(axis=0)
                h = I["end_h"]
                u = np.array([math.cos(h), math.sin(h)])
                r = np.array([u[1], -u[0]])
                far = 2.0 * float(np.dot(c.c - pm, u))
                hp = pm + u * max(far, 8.0)
                heads.append({"x": round(float(hp[0]), 2), "y": round(float(hp[1]), 2),
                              "heading": round(math.atan2(-u[1], -u[0]), 4), "group": grp[k_of[id(I)]]})
                W = ls[0].width
                a = ends[0] - r * W / 2
                b = ends[-1] + r * W / 2
                stoplines.append({"pts": [_r2(a), _r2(b)], "lane": ls[-1].id})
            m._sig_draws = getattr(m, "_sig_draws", []) + [sid]  # (load_osm re-draws the offsets in this order)
            m.signals[sid] = SignalPlan(sid, float(c.c[0]), float(c.c[1]), offset=self.rng.uniform(0.0, 90.0),
                                        heads=heads, phases=tuple(phases))
            self._crosswalks(m, c, group, sid=sid, marked=True, walk_of=walk_of)
        if not os.environ.get("FSD_NO_PRIORITY"):
            self._priority(m, clusters, conn_by_cluster, stoplines)
        # every other city junction: corners + legal (unmarked) crossings; mid-block lane changes: corners
        for c in clusters.values():
            if c.signal or not (c.ins or c.outs):
                continue
            if c.kind == "junction":
                bearings = [r["end_h"] for r in c.ins] + [r["start_h"] for r in c.outs]
                th = 0.5 * math.atan2(sum(math.sin(2 * b) for b in bearings), sum(math.cos(2 * b) for b in bearings))
                a_name, b_name = ("ns", "ew") if abs(math.sin(th)) > abs(math.cos(th)) else ("ew", "ns")

                def group(h, th=th, a_name=a_name, b_name=b_name):
                    a = h - th
                    return a_name if abs(math.cos(a)) >= abs(math.sin(a)) else b_name
                self._crosswalks(m, c, group, sid=None, marked=False)
            elif c.kind == "transition":
                self._crosswalks(m, c, lambda h: "ns", sid=None, marked=False, cross=False)
        self._sidewalks(m, clusters)
        if not os.environ.get("FSD_NO_PEDCLEAN"):
            self._ped_clean(m)
            self._people_cross(m)

    def _priority(self, m: RoadMap, clusters, conn_by_cluster, stoplines):
        """Junctions without signals: who gives way. The bigger street (road class, then lanes) keeps the
        right of way and the others get a stop sign (a slip road: a yield sign); a left turn off the main
        street gives way to oncoming traffic. Where the streets are equals - or the main street is not one
        straight-through pair - it is an all-way stop, taken in order of arrival. Worked out from which
        turn paths actually cross or join, so a bend or a lane split gets no sign at all."""
        lanes = m.lanes
        CLS = {"motorway": 7, "trunk": 6, "primary": 5, "secondary": 4, "tertiary": 3, "unclassified": 2,
               "residential": 2, "living_street": 1, "service": 1}
        signs = self._signs = []
        st = {"stop": 0, "yield": 0, "allway": 0, "main_left": 0}
        for c in clusters.values():
            if c.signal or c.kind != "junction" or len(c.ins) < 2:
                continue
            ins = list(c.ins)
            k_of = {id(I): k for k, I in enumerate(ins)}
            cons = defaultdict(list)
            for cn, I in conn_by_cluster.get(c.id, ()):
                if cn.id in lanes and id(I) in k_of:
                    cons[k_of[id(I)]].append(cn)

            def meet(a_, b_):
                if a_.movement == "right" and b_.movement == "right":
                    return bool(set(a_.successors) & set(b_.successors))
                return bool(set(a_.successors) & set(b_.successors)) or _cross(a_.poly.pts, b_.poly.pts)

            ks = [k for k in range(len(ins)) if cons[k]]
            pairs = {(i, j) for i in ks for j in ks if i < j and any(meet(a_, b_) for a_ in cons[i] for b_ in cons[j])}
            if not pairs:
                continue
            inv = sorted({k for pr in pairs for k in pr})
            if all(ins[k]["edge"].hw.startswith("motorway") for k in inv):
                continue  # freeway ramps joining / leaving: merging, not a give-way junction

            def link(k):
                return ins[k]["edge"].hw.endswith("_link")

            def key(k):
                e = ins[k]["edge"]
                if e.ring:
                    return (9, 0)  # whoever is on the ring goes first
                return (CLS.get(e.hw.replace("_link", ""), 2), e.nf + e.nb)

            def facing(i, j):
                return abs(_wrap(ins[i]["end_h"] - ins[j]["end_h"] - math.pi)) < math.radians(40)

            solid = [k for k in inv if not link(k)]
            main = []
            if solid:
                top = max(key(k) for k in solid)
                M = [k for k in solid if key(k) == top]
                hard = [(i, j) for (i, j) in pairs if i in M and j in M and not facing(i, j)]
                if not hard:
                    main = M
                else:
                    opp = [(i, j) for i in M for j in M if i < j and facing(i, j)]
                    if len(opp) == 1:
                        main = list(opp[0])
            allway = not main
            for k in inv:
                I = ins[k]
                if k in main:
                    for cn in cons[k]:
                        if cn.movement == "left" and any(
                                meet(cn, b_) for j in main if j != k for b_ in cons[j] if b_.movement != "left"):
                            cn.control, cn.pri = "yield", 1
                            st["main_left"] += 1
                    continue
                ctl = "yield" if (link(k) or any(ins[q]["edge"].ring for q in main)) and not allway else "stop"
                for cn in cons[k]:
                    cn.control, cn.pri = ctl, 0
                st[ctl] += 1
                ls = [lanes[l] for l in I["lanes"] if l in lanes]
                if not ls:
                    continue
                ends = np.array([l.poly.pts[-1] for l in ls])
                h = I["end_h"]
                u = np.array([math.cos(h), math.sin(h)])
                r = np.array([u[1], -u[0]])
                W = ls[0].width
                if ctl == "stop":
                    stoplines.append({"pts": [_r2(ends[0] - r * W / 2), _r2(ends[-1] + r * W / 2)], "lane": ls[-1].id})
                sp = ends[-1] + r * (W / 2 + 1.1) - u * 0.6
                signs.append({"x": round(float(sp[0]), 2), "y": round(float(sp[1]), 2), "h": round(float(h), 3),
                              "kind": "allway" if (allway and ctl == "stop") else ctl, "lane": ls[-1].id})
            st["allway"] += int(allway)
        self.stats_priority = st

    def _crosswalks(self, m: RoadMap, c: _Cluster, group, sid=None, marked=True, cross=True, walk_of=None):
        """Crosswalk on every leg of a junction, just inside the stop lines; shared corners. Signalised
        junctions get painted, signal-timed crossings; any other city junction gets the legal unmarked
        crossing (people cross in a gap). cross=False (a street that just changes lanes mid-block): only
        the sidewalk corners, so the sidewalks carry on through."""
        legs = []
        for e, end in c.ends:
            if e.cpts is None or e.hw.startswith(("motorway", "trunk_link")):
                continue
            if not (e.lanes_f or e.lanes_b) or not any(l in m.lanes for l in e.lanes_f + e.lanes_b):
                continue
            pts = e.cpts if end == 0 else e.cpts[::-1]
            p_end = pts[0]
            q = pts[min(3, len(pts) - 1)]
            u = q - p_end
            n = math.hypot(*u)
            if n < 1e-6:
                continue
            u = u / n  # outward
            r = np.array([u[1], -u[0]])  # right of outward direction
            lh, rh = e.half_widths()
            if end == 1:  # walking the edge backwards: its left is our right
                lh, rh = rh, lh
            p = p_end - u * (CW_HALF + 0.3)  # just past the stop line
            a = p + r * (rh + 0.8)  # right end (clockwise side)
            b = p - r * (lh + 0.8)  # left end (counter-clockwise side)
            # a corner where turning cars cut across: people wait further back on the corner
            for _ in range(8):
                if not self._on_road(m, float(a[0]), float(a[1]), e.level, margin=-0.3):
                    break
                a = a + r * 0.5
            for _ in range(8):
                if not self._on_road(m, float(b[0]), float(b[1]), e.level, margin=-0.3):
                    break
                b = b - r * 0.5
            ang = math.atan2(u[1], u[0])
            legs.append({"edge": e, "end": end, "ang": ang, "a": a, "b": b, "u": u, "lh": lh, "rh": rh,
                         "walk": walk_of(ang) if walk_of is not None else ("ew" if group(ang) == "ns" else "ns")})
        if len(legs) < 2:
            return
        legs.sort(key=lambda L: L["ang"])
        # every leg keeps its own two kerb points, so each crossing runs straight across its own road
        # (moving them to a shared corner bent the crossings into long zig-zags across big junctions);
        # neighbouring legs' kerb points are joined by a short corner walk round the kerb / across a median
        k0 = 0
        node_of = {}
        for i, L in enumerate(legs):
            for side in ("a", "b"):
                cid = f"pc_{c.id}_{k0 + 2 * i + (side == 'b')}"
                p = L[side]
                m.ped_nodes[cid] = (round(float(p[0]), 2), round(float(p[1]), 2))
                node_of[(i, side)] = cid
        corners = []
        for i, L in enumerate(legs):
            j = (i + 1) % len(legs)
            if j == i:
                continue
            N = legs[j]
            pa, pb = L["b"], N["a"]
            d = float(np.hypot(*(pa - pb)))
            turn = (N["ang"] - L["ang"]) % (2 * math.pi)
            if cross:
                # the walk round the corner must stay outside both roads: N's kerb point is on L's left,
                # L's kerb point is on N's right (else the two are on far sides of a road)
                lft = np.array([-L["u"][1], L["u"][0]])
                rgt = np.array([N["u"][1], -N["u"][0]])
                ok = (d < 25.0 and turn < 2.6 and float((pb - pa) @ lft) > -1.0
                      and float((pa - pb) @ rgt) > -1.0)
            else:  # mid-block lane-count change: the sidewalk carries straight on past the taper
                ok = d < 160.0 and turn > 2.6
            if ok and d > 0.05:
                path, refs = [pa, pb], [None, None]
                if not cross:  # follow the road's own bend through the taper, at kerb distance
                    path, refs = self._kerb_path(L, N, pa, pb)
                corners.append((node_of[(i, "b")], node_of[(j, "a")], path, refs))
        self._walk_infos = getattr(self, "_walk_infos", [])
        for u_, v_, path, refs in corners:
            info = {"type": "corner", "edge": (u_, v_),
                    "path": [[float(q[0]), float(q[1])] for q in path]}
            info["path"][0] = list(m.ped_nodes[u_])
            info["path"][-1] = list(m.ped_nodes[v_])
            self._walk_infos.append((info, refs))
            m.ped_graph.setdefault(u_, []).append((v_, info))
            m.ped_graph.setdefault(v_, []).append((u_, info))
        c_legs = []
        for i, L in enumerate(legs):
            na, nb = node_of[(i, "a")], node_of[(i, "b")]
            A = np.array(m.ped_nodes[na])
            B = np.array(m.ped_nodes[nb])
            v = B - A
            n = math.hypot(*v)
            if n < 2.0:
                continue
            if cross:
                w = np.array([-v[1], v[0]]) / n * CW_HALF
                poly = [tuple(_r2(A - w)), tuple(_r2(B - w)), tuple(_r2(B + w)), tuple(_r2(A + w))]
                cw = Crosswalk(f"cw_{c.id}_{i}", c.id, sid, L["walk"], tuple(_r2(A)), tuple(_r2(B)), poly,
                               marked=marked)
                m.crosswalks.append(cw)
                if L["edge"].hw == "motorway_link":
                    # a ramp that ends at a street corner where people cross is a city street by then, not
                    # freeway: drivers on it must expect (and stop for) people
                    for lid in L["edge"].lanes_f + L["edge"].lanes_b:
                        if lid in m.lanes:
                            m.lanes[lid].freeway = False
                info = {"type": "cross", "cw": cw}
                m.ped_graph.setdefault(na, []).append((nb, info))
                m.ped_graph.setdefault(nb, []).append((na, info))
            c_legs.append((L["edge"], L["end"], na, nb))
        self._legs = getattr(self, "_legs", {})
        self._legs[c.id] = c_legs

    # ---------------------------------------------------------------- pedestrian network sanity
    def _road_grid(self, m: RoadMap):
        """Lane centreline samples every 1 m (6 m grid) for 'is this point on a driving lane' tests."""
        g = getattr(self, "_rgrid", None)
        if g is not None:
            return g
        X, Y, H, W, L, I = [], [], [], [], [], []
        ids = []
        for lid, ln in m.lanes.items():
            if ln.kind not in ("drive", "ramp", "connector") or ln.length < 0.5:
                continue
            ss = np.arange(0.0, ln.length + 0.5, 1.0)
            ss[-1] = min(ss[-1], ln.length)
            x, y, h = ln.poly.at(ss)
            X.append(x), Y.append(y), H.append(h), W.append(np.full(len(ss), ln.width / 2))
            L.append(np.full(len(ss), -99 if ln.level is None else ln.level))
            I.append(np.full(len(ss), len(ids)))
            ids.append(lid)
        X, Y, H, W, L, I = (np.concatenate(q) for q in (X, Y, H, W, L, I))
        self._rgrid = g = (X, Y, H, W, L, I, ids, self._cells(X, Y))
        self._rnb = {}
        return g

    @staticmethod
    def _cells(X, Y):
        """Sample indices by 6 m cell."""
        gx, gy = (X // 6).astype(np.int64), (Y // 6).astype(np.int64)
        order = np.lexsort((gy, gx))
        gx, gy = gx[order], gy[order]
        brk = np.flatnonzero((np.diff(gx) != 0) | (np.diff(gy) != 0)) + 1
        st = np.concatenate([[0], brk])
        en = np.concatenate([brk, [len(order)]])
        return {(int(gx[a]), int(gy[a])): order[a:b] for a, b in zip(st, en)}

    @staticmethod
    def _nbhd(g, key, cache):
        """The samples in the 3 x 3 cells around `key`: (x, y, cos h, sin h, half width, level or z, index)."""
        v = cache.get(key)
        if v is None:
            cells = g[7]
            js = [cells[k] for k in ((key[0] + a, key[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)) if k in cells]
            if js:
                j = np.concatenate(js)
                v = (g[0][j], g[1][j], np.cos(g[2][j]), np.sin(g[2][j]), g[3][j], g[4][j], j)
            else:
                v = ()
            cache[key] = v
        return v

    def _road_at(self, m: RoadMap, x, y, z, dz=1.5, margin=0.0, exclude=()):
        """Lane ids (other than `exclude`) whose pavement covers (x, y) within dz of height z (after
        _elevate: uses the real lane heights)."""
        g = getattr(self, "_zgrid", None)
        if g is None:
            X, Y, H, W, Z, I, ids = [], [], [], [], [], [], []
            for lid, ln in m.lanes.items():
                if ln.kind not in ("drive", "ramp", "connector") or ln.length < 0.5:
                    continue
                ss = np.arange(0.0, ln.length + 0.5, 1.0)
                ss[-1] = min(ss[-1], ln.length)
                x_, y_, h_ = ln.poly.at(ss)
                X.append(x_), Y.append(y_), H.append(h_), W.append(np.full(len(ss), ln.width / 2))
                Z.append(np.array([ln.z_at(float(q)) for q in ss]) if ln.zk is not None else np.zeros(len(ss)))
                I.append(np.full(len(ss), len(ids)))
                ids.append(lid)
            X, Y, H, W, Z, I = (np.concatenate(q) for q in (X, Y, H, W, Z, I))
            self._zgrid = g = (X, Y, H, W, Z, I, ids, self._cells(X, Y))
            self._znb = {}
        v = self._nbhd(g, (int(x // 6), int(y // 6)), self._znb)
        if not v:
            return []
        X, Y, C, S, W, Z, j = v
        dx, dy = x - X, y - Y
        ok = (np.abs(dx * C + dy * S) <= 0.55) & (np.abs(dy * C - dx * S) < W + margin) & (np.abs(Z - z) < dz)
        if not ok.any():
            return []
        I, ids = g[5], g[6]
        out = {ids[int(I[q])] for q in j[ok]}
        return [q for q in out if q not in exclude]

    def _road_below(self, m: RoadMap, x, y, ztop, margin=0.4):
        """Is there a driving lane at (x, y) lower than ztop (something a bridge support would stand in)?"""
        self._road_at(m, 1e9, 1e9, 0.0)  # make sure the grid exists
        v = self._nbhd(self._zgrid, (int(x // 6), int(y // 6)), self._znb)
        if not v:
            return False
        X, Y, C, S, W, Z, _ = v
        dx, dy = x - X, y - Y
        return bool(((np.abs(dx * C + dy * S) <= 0.55) & (np.abs(dy * C - dx * S) < W + margin) & (Z < ztop)).any())

    def _on_road(self, m: RoadMap, x, y, level, margin=0.2):
        """Is (x, y) on a driving lane / turn path at this grade level (within its width + margin)?"""
        g = self._road_grid(m)
        v = self._nbhd(g, (int(x // 6), int(y // 6)), self._rnb)
        if not v:
            return False
        X, Y, C, S, W, L, _ = v
        dx, dy = x - X, y - Y
        ok = (np.abs(dx * C + dy * S) <= 0.55) & (np.abs(dy * C - dx * S) < W + margin)
        if level is not None:
            ok &= (L == level) | (L == -99)
        return bool(ok.any())

    def _on_road_pts(self, m: RoadMap, P, level, margin=0.2):
        """_on_road for many points at once: a boolean per point."""
        P = np.asarray(P, float).reshape(-1, 2)
        out = np.zeros(len(P), bool)
        if not len(P):
            return out
        g = self._road_grid(m)
        # grouped by 18 m block: each block's candidates are the 6 m cells it covers plus one ring
        gx, gy = (P[:, 0] // 18).astype(np.int64), (P[:, 1] // 18).astype(np.int64)
        key = gx * 2000003 + gy
        uk = np.unique(key)
        cache = self._rnb
        for k in uk:
            sel = np.flatnonzero(key == k) if len(uk) > 1 else np.arange(len(P))
            ck = ("b", int(gx[sel[0]]), int(gy[sel[0]]))
            v = cache.get(ck)
            if v is None:
                cells = g[7]
                a0, b0 = 3 * ck[1], 3 * ck[2]
                js = [cells[q] for q in ((a0 + i, b0 + j) for i in range(-1, 4) for j in range(-1, 4)) if q in cells]
                if js:
                    j = np.concatenate(js)
                    v = (g[0][j], g[1][j], np.cos(g[2][j]), np.sin(g[2][j]), g[3][j], g[4][j], j)
                else:
                    v = ()
                cache[ck] = v
            if not v:
                continue
            X, Y, C, S, W, L, _ = v
            dx, dy = P[sel, 0, None] - X[None, :], P[sel, 1, None] - Y[None, :]
            ok = (np.abs(dx * C + dy * S) <= 0.55) & (np.abs(dy * C - dx * S) < W + margin)
            if level is not None:
                ok &= ((L == level) | (L == -99))[None, :]
            out[sel] = ok.any(1)
        return out

    def _people_cross(self, m: RoadMap):
        """A lane that people cross on a crossing is a city street there, whatever the map data calls the
        road (the foot of an off-ramp at a street corner): it is not freeway, so drivers on it expect and
        stop for people."""
        if not m.crosswalks:
            return
        cells = defaultdict(list)
        for cw in m.crosswalks:
            P = np.asarray(cw.poly, float)
            c = P.mean(0)
            cells[(int(c[0] // 30), int(c[1] // 30))].append(P)
        n = 0
        for ln in m.lanes.values():
            if not ln.freeway or ln.kind == "connector":
                continue
            ss = np.arange(0.0, ln.length + 1.0, 1.5)
            x, y, _ = ln.poly.at(np.minimum(ss, ln.length))
            hit = False
            for key in {(int(a // 30) + i, int(b // 30) + j) for a, b in zip(x[::10], y[::10]) for i in (-1, 0, 1) for j in (-1, 0, 1)}:
                for P in cells.get(key, ()):
                    d = np.roll(P, -1, axis=0) - P  # inside a convex quad: same side of all four edges
                    sd = d[None, :, 0] * (y[:, None] - P[None, :, 1]) - d[None, :, 1] * (x[:, None] - P[None, :, 0])
                    if bool(((sd >= 0).all(1) | (sd <= 0).all(1)).any()):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                ln.freeway = False
                n += 1
        self._ramp_feet = n

    def _ped_clean(self, m: RoadMap):
        """Drop any crossing, sidewalk or corner walk that would put people where cars drive: crossings
        painted over another crossing or across a lane mid-run, sidewalks of a road that runs right
        alongside another road (turn bays, slip lanes, zero-width medians), corner walks across a lane."""
        def drop_link(info):
            u, v = info["edge"]
            m.ped_graph[u] = [q for q in m.ped_graph.get(u, []) if q[1] is not info]
            m.ped_graph[v] = [q for q in m.ped_graph.get(v, []) if q[1] is not info]

        def samples(P, step=1.5, skip=1.0):
            P = np.asarray([q[:2] for q in P], float)
            sa = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
            if sa[-1] <= 2 * skip:
                return []
            ss = np.arange(skip, sa[-1] - skip + 1e-6, step)
            return list(zip(np.interp(ss, sa, P[:, 0]), np.interp(ss, sa, P[:, 1])))

        lvl_of = {}
        for cl in getattr(self, "_legs", {}).values():
            for e, end, na, nb in cl:
                lvl_of[na] = lvl_of[nb] = e.level
        # crossings: keep the first of any two painted over each other; none across a lane mid-run
        X, Y, H, W, L, I, ids, cells = self._road_grid(m)
        kept, dropped = [], 0
        grid = defaultdict(list)
        for cw in m.crosswalks:
            P = np.asarray(cw.poly, float)
            bad = False
            keys = {(int(x // 20), int(y // 20)) for x, y in P}
            for k in keys:
                for o in grid.get(k, ()):
                    if _convex_overlap(P, np.asarray(o.poly, float)) > 3.0:
                        bad = True
                        break
                if bad:
                    break
            if not bad:
                A, B = np.asarray(cw.a, float), np.asarray(cw.b, float)
                lv = next((e.level for e, _, _, _ in self._legs.get(cw.node, ())), None)
                for t in np.linspace(0.1, 0.9, max(2, int(np.hypot(*(B - A)) / 1.0))):
                    p = A + (B - A) * t
                    gx, gy = int(p[0] // 6), int(p[1] // 6)
                    js = [cells[k] for k in ((gx + a, gy + b) for a in (-1, 0, 1) for b in (-1, 0, 1)) if k in cells]
                    if not js:
                        continue
                    j = np.concatenate(js)
                    dx, dy = p[0] - X[j], p[1] - Y[j]
                    c, s_ = np.cos(H[j]), np.sin(H[j])
                    ok = (np.abs(dx * c + dy * s_) <= 0.55) & (np.abs(-dx * s_ + dy * c) < W[j] - 0.3)
                    if lv is not None:
                        ok &= (L[j] == lv) | (L[j] == -99)
                    for q in np.nonzero(ok)[0]:
                        ln = m.lanes[ids[int(I[j[q]])]]
                        if ln.kind == "connector":
                            continue
                        k_ = int(j[q])
                        # arc position of that sample along its lane
                        s0 = k_ - int(np.searchsorted(I, I[k_]))
                        if 12.0 < s0 < ln.length - 12.0:
                            bad = True
                            break
                    if bad:
                        break
            if bad:
                dropped += 1
                for na, lst in list(m.ped_graph.items()):
                    m.ped_graph[na] = [q for q in lst if not (q[1]["type"] == "cross" and q[1]["cw"] is cw)]
                continue
            kept.append(cw)
            for k in keys:
                grid[k].append(cw)
        m.crosswalks = kept
        # kerb points standing on a lane (narrow wedges between legs): nobody waits there
        nk = 0
        for nid in list(m.ped_nodes):
            x, y = m.ped_nodes[nid]
            if self._on_road(m, x, y, lvl_of.get(nid), margin=-0.3):
                for v, info in list(m.ped_graph.get(nid, [])):
                    if info["type"] == "cross":
                        m.crosswalks = [c for c in m.crosswalks if c is not info["cw"]]
                    info["_dropped"] = True
                    m.ped_graph[v] = [q for q in m.ped_graph.get(v, []) if q[1] is not info]
                    if info["type"] == "walk":
                        self._no_side.add(info["_side"]) if hasattr(self, "_no_side") else None
                m.ped_graph[nid] = []
                nk += 1
        # sidewalks / corner walks on a lane
        self._no_side = getattr(self, "_no_side", set())
        nw = nc = 0
        for info, refs in getattr(self, "_walk_infos", ()):
            if info.get("_dropped"):
                continue
            lv = info.get("_lvl", lvl_of.get(info["edge"][0]))
            pts = samples(info["path"], skip=2.5 if info["type"] == "walk" else 0.8)
            if not pts and len(info["path"]) >= 2:  # very short corner: test its middle
                a_, b_ = np.asarray(info["path"][0][:2]), np.asarray(info["path"][-1][:2])
                pts = [tuple((a_ + b_) / 2)]
            hits = int(self._on_road_pts(m, pts, lv).sum())
            if hits and (info["type"] != "walk" or hits >= max(2, 0.05 * len(pts))):
                drop_link(info)
                info["_dropped"] = True
                if info["type"] == "walk":
                    self._no_side.add(info["_side"])
                    nw += 1
                else:
                    nc += 1
        self._ped_live(m)
        self.stats_ped_clean = {"crossings": dropped, "sidewalks": nw, "corners": nc, "kerb_points": nk}

    def _side_on_road(self, m: RoadMap, e, cp, dm):
        """Would a sidewalk at offset dm along this road piece mostly lie on other lanes?"""
        mid = _offset(cp, dm)
        sm = mid[2:-2:2] if len(mid) > 6 else mid
        return int(self._on_road_pts(m, sm, e.level).sum()) >= max(2, 0.05 * len(sm))

    @staticmethod
    def _drop_walk(m: RoadMap, info):
        u, v = info["edge"]
        m.ped_graph[u] = [q for q in m.ped_graph.get(u, []) if q[1] is not info]
        m.ped_graph[v] = [q for q in m.ped_graph.get(v, []) if q[1] is not info]
        info["_dropped"] = True

    @staticmethod
    def _ped_live(m: RoadMap):
        """After links were dropped: no empty kerb points, mid-block crossings only towards a sidewalk
        that is still there."""
        for k in [k for k, v in m.ped_graph.items() if not v]:
            del m.ped_graph[k]
        for k in [k for k in m.ped_nodes if k not in m.ped_graph]:
            del m.ped_nodes[k]
        live = {tuple(i["edge"]) for lst in m.ped_graph.values() for _, i in lst if i["type"] == "walk"}
        for lst in m.ped_graph.values():
            for _, i in lst:
                if i["type"] == "walk" and i.get("opp") is not None and tuple(i["opp"]) not in live:
                    i["opp"] = None
        m.ped_road_edges = [(a, b) for a, b in m.ped_road_edges if tuple(a) in live and tuple(b) in live]

    @staticmethod
    def _kerb_path(L, N, pa, pb):
        """Walk from leg L's left kerb point to leg N's right kerb point through a mid-block taper,
        following the road centreline (L back to the node, then out along N) at kerb distance."""
        def part(leg, inward):
            e, end = leg["edge"], leg["end"]
            t = (e.trim_a - (CW_HALF + 0.3)) if end == 0 else (e.trim_b + (CW_HALF + 0.3))
            t = min(max(t, 0.0), e.length)
            node = 0.0 if end == 0 else e.length
            n = max(2, int(abs(node - t) / 2.0) + 1)
            ss = np.linspace(t, node, n) if inward else np.linspace(node, t, n)
            xy = np.stack([np.interp(ss, e.s, e.pts[:, 0]), np.interp(ss, e.s, e.pts[:, 1])], 1)
            return xy, [(e, float(q)) for q in ss]
        P1, R1 = part(L, True)
        P2, R2 = part(N, False)
        P = np.vstack([P1, P2[1:]])
        R = R1 + R2[1:]
        if len(P) < 3:
            return [pa, pb], [None, None]
        f = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        f = f / max(f[-1], 1e-6)
        d = (L["lh"] + 0.8) * (1 - f) + (N["rh"] + 0.8) * f  # right of travel
        Q = offset_points(P, _headings(P), d)
        return [pa] + [q for q in Q[1:-1]] + [pb], [None] + R[1:-1] + [None]

    def _sidewalks(self, m: RoadMap, clusters):
        """Sidewalk edges along roads joining two signalised junctions (for walking + jaywalking)."""
        legs = getattr(self, "_legs", {})
        at = defaultdict(dict)  # edge id -> {end: (right corner, left corner)} relative to outward dir
        for ls in legs.values():
            for e, end, na, nb in ls:
                at[e.id][end] = (na, nb)
        edge_of = {}
        for ls in legs.values():
            for e, end, na, nb in ls:
                edge_of[e.id] = e
        self._walk_infos = getattr(self, "_walk_infos", [])
        for eid, d in at.items():
            if 0 not in d or 1 not in d:
                continue
            ed = edge_of[eid]
            a0, b0 = d[0]  # at the start: outward = forward; a = right side, b = left side
            a1, b1 = d[1]  # at the end: outward = backward; a = right of backward = left of forward
            e1 = (a0, b1)  # right side of the forward direction
            e2 = (b0, a1)  # left side
            lh, rh = ed.half_widths()
            arc = ed.trim_a + _arc(ed.cpts)
            for e, opp, off in ((e1, e2, rh + 0.3 + SIDEWALK_W / 2), (e2, e1, -(lh + 0.3 + SIDEWALK_W / 2))):
                # walk the actual sidewalk (it curves with the road and climbs with it onto bridges), not
                # a straight line from corner to corner across the road / through the air
                op, ix = _offset(ed.cpts, off, idx=True)
                path = [list(m.ped_nodes[e[0]])] + [[float(q[0]), float(q[1])] for q in op] + [list(m.ped_nodes[e[1]])]
                refs = [None] + [(ed, float(arc[i])) for i in ix] + [None]
                info = {"type": "walk", "edge": e, "opp": opp, "path": path,
                        "_side": (ed.id, 1 if off > 0 else -1), "_lvl": ed.level}
                self._walk_infos.append((info, refs))
                m.ped_graph.setdefault(e[0], []).append((e[1], info))
                m.ped_graph.setdefault(e[1], []).append((e[0], info))
            m.ped_road_edges.append((e1, e2))

    # ---------------------------------------------------------------- destinations
    def _destinations(self, m: RoadMap, clusters):
        lanes = m.lanes
        cands = [lanes[l] for l in sorted(self.scc) if lanes[l].kind == "drive" and lanes[l].right is None
                 and lanes[l].length >= 30.0]
        if not cands:
            return
        P, owner, S = [], [], []
        for i, ln in enumerate(cands):
            s = np.arange(10.0, ln.length - 12.0 + 1e-6, 4.0)
            if len(s) == 0:
                s = np.array([ln.length / 2])
            x, y, _ = ln.poly.at(s)
            P.append(np.stack([x, y], 1))
            owner.append(np.full(len(s), i))
            S.append(s)
        P, owner, S = np.concatenate(P), np.concatenate(owner), np.concatenate(S)
        margin = 60.0
        places = []
        seen = set()
        for name, kind, refs in self.pois:
            pts = [self.nodes[r] for r in refs if r in self.nodes]
            if not pts or name.lower() in seen:
                continue
            lat = sum(p[0] for p in pts) / len(pts)
            lon = sum(p[1] for p in pts) / len(pts)
            x, y = self.proj(lat, lon)
            if abs(x) > self.hx - margin or abs(y) > self.hy - margin:
                continue
            seen.add(name.lower())
            rank = 0 if kind.startswith(("tourism", "historic", "leisure")) else (
                1 if kind.split("=")[1] in ("hospital", "library", "university", "college", "school", "townhall",
                                            "theatre", "cinema", "museum", "courthouse", "place_of_worship",
                                            "marketplace", "arts_centre", "post_office", "police", "fire_station")
                else 2)
            places.append((rank, name, x, y))
        places.sort(key=lambda p: (p[0], p[1]))
        chosen = []  # (name, x, y)
        for nm, la, lo in self.loc.get("places", ()):  # curated landmarks first
            x, y = self.proj(la, lo)
            if abs(x) < self.hx - margin and abs(y) < self.hy - margin:
                chosen.append((nm, x, y))
        # farthest-point sampling (starting from the best-ranked place) for spread-out destinations
        pool = places[:]
        while pool and len(chosen) < max(8, len(self.loc.get("places", ()))):
            if len(chosen) >= 8:
                break
            if not chosen:
                pick = pool[0]
            else:
                best, pick = -1.0, None
                for p in pool:
                    dmin = min(math.hypot(p[2] - q[1], p[3] - q[2]) for q in chosen)
                    score = dmin - 120.0 * p[0]
                    if score > best:
                        best, pick = score, p
                if min(math.hypot(pick[2] - q[1], pick[3] - q[2]) for q in chosen) < 150.0:
                    break
            pool.remove(pick)
            chosen.append((pick[1], pick[2], pick[3]))
        used_ids = set()

        def add(name, x, y, max_d=120.0, cross=None):
            d2 = (P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2
            i = int(np.argmin(d2))
            if d2[i] > max_d * max_d:
                return False
            ln = cands[owner[i]]
            if cross is not None:  # street corner: "<street the stop is on> at <cross street>"
                other = next((n for n in cross if n != ln.road), None)
                label = f"{ln.road} at {other}" if other else ln.road
            else:
                label = f"{name} ({ln.road})"
            did = "d_" + _slug(name if cross is None else label)
            while did in used_ids:
                did += "_"
            used_ids.add(did)
            m.destinations.append(Destination(did, label, ln.id, float(S[i])))
            return True

        for name, x, y in chosen:
            add(name, x, y)
        # fallback: named street corners spread over the map
        if len(m.destinations) < 6:
            corners = []
            for c in clusters.values():
                if c.kind != "junction" or not c.ins or abs(c.c[0]) > self.hx - margin or abs(c.c[1]) > self.hy - margin:
                    continue
                names = []
                for e, _ in c.ends:
                    generic = e.name == e.hw.replace("_", " ").title()
                    if e.name not in names and not generic:
                        names.append(e.name)
                if len(names) >= 2:
                    corners.append((f"{names[0]} & {names[1]}", float(c.c[0]), float(c.c[1]), tuple(names)))
            corners.sort()
            have = [(d.lane, d.s) for d in m.destinations]
            pts_have = [tuple(lanes[l].poly.at(s)[:2]) for l, s in have]
            while corners and len(m.destinations) < 8:
                best, pick = -1.0, None
                for p in corners:
                    dmin = min((math.hypot(p[1] - q[0], p[2] - q[1]) for q in pts_have), default=1e9)
                    if dmin > best:
                        best, pick = dmin, p
                corners.remove(pick)
                if pts_have and best < 150.0:
                    break
                # put the stop on a lane leaving the corner, a little way down the block
                ang = 0.9 + 2.4 * len(m.destinations)  # deterministic (seed-independent) offset
                if add(pick[0], pick[1] + 35.0 * math.cos(ang), pick[2] + 35.0 * math.sin(ang), cross=pick[3]):
                    d = m.destinations[-1]
                    pts_have.append(tuple(lanes[d.lane].poly.at(d.s)[:2]))

        self._freeway_destinations(m, cands, P, owner, S, used_ids)

    def _freeway_destinations(self, m, cands, P, owner, S, used_ids):
        """Trip ends out on the interstates, so tours use the on/off-ramps and the freeway itself:
        per freeway (by name), the point of its rightmost lane farthest from the centre, 150 m inside the map."""
        n = int(self.loc.get("freeway_dests", 0) or 0)
        if not n:
            return
        fw = np.array([cands[o].speed_limit >= 49 * MPH and "link" not in cands[o].road.lower() for o in owner])
        inside = (np.abs(P[:, 0]) < self.hx - 150.0) & (np.abs(P[:, 1]) < self.hy - 150.0)
        roads = sorted({cands[o].road for o, f in zip(owner, fw) if f})
        picked = []
        for road in roads:
            sel = np.nonzero(fw & inside & np.array([cands[o].road == road for o in owner]))[0]
            if not len(sel):
                continue
            r2 = P[sel, 0] ** 2 + P[sel, 1] ** 2
            i = int(sel[int(np.argmax(r2))])
            if any(math.hypot(P[i, 0] - q[0], P[i, 1] - q[1]) < 500.0 for q in picked):
                continue
            picked.append((P[i, 0], P[i, 1]))
            ln = cands[owner[i]]
            did = "d_exit_fw_" + _slug(road)
            while did in used_ids:
                did += "_"
            used_ids.add(did)
            ang = math.degrees(math.atan2(P[i, 1], P[i, 0])) % 360
            side = ["east", "northeast", "north", "northwest", "west", "southwest", "south", "southeast"][int((ang + 22.5) // 45) % 8]
            m.destinations.append(Destination(did, f"{road} ({side} side, freeway)", ln.id, float(S[i])))
            if len(picked) >= n:
                break

    # ---------------------------------------------------------------- render
    def _ekey(self, e, end):
        n = e.a if end == 0 else e.b
        c = self.cl_of.get(n)
        return ("c", c.id) if c is not None else ("n", n)

    @staticmethod
    def _ez(e, s):
        """Rendered height along an edge's full centreline at arc lengths s."""
        s = np.asarray(s, float)
        if e.zp is None:
            return np.zeros(s.shape)
        base, za, zb, g, L, fa, fb = e.zp
        # flat across each intersection's footprint (fa / fb = where the lanes start): every lane and every
        # turn path through it is at its height, so overlapping turn paths agree
        z = np.maximum(base, np.maximum(za - g * np.maximum(s - fa, 0.0), zb - g * np.maximum(L - s - fb, 0.0)))
        if e.zfix is not None:
            z = z + np.interp(s, e.zfix[0], e.zfix[1])
        return z

    # ---------------------------------------------------------------- buildings
    def _buildings(self, m: RoadMap):
        """Real building footprints (OSM, <extract>_buildings.json) with heights, for the 3D view. Each is
        [height, x0, y0, x1, y1, ...]. A footprint that touches a road, sidewalk or turn path (our roads are
        drawn at standard lane widths, a little wider than some real streets) is pulled in towards its
        centre until it clears, or left out; nothing is ever built on or over a road."""
        import json
        path = _beside(self.loc, "_buildings.json")
        if not path.exists() or os.environ.get("FSD_NO_BUILDINGS"):
            return
        try:
            els = json.loads(path.read_text()).get("elements", [])
        except (OSError, ValueError):
            return
        # where pavement is: every road / junction / sidewalk surface, rasterised at 1 m
        x0, y0 = -self.hx - 40.0, -self.hy - 40.0
        W, H = int(2 * (self.hx + 40.0)) + 2, int(2 * (self.hy + 40.0)) + 2
        occ = np.zeros((H, W), bool)

        def paint(P):
            P = np.asarray(P, float)[:, :2]
            j0, j1 = int(max(math.floor(P[:, 1].min() - y0), 0)), int(min(math.ceil(P[:, 1].max() - y0), H - 1))
            px, py = P[:, 0], P[:, 1]
            qx, qy = np.roll(px, 1), np.roll(py, 1)
            for j in range(j0, j1 + 1):
                y = y0 + j + 0.5
                msk = (py > y) != (qy > y)
                if not msk.any():
                    continue
                xs = np.sort(px[msk] + (y - py[msk]) * (qx[msk] - px[msk]) / (qy[msk] - py[msk]))
                for a_, b_ in zip(xs[0::2], xs[1::2]):
                    i0, i1 = int(max(math.floor(a_ - x0), 0)), int(min(math.ceil(b_ - x0), W - 1))
                    if i0 <= i1:
                        occ[j, i0:i1 + 1] = True
        for sf in m.render.get("surfaces", []):
            if sf.get("kind") == "grass" or not sf.get("poly") or len(sf["poly"]) < 3:
                continue
            sp = sf.get("split")
            P = np.asarray(sf["poly"], float)
            if sp is not None and 2 <= sp <= len(P) - 2 and len(P) > 8:
                # a ribbon (left edge, then right edge reversed; it may fold over itself): mark a lattice of
                # points 0.6 m apart across and along it, which touches every 1 m cell it covers
                A, B = P[:sp, :2], P[sp:, :2][::-1]
                n_ = min(len(A), len(B))
                A = A[np.linspace(0, len(A) - 1, n_).round().astype(int)]
                B = B[np.linspace(0, len(B) - 1, n_).round().astype(int)]
                seg = np.maximum(np.hypot(*np.diff(A, axis=0).T), np.hypot(*np.diff(B, axis=0).T))
                ns = np.maximum(np.ceil(seg / 0.6).astype(int), 1)
                k = np.repeat(np.arange(len(ns)), ns)
                t = np.concatenate([k + (np.arange(len(k)) - (np.cumsum(ns) - ns)[k]) / ns[k], [n_ - 1.0]])
                i = np.minimum(t.astype(int), n_ - 2)
                f = (t - i)[:, None]
                A2, B2 = A[i] + (A[i + 1] - A[i]) * f, B[i] + (B[i + 1] - B[i]) * f
                d = B2 - A2
                tt = np.linspace(0.0, 1.0, int(math.ceil(float(np.hypot(d[:, 0], d[:, 1]).max()) / 0.6)) + 2)
                X = (A2[:, 0, None] + d[:, 0, None] * tt[None, :]).ravel()
                Y = (A2[:, 1, None] + d[:, 1, None] * tt[None, :]).ravel()
                ii, jj = np.floor(X - x0).astype(int), np.floor(Y - y0).astype(int)
                ok = (ii >= 0) & (ii < W) & (jj >= 0) & (jj < H)
                occ[jj[ok], ii[ok]] = True
            else:
                paint(P)
        # 2 m clearance all round
        pad = occ.copy()
        for _ in range(2):
            q = pad.copy()
            q[1:, :] |= pad[:-1, :]
            q[:-1, :] |= pad[1:, :]
            q[:, 1:] |= pad[:, :-1]
            q[:, :-1] |= pad[:, 1:]
            pad = q

        def hits(P):
            """Does the footprint (edges every 1 m + interior grid) touch padded pavement?"""
            P = np.asarray(P, float)
            d = np.roll(P, -1, axis=0) - P
            n_ = np.maximum(np.hypot(d[:, 0], d[:, 1]).astype(int) + 1, 2)
            k = np.repeat(np.arange(len(P)), n_)
            t = (np.arange(len(k)) - (np.cumsum(n_) - n_)[k]) / (n_[k] - 1)
            xs, ys = P[k, 0] + d[k, 0] * t, P[k, 1] + d[k, 1] * t
            ii, jj = (xs - x0).astype(int), (ys - y0).astype(int)
            ok = (ii >= 0) & (ii < W) & (jj >= 0) & (jj < H)
            if pad[jj[ok], ii[ok]].any():
                return True
            bx0, by0 = P.min(0)
            bx1, by1 = P.max(0)
            i0, i1 = int(max(bx0 - x0, 0)), int(min(bx1 - x0, W - 1))
            j0, j1 = int(max(by0 - y0, 0)), int(min(by1 - y0, H - 1))
            if i1 < i0 or j1 < j0:
                return False
            sub = pad[j0:j1 + 1, i0:i1 + 1]
            if not sub.any():
                return False
            jj, ii = np.nonzero(sub)
            xs, ys = x0 + i0 + ii + 0.5, y0 + j0 + jj + 0.5
            px, py = P[:, 0], P[:, 1]
            qx, qy = np.roll(px, 1), np.roll(py, 1)
            dy = np.where(qy == py, 1e-12, qy - py)
            xs, ys = xs[::3], ys[::3]
            for c0 in range(0, len(xs), 4000):
                x, y = xs[c0:c0 + 4000, None], ys[c0:c0 + 4000, None]
                cr = ((py[None] > y) != (qy[None] > y)) & (x < (qx - px)[None] * (y - py[None]) / dy[None] + px[None])
                if (np.count_nonzero(cr, axis=1) % 2).any():
                    return True
            return False

        def height(tags, area, key):
            for k in ("height", "building:height"):
                v = tags.get(k)
                if v:
                    mt = re.match(r"\s*([0-9.]+)", str(v))
                    if mt:
                        try:
                            hgt = float(mt.group(1))
                            if "ft" in str(v) or "'" in str(v):
                                hgt *= 0.3048
                            if 2.0 <= hgt <= 400.0:
                                return hgt
                        except ValueError:
                            pass
            lv = tags.get("building:levels")
            if lv:
                try:
                    return min(max(float(str(lv).split(";")[0]) * 3.4 + 1.0, 3.0), 300.0)
                except ValueError:
                    pass
            kind = str(tags.get("building", "yes"))
            j = (key * 2654435761) % 1000 / 1000.0  # steady per-building variety
            if kind in ("garage", "garages", "shed", "carport", "roof", "hut", "service"):
                return 3.0 + j
            if kind in ("house", "detached", "residential", "semidetached_house", "terrace", "bungalow"):
                return 5.5 + 3.0 * j
            if kind in ("apartments", "hotel", "dormitory"):
                return 12.0 + 14.0 * j
            if kind in ("office", "commercial", "retail", "industrial", "warehouse", "hospital", "university",
                        "school", "parking", "civic", "public", "church", "stadium"):
                return 8.0 + 10.0 * j + (6.0 if area > 2500 else 0.0)
            return (4.5 + 3.5 * j) if area < 400 else (7.0 + 8.0 * j)

        rings = []
        for el in els:
            tags = el.get("tags", {}) or {}
            if tags.get("building") in (None, "no") or tags.get("location") == "underground":
                continue
            if el.get("type") == "way" and el.get("geometry"):
                rings.append((el["id"], tags, el["geometry"]))
            elif el.get("type") == "relation":
                for mb in el.get("members", []):
                    g = mb.get("geometry")
                    if mb.get("role") == "outer" and g and len(g) >= 4 and g[0] == g[-1]:
                        rings.append((el["id"] * 31 + mb.get("ref", 0), tags, g))
        out, dropped, shrunk = [], 0, 0
        for key, tags, geom in rings:
            P = np.array([self.proj(q["lat"], q["lon"]) for q in geom], float)
            if len(P) >= 2 and np.allclose(P[0], P[-1]):
                P = P[:-1]
            if len(P) < 3 or np.abs(P[:, 0]).max() > self.hx + 20 or np.abs(P[:, 1]).max() > self.hy + 20:
                continue
            keep = np.ones(len(P), bool)  # drop near-collinear / duplicate corners
            for i in range(len(P)):
                a_, b_, c_ = P[i - 1], P[i], P[(i + 1) % len(P)]
                v1, v2 = b_ - a_, c_ - b_
                if abs(float(v1[0] * v2[1] - v1[1] * v2[0])) < 0.15 * max(float(np.hypot(*(c_ - a_))), 1e-6):
                    keep[i] = False
            if keep.sum() >= 3:
                P = P[keep]
            area = 0.5 * abs(float(np.dot(P[:, 0], np.roll(P[:, 1], 1)) - np.dot(P[:, 1], np.roll(P[:, 0], 1))))
            if area < 20.0:
                continue
            c0 = P.mean(axis=0)
            ok = False
            for f in (1.0, 0.93, 0.86, 0.78, 0.7):
                Q = c0 + (P - c0) * f
                if not hits(Q):
                    ok = True
                    if f < 1.0:
                        shrunk += 1
                    break
            if not ok:
                dropped += 1
                continue
            hgt = height(tags, area * f * f, int(key))
            out.append([round(hgt, 1)] + [round(float(v), 1) for v in Q.reshape(-1)])
        m.render["buildings"] = out
        self.stats_buildings = {"kept": len(out), "pulled_in": shrunk, "left_out": dropped}

    def _alongside(self, edges, grade):
        """Roads whose pavements touch side by side (a loop ramp beside the freeway before it merges, the
        two carriageways of a road, a slip lane) share one height where they touch: the smaller road
        takes the bigger one's height there and blends back to its own over 40 m. Without this the
        higher one is drawn as a slab over the other's lanes."""
        BLEND = 40.0
        fw = ("motorway", "trunk")
        dz_max = 1.2 if getattr(self, "_G", None) is not None else 4.0

        def rank(e):
            return (e.hw.startswith(fw) and not e.hw.endswith("_link"), e.nf + e.nb, not e.hw.endswith("_link"), e.id)
        ends = {}
        for e in edges:
            ends[e.id] = {self.cl_of.get(e.a), self.cl_of.get(e.b)} - {None}
        X, Y, Sx, I = [], [], [], []
        for k, e in enumerate(edges):
            ss = np.arange(0.0, e.length + 0.1, 3.0)
            X.append(np.interp(ss, e.s, e.pts[:, 0])), Y.append(np.interp(ss, e.s, e.pts[:, 1]))
            Sx.append(ss), I.append(np.full(len(ss), k))
        X, Y, Sx, I = (np.concatenate(q) for q in (X, Y, Sx, I))
        cells = defaultdict(list)
        for j, key in enumerate(zip((X // 12).astype(int), (Y // 12).astype(int))):
            cells[key].append(j)
        cells = {k: np.asarray(v) for k, v in cells.items()}
        half = [max(e.half_widths()) for e in edges]
        hv_of = [_headings(e.pts) for e in edges]
        order = sorted(range(len(edges)), key=lambda k: rank(edges[k]), reverse=True)
        rk = {k: rank(edges[k]) for k in range(len(edges))}
        changed = 0
        for k in order:
            e = edges[k]
            S = np.arange(0.0, e.length + 2.0, 2.0)
            S[-1] = min(S[-1], e.length)
            Xs, Ys = np.interp(S, e.s, e.pts[:, 0]), np.interp(S, e.s, e.pts[:, 1])
            hs = np.interp(S, e.s, hv_of[k])
            prof = self._ez(e, S)
            D = np.zeros(len(S))
            hit = np.zeros(len(S), bool)
            for i in range(len(S)):
                gx, gy = int(Xs[i] // 12), int(Ys[i] // 12)
                js = [cells[q] for q in ((gx + a, gy + b) for a in (-1, 0, 1) for b in (-1, 0, 1)) if q in cells]
                if not js:
                    continue
                j = np.concatenate(js)
                j = j[I[j] != k]
                if not len(j):
                    continue
                d = np.hypot(X[j] - Xs[i], Y[j] - Ys[i])
                best = None
                for q in np.nonzero(d < half[k] + 12.0)[0]:
                    o_k = int(I[j[q]])
                    if rk[o_k] <= rk[k]:
                        continue
                    o = edges[o_k]
                    if o.level != e.level:
                        continue
                    if not (ends[o.id] & ends[e.id]) and not (e.hw.startswith(fw) and o.hw.startswith(fw)):
                        continue
                    so = float(Sx[j[q]])
                    ho = float(np.interp(so, o.s, hv_of[o_k]))
                    if abs(math.cos(ho - hs[i])) < 0.75:
                        continue  # crossing, not running alongside
                    if d[q] > half[k] + half[o_k] + 0.8:
                        continue
                    zo = float(self._ez(o, so))
                    dz = zo - prof[i]
                    if 0.25 < abs(dz) < dz_max and (best is None or d[q] < best[0]):
                        best = (float(d[q]), dz)
                if best is not None:
                    D[i], hit[i] = best[1], True
            if not hit.any():
                continue
            # fade each touching stretch back to the road's own height over BLEND either side
            F = np.zeros(len(S))
            for i in np.nonzero(hit)[0]:
                f = D[i] * np.clip(1.0 - np.abs(S - S[i]) / BLEND, 0.0, 1.0)
                F = np.where(np.abs(f) > np.abs(F), f, F)
            F[hit] = D[hit]
            if len(F) >= 5:  # no 2 m steps from one neighbour sample to the next
                Fp = np.concatenate([[F[0]] * 2, F, [F[-1]] * 2])
                F = np.convolve(Fp, np.ones(5) / 5.0, mode="valid")
            if e.zp is None:
                e.zp = (0.0, 0.0, 0.0, grade(e), e.length, 0.0, 0.0)
            if e.zfix is not None:
                F = F + np.interp(S, e.zfix[0], e.zfix[1])
            e.zfix = (S, F)
            changed += 1
        self.stats_alongside = changed

    def _terrain_grid(self, m: RoadMap):
        """The ground as a height grid for the 3D view: the real terrain, shaped to pass just under every
        road, junction and sidewalk that stands on the ground (a cut where the road is lower, a bank where
        it is higher), and left alone under bridges and viaducts. Also puts bridge supports, deck edges
        and buildings on that ground."""
        G = getattr(self, "_G", None)
        if G is None:
            return
        step = 10.0
        x0, y0 = -self.hx - 60.0, -self.hy - 60.0
        nx, ny = int((2 * self.hx + 120.0) / step) + 2, int((2 * self.hy + 120.0) / step) + 2
        gx, gy = x0 + np.arange(nx) * step, y0 + np.arange(ny) * step
        T = G(*np.meshgrid(gx, gy))
        SX, SY, SZ = [], [], []
        for sf in m.render.get("surfaces", []):
            z = sf.get("z")
            if z is None or sf.get("st") or sf.get("kind") == "grass" or len(sf.get("poly") or ()) < 3:
                continue
            P, Z = np.asarray(sf["poly"], float)[:, :2], np.asarray(z, float)
            if float((Z - G(P[:, 0], P[:, 1])).min()) > 3.5:
                sf["st"] = 1  # all of it stands well clear of the ground (turn paths between two spans, an
                continue      # untagged bridge): it is carried, the ground stays where it is
            sp = sf.get("split")
            if sp is not None and 2 <= sp <= len(P) - 2:
                A, B, ZA, ZB = P[:sp], P[sp:][::-1], Z[:sp], Z[sp:][::-1]
                n_ = min(len(A), len(B))
                ia = np.linspace(0, len(A) - 1, n_).round().astype(int)
                ib = np.linspace(0, len(B) - 1, n_).round().astype(int)
                A, B, ZA, ZB = A[ia], B[ib], ZA[ia], ZB[ib]
                seg = np.maximum(np.hypot(*np.diff(A, axis=0).T), np.hypot(*np.diff(B, axis=0).T))
                ns = np.maximum(np.ceil(seg / 4.0).astype(int), 1)
                k = np.repeat(np.arange(len(ns)), ns)
                t = np.concatenate([k + (np.arange(len(k)) - (np.cumsum(ns) - ns)[k]) / ns[k], [n_ - 1.0]])
                i = np.minimum(t.astype(int), n_ - 2)
                f = t - i
                A2, B2 = A[i] + (A[i + 1] - A[i]) * f[:, None], B[i] + (B[i + 1] - B[i]) * f[:, None]
                ZA2, ZB2 = ZA[i] + (ZA[i + 1] - ZA[i]) * f, ZB[i] + (ZB[i + 1] - ZB[i]) * f
                d = B2 - A2
                tt = np.linspace(-0.12, 1.12, int(math.ceil(float(np.hypot(d[:, 0], d[:, 1]).max()) / 3.5)) + 3)
                SX.append((A2[:, 0, None] + d[:, 0, None] * tt[None, :]).ravel())
                SY.append((A2[:, 1, None] + d[:, 1, None] * tt[None, :]).ravel())
                SZ.append((ZA2[:, None] + (ZB2 - ZA2)[:, None] * np.clip(tt, 0.0, 1.0)[None, :]).ravel())
            else:  # a junction patch: its corners, edge midpoints and a fan towards the middle
                c0, zc = P.mean(0), float(Z.mean())
                for w_ in (1.0, 0.66, 0.33, 0.0):
                    Q = c0 + (P - c0) * w_
                    SX.append(Q[:, 0]), SY.append(Q[:, 1]), SZ.append(zc + (Z - zc) * w_)
                    M = (Q + np.roll(Q, -1, axis=0)) / 2
                    SX.append(M[:, 0]), SY.append(M[:, 1]), SZ.append((zc + (Z - zc) * w_ + zc + (np.roll(Z, -1) - zc) * w_) / 2)
        if SX:
            sx, sy, sz = np.concatenate(SX), np.concatenate(SY), np.concatenate(SZ)
            fx, fy = (sx - x0) / step, (sy - y0) / step
            ok = (fx >= 0) & (fx < nx - 1) & (fy >= 0) & (fy < ny - 1)
            sx, sy, sz, fx, fy = sx[ok], sy[ok], sz[ok], fx[ok], fy[ok]
            i, j = fx.astype(int), fy.astype(int)
            u, v = fx - i, fy - j
            corners = ((j, i, (1 - u) * (1 - v)), (j, i + 1, u * (1 - v)), (j + 1, i, (1 - u) * v), (j + 1, i + 1, u * v))
            flat_i = [jj * nx + ii for jj, ii, _ in corners]
            num = sum(np.bincount(fi, weights=w_ * (sz - 0.3), minlength=ny * nx)
                      for fi, (_, _, w_) in zip(flat_i, corners)).reshape(ny, nx)
            den = sum(np.bincount(fi, weights=w_, minlength=ny * nx)
                      for fi, (_, _, w_) in zip(flat_i, corners)).reshape(ny, nx)
            al = np.clip(den / 1.5, 0.0, 1.0)
            T = T * (1 - al) + np.where(den > 0, num / np.maximum(den, 1e-9), 0.0) * al
            for _ in range(4):  # never above the pavement: push down wherever the ground would show through
                tb = sum(T[jj, ii] * w_ for jj, ii, w_ in corners)
                over = np.maximum(tb - (sz - 0.12), 0.0)
                if float(over.max()) < 0.01:
                    break
                hit = over > 0.0
                push = np.zeros(ny * nx)
                for fi, (_, _, w_) in zip(flat_i, corners):
                    sel = hit & (w_ > 0.15)
                    if sel.any():
                        o_ = np.argsort(fi[sel], kind="stable")
                        k_, v_ = fi[sel][o_], over[sel][o_]
                        st_ = np.flatnonzero(np.concatenate([[True], k_[1:] != k_[:-1]]))
                        push[k_[st_]] = np.maximum(push[k_[st_]], np.maximum.reduceat(v_, st_))
                T = T - push.reshape(ny, nx)
        m.render["terrain"] = {"x0": x0, "y0": y0, "step": step, "nx": nx, "ny": ny,
                               "z": np.round(T, 2).ravel().tolist()}

        def ground(x, y):
            fx = np.clip((np.asarray(x, float) - x0) / step, 0.0, nx - 1.001)
            fy = np.clip((np.asarray(y, float) - y0) / step, 0.0, ny - 1.001)
            i, j = fx.astype(int), fy.astype(int)
            u, v = fx - i, fy - j
            return T[j, i] * (1 - u) * (1 - v) + T[j, i + 1] * u * (1 - v) + T[j + 1, i] * (1 - u) * v + T[j + 1, i + 1] * u * v

        self._ground = ground
        self._carried_edges(m, ground)
        for dk in m.render.get("decks", []):
            Pd = np.asarray(dk["pts"], float)
            dk["g"] = np.round(ground(Pd[:, 0], Pd[:, 1]), 2).tolist()
        for pr in m.render.get("piers", []):
            if len(pr) == 5:
                pr.append(round(float(ground(pr[0], pr[1])) - 0.4, 2))
        bz = []
        for b in m.render.get("buildings", []):
            Pb = np.asarray(b[1:], float).reshape(-1, 2)
            bz.append(round(float(ground(Pb[:, 0], Pb[:, 1]).min()), 2))
        if bz:
            m.render["building_z"] = bz

    def _carried_edges(self, m: RoadMap, ground):
        """Every piece of pavement the ground does not reach is a structure and gets a solid edge (deck
        depth, parapet) wherever that edge is open: merges and junctions on a viaduct, the turn paths
        between two bridge spans, a stretch the map data did not tag as a bridge. Edges that already have
        one, and edges where more pavement carries on at the same height, are left alone."""
        HIGH, CELL = 1.5, 0.5

        def keyz(X, Y, Z, dz=0):
            return ((np.floor(X / CELL).astype(np.int64) + 40000) * 100003 + np.floor(Y / CELL).astype(np.int64) + 40000) * 256 \
                + (np.round(Z / 0.6).astype(np.int64) + dz)

        cov, sides = [], []
        for sf in m.render.get("surfaces", []):
            z = sf.get("z")
            if z is None or sf.get("kind") == "grass" or len(sf.get("poly") or ()) < 3:
                continue
            P, Z = np.asarray(sf["poly"], float)[:, :2], np.asarray(z, float)
            # a road on a bank is not a structure (the ground comes up to it); only tagged structures, and
            # pavement left a full storey in the air, count
            hi_ = HIGH if sf.get("st") else 4.5
            if float((Z - ground(P[:, 0], P[:, 1])).max()) <= hi_:
                continue
            sp = sf.get("split")
            if sp is not None and 2 <= sp <= len(P) - 2 and sp * 2 == len(P):
                A, B, ZA, ZB = P[:sp], P[sp:][::-1], Z[:sp], Z[sp:][::-1]
                seg = np.maximum(np.hypot(*np.diff(A, axis=0).T), np.hypot(*np.diff(B, axis=0).T))
                ns = np.maximum(np.ceil(seg / 0.4).astype(int), 1)
                k = np.repeat(np.arange(len(ns)), ns)
                t = np.concatenate([k + (np.arange(len(k)) - (np.cumsum(ns) - ns)[k]) / ns[k], [sp - 1.0]])
                i = np.minimum(t.astype(int), sp - 2)
                f = (t - i)[:, None]
                A2, B2 = A[i] + (A[i + 1] - A[i]) * f, B[i] + (B[i + 1] - B[i]) * f
                ZA2, ZB2 = ZA[i] + (ZA[i + 1] - ZA[i]) * f[:, 0], ZB[i] + (ZB[i + 1] - ZB[i]) * f[:, 0]
                d = B2 - A2
                tt = np.linspace(0.0, 1.0, int(math.ceil(float(np.hypot(d[:, 0], d[:, 1]).max()) / 0.4)) + 2)
                cov.append(keyz((A2[:, 0, None] + d[:, 0, None] * tt).ravel(), (A2[:, 1, None] + d[:, 1, None] * tt).ravel(),
                                (ZA2[:, None] + (ZB2 - ZA2)[:, None] * tt).ravel()))
                un = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]
                sides.append((A2[::5], ZA2[::5], -un[::5], hi_))
                sides.append((B2[::5], ZB2[::5], un[::5], hi_))
            else:  # a junction patch (convex): its inside, and its outline
                c0, zc = P.mean(0), float(Z.mean())
                R = np.vstack([P, P[:1]])
                RZ = np.append(Z, Z[0])
                seg = np.hypot(*np.diff(R, axis=0).T)
                ns = np.maximum(np.ceil(seg / 0.4).astype(int), 1)
                k = np.repeat(np.arange(len(ns)), ns)
                f = ((np.arange(len(k)) - (np.cumsum(ns) - ns)[k]) / ns[k])[:, None]
                E, EZ = R[k] + (R[k + 1] - R[k]) * f, RZ[k] + (RZ[k + 1] - RZ[k]) * f[:, 0]
                tt = np.linspace(0.0, 1.0, int(math.ceil(float(np.hypot(*(E - c0).T).max()) / 0.4)) + 2)
                cov.append(keyz((c0[0] + (E[:, 0, None] - c0[0]) * tt).ravel(), (c0[1] + (E[:, 1, None] - c0[1]) * tt).ravel(),
                                (zc + (EZ[:, None] - zc) * tt).ravel()))
                out_ = E - c0
                sides.append((E[::5], EZ[::5], (out_ / np.maximum(np.hypot(out_[:, 0], out_[:, 1]), 1e-6)[:, None])[::5], hi_))
        if not cov:
            return
        cov = np.unique(np.concatenate(cov))

        def within(keys, table):  # (sorted table: one binary search per key)
            if not len(table):
                return np.zeros(len(keys), bool)
            i = np.minimum(np.searchsorted(table, keys), len(table) - 1)
            return table[i] == keys
        have = [np.zeros(0, np.int64)]
        for dk in m.render.get("decks", []):  # edges that already have their wall (2 m apart, +-1 cell)
            Pd, Zd = np.asarray(dk["pts"], float), np.asarray(dk["z"], float)
            if len(Pd) < 2:
                continue
            segd = np.hypot(*np.diff(Pd, axis=0).T)
            sd = np.concatenate([[0.0], np.cumsum(segd)])
            q = np.arange(0.0, sd[-1] + 0.4, 0.4)
            X, Y, Zq = np.interp(q, sd, Pd[:, 0]), np.interp(q, sd, Pd[:, 1]), np.interp(q, sd, Zd)
            for ox in (-CELL, 0.0, CELL):
                for oy in (-CELL, 0.0, CELL):
                    for dz in (-1, 0, 1):
                        have.append(keyz(X + ox, Y + oy, Zq, dz))
        have = np.unique(np.concatenate(have))
        decks = m.render.setdefault("decks", [])
        added = 0
        for E, EZ, U, hi_ in sides:
            if len(E) < 3:
                continue
            up = EZ - ground(E[:, 0], E[:, 1]) > hi_
            more = np.zeros(len(E), bool)  # pavement carries on beyond the edge at this height
            for off in (0.7, 1.3):
                for dz in (-1, 0, 1):
                    more |= within(keyz(E[:, 0] + U[:, 0] * off, E[:, 1] + U[:, 1] * off, EZ, dz), cov)
            done = within(keyz(E[:, 0], E[:, 1], EZ), have)
            openv = up & ~more & ~done
            i = 0
            while i < len(E):
                if not openv[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(E) and openv[j + 1]:
                    j += 1
                if j - i >= 2:  # (samples are 2 m apart)
                    decks.append({"pts": [_r2(q) for q in E[i:j + 1]], "z": np.round(EZ[i:j + 1], 2).tolist()})
                    added += 1
                i = j + 1
        self.stats_terrain["carried_edges"] = added

    def _terrain(self):
        """Real ground heights for this extract (<extract>_terrain.npz from data/download/terrain.py), as a
        function G(x, y) -> metres above the lowest point of the map; None when there is no terrain file."""
        if hasattr(self, "_G"):
            return self._G
        self._G = None
        path = _beside(self.loc, "_terrain.npz")
        if not path.exists() or os.environ.get("FSD_NO_TERRAIN"):
            return None
        try:
            d = np.load(path)
            Z = d["z"].astype(float)
            lon_w, lon_e, lat_n, lat_s = (float(d[k]) for k in ("lon_w", "lon_e", "lat_n", "lat_s"))
        except (OSError, KeyError, ValueError):
            return None
        H, W = Z.shape
        for _ in range(2):  # take the pixel noise out (a tile pixel is ~8 m here)
            Zp = np.pad(Z, 1, mode="edge")
            Z = (Zp[:-2, 1:-1] + Zp[2:, 1:-1] + Zp[1:-1, :-2] + Zp[1:-1, 2:] + 4.0 * Z) / 8.0
        my = lambda lat: np.arcsinh(np.tan(np.radians(lat)))  # noqa: E731  (web-mercator rows)
        yn, ys = my(lat_n), my(lat_s)

        def raw(x, y):
            lon = self.lon0 + np.asarray(x, float) / self.kx
            lat = self.lat0 + np.asarray(y, float) / self.ky
            fx = np.clip((lon - lon_w) / (lon_e - lon_w) * W - 0.5, 0.0, W - 1.001)
            fy = np.clip((yn - my(lat)) / (yn - ys) * H - 0.5, 0.0, H - 1.001)
            i, j = fx.astype(int), fy.astype(int)
            u, v = fx - i, fy - j
            return (Z[j, i] * (1 - u) * (1 - v) + Z[j, i + 1] * u * (1 - v)
                    + Z[j + 1, i] * (1 - u) * v + Z[j + 1, i + 1] * u * v)

        xs, ys_ = np.meshgrid(np.linspace(-self.hx, self.hx, 160), np.linspace(-self.hy, self.hy, 160))
        self.datum = float(raw(xs, ys_).min()) - 1.0  # heights are kept relative to (just under) the lowest ground
        self._G = lambda x, y: raw(x, y) - self.datum
        return self._G

    def _elevate_terrain(self, edges, flat, grade, G, jx=()):
        """Heights from the real ground. A road at grade follows the terrain along its centreline; a junction
        is one plane tilted with the ground; a bridge / viaduct runs straight between the ground heights at
        its two ends; and where that still leaves less than a truck's clearance over a road underneath, the
        upper road is lifted there, the lift fading out along it at a normal road grade. No road ends up
        steeper than a road can be. Returns the node heights."""
        import heapq
        CLEAR = 5.3
        key = self._ekey
        pos, ground = defaultdict(list), set()
        for e in edges:
            for end in (0, 1):
                k = key(e, end)
                pos[k].append(e.pts[0] if end == 0 else e.pts[-1])
                if not e.level:
                    ground.add(k)
        P = {k: np.mean(v, axis=0) for k, v in pos.items()}
        N = {k: float(G(p[0], p[1])) for k, p in P.items()}
        # a bridge end (abutment) stands at the top of the cut or bank it spans, but the height grid has
        # already started down the slope there: take the highest ground along the last 35 m of the road
        # that leads onto the bridge
        struct = {key(e, end) for e in edges if e.level and e.level > 0 for end in (0, 1)}
        for e in edges:
            if e.level:
                continue
            for end in (0, 1):
                k = key(e, end)
                if k in struct:
                    ss = np.linspace(0.0, min(35.0, e.length), 8)
                    ss = ss if end == 0 else e.length - ss
                    N[k] = max(N[k], float(np.max(G(np.interp(ss, e.s, e.pts[:, 0]), np.interp(ss, e.s, e.pts[:, 1])))))
        nbrs = defaultdict(list)
        for e in edges:
            ka, kb = key(e, 0), key(e, 1)
            w = 1.0 / max(e.length, 1.0)
            nbrs[ka].append((kb, w))
            nbrs[kb].append((ka, w))
        free = [k for k in P if k not in ground]
        for _ in range(600):  # nodes in mid-structure: on the straight line between the structure's ends
            worst = 0.0
            for k in free:
                v = sum(N[q] * w for q, w in nbrs[k]) / sum(w for _, w in nbrs[k])
                worst = max(worst, abs(v - N[k]))
                N[k] = v
            if worst < 0.003:
                break

        def reach(e):
            fa, fb = flat[e.id]
            return max(e.length - fa - fb, 4.0)

        # a junction is not a level plateau on a hill: it tilts with the ground (up to 6 %), and every
        # road end and turn path inside it lies on that one plane
        node_dirs = defaultdict(list)
        for e in edges:
            for end in (0, 1):
                a_, b_ = (e.pts[0], e.pts[min(3, len(e.pts) - 1)]) if end == 0 else (e.pts[-1], e.pts[max(len(e.pts) - 4, 0)])
                d_ = np.asarray(b_, float) - np.asarray(a_, float)
                n_ = float(np.hypot(d_[0], d_[1]))
                if n_ > 1e-6:
                    node_dirs[key(e, end)].append((float(d_[0] / n_), float(d_[1] / n_)))
        grad = {}
        for k, p_ in P.items():
            gx = gy = 0.0
            if k in ground and k not in struct:
                gx = float(G(p_[0] + 12.0, p_[1]) - G(p_[0] - 12.0, p_[1])) / 24.0
                gy = float(G(p_[0], p_[1] + 12.0) - G(p_[0], p_[1] - 12.0)) / 24.0
                mag = math.hypot(gx, gy)
                if mag > 0.06:
                    gx, gy = gx * 0.06 / mag, gy * 0.06 / mag
                dirs = node_dirs.get(k, ())
                if dirs and all(abs(dirs[0][0] * d_[1] - dirs[0][1] * d_[0]) < 0.5 for d_ in dirs[1:]):
                    # every road here runs the same way (a merge, a fork, a change of width): the surface
                    # slopes along the road only, level across it, like the lanes that meet here
                    ax = np.sum([d_ if d_[0] * dirs[0][0] + d_[1] * dirs[0][1] >= 0 else (-d_[0], -d_[1])
                                 for d_ in dirs], axis=0)
                    ax = ax / max(float(np.hypot(*ax)), 1e-9)
                    along = gx * ax[0] + gy * ax[1]
                    gx, gy = float(along * ax[0]), float(along * ax[1])
            grad[k] = (gx, gy)
        # where the two ends of a stretch between junctions are further apart in height than a road allows
        # (noise in the height grid beside a cut, two junction planes that disagree), bring them together
        ends_ = {}  # way -> (height its start plane gives it above that node, same at its end, free length)
        for e in edges:
            fa, fb = flat[e.id]
            ka, kb = key(e, 0), key(e, 1)
            if ka == kb:
                continue
            run = e.length - fa - fb
            # where its own stretch begins and ends; a way that is all junction: both planes at its middle
            sa, sb = (fa, e.length - fb) if run > 0.0 else (e.length / 2.0, e.length / 2.0)
            xa, ya = float(np.interp(sa, e.s, e.pts[:, 0])), float(np.interp(sa, e.s, e.pts[:, 1]))
            xb, yb = float(np.interp(sb, e.s, e.pts[:, 0])), float(np.interp(sb, e.s, e.pts[:, 1]))
            ends_[e.id] = (grad[ka][0] * (xa - P[ka][0]) + grad[ka][1] * (ya - P[ka][1]),
                           grad[kb][0] * (xb - P[kb][0]) + grad[kb][1] * (yb - P[kb][1]),
                           max(run, 2.0) if run > 0.0 else -max(e.length, 4.0))

        def room(e, q, extra):
            """How far apart in height the two ends of a way may be."""
            return (grade(e) + extra) * q[2] if q[2] > 0.0 else 0.04 * -q[2]

        for _ in range(150):
            moved = 0
            for e in edges:
                q = ends_.get(e.id)
                if q is None:
                    continue
                ka, kb = key(e, 0), key(e, 1)
                lim = room(e, q, 0.01)
                d = (N[kb] + q[1]) - (N[ka] + q[0])
                if abs(d) > lim + 0.02:
                    adj_ = (abs(d) - lim) / 2.0 * (1 if d > 0 else -1)
                    N[ka] += adj_
                    N[kb] -= adj_
                    moved += 1
            if not moved:
                break

        def settle(H):
            """After lifting: the same limit on every way, raising only (the lower end comes up)."""
            for _ in range(80):
                moved = 0
                for e in edges:
                    q = ends_.get(e.id)
                    if q is None:
                        continue
                    ka, kb = key(e, 0), key(e, 1)
                    lim = room(e, q, 0.05)
                    d = (H[kb] + q[1]) - (H[ka] + q[0])
                    if d > lim + 0.02:
                        H[ka] += d - lim
                        moved += 1
                    elif -d > lim + 0.02:
                        H[kb] += -d - lim
                        moved += 1
                if not moved:
                    break
            return H

        def smooth(z, n):
            n = int(min(n, (len(z) - 1) // 2 * 2 + 1))
            if n < 3:
                return z
            zp = np.pad(z, n // 2, mode="edge")
            return np.convolve(zp, np.ones(n) / n, mode="valid")

        samp = {}
        for e in edges:
            S = np.unique(np.concatenate([np.arange(0.0, e.length, 4.0), [e.length]]))
            X, Y = np.interp(S, e.s, e.pts[:, 0]), np.interp(S, e.s, e.pts[:, 1])
            samp[e.id] = (S, X, Y, None if e.level else G(X, Y))
        # a way tagged as a structure for longer than the structure really is (a long ramp that is a bridge
        # only where it crosses something) still never runs below the ground: the ground along it, smoothed
        # until it is no steeper than a road, is its floor
        sfloor = {}
        for e in edges:
            if e.level and e.level > 0 and e.length > 60.0:
                S, X, Y, _ = samp[e.id]
                zg = G(X, Y)
                gmax = grade(e) + 0.03
                for win in (13, 25, 51, 101, 201):
                    f = smooth(zg, win)
                    if float(np.abs(np.diff(f) / np.maximum(np.diff(S), 1e-6)).max()) <= gmax:
                        break
                sfloor[e.id] = f

        def profiles(H, lift, local):
            prof = {}
            for e in edges:
                L = e.length
                S, X, Y, zt = samp[e.id]
                ka, kb = key(e, 0), key(e, 1)
                pa = H[ka] + grad[ka][0] * (X - P[ka][0]) + grad[ka][1] * (Y - P[ka][1])
                pb = H[kb] + grad[kb][0] * (X - P[kb][0]) + grad[kb][1] * (Y - P[kb][1])
                fa, fb = flat[e.id]
                run = L - fa - fb
                if run <= 0.0:  # the two junctions' footprints meet: slide from one plane to the other
                    t = S / max(L, 1e-6)
                    prof[e.id] = (S, pa * (1 - t) + pb * t)
                    continue
                za, zb = float(np.interp(fa, S, pa)), float(np.interp(L - fb, S, pb))
                t = np.clip((S - fa) / run, 0.0, 1.0)
                lin = np.where(S <= fa, pa, np.where(S >= L - fb, pb, za + (zb - za) * t))
                inc = lift[ka] * (1 - t) + lift[kb] * t  # how much of the node lifts the profile carries
                if zt is None or run < 8.0:
                    Z = lin
                    f = sfloor.get(e.id)
                    if f is not None:
                        Z = np.maximum(Z, f - max(float(f[0]) - za, 0.0) * np.clip(1.0 - S / 90.0, 0.0, 1.0)
                                       - max(float(f[-1]) - zb, 0.0) * np.clip(1.0 - (L - S) / 90.0, 0.0, 1.0))
                else:
                    gmax = grade(e) + 0.03
                    dk = min(run, 90.0)  # the end heights blend into the ground's own shape over this far
                    wa = np.clip(1.0 - (S - fa) / dk, 0.0, 1.0)
                    wb = np.clip(1.0 - (L - fb - S) / dk, 0.0, 1.0)
                    inc = lift[ka] * wa + lift[kb] * wb
                    Z = lin
                    for win in (7, 13, 25, 51, 101):  # ~30 m; more only if the ground is steeper than a road
                        zs = smooth(zt, win)
                        Zc = zs + (za - float(np.interp(fa, S, zs))) * wa + (zb - float(np.interp(L - fb, S, zs))) * wb
                        Zc = np.where(S <= fa, pa, np.where(S >= L - fb, pb, Zc))
                        if float(np.abs(np.diff(Zc) / np.maximum(np.diff(S), 1e-6)).max()) <= gmax:
                            Z = Zc
                            break
                if local.get(e.id):
                    g = grade(e)
                    tent = np.zeros(len(S))
                    for se, d in local[e.id]:
                        tent = np.maximum(tent, d - g * np.abs(S - se))
                    extra = np.maximum(tent - inc, 0.0)
                    if float(extra.max()) > 0.01:
                        Z = Z + np.where((S > fa) & (S < L - fb), smooth(extra, 5), 0.0)
                prof[e.id] = (S, Z)
            return prof

        adj = defaultdict(list)
        for e in edges:
            ka, kb = key(e, 0), key(e, 1)
            adj[ka].append((kb, e))
            adj[kb].append((ka, e))

        def spread(seed, slope):
            """Max-plus: every node at least as high as any neighbour less slope x distance."""
            out = defaultdict(float, seed)
            pq = [(-v, i, k) for i, (k, v) in enumerate(out.items())]
            heapq.heapify(pq)
            cnt = len(pq)
            while pq:
                v, _, k = heapq.heappop(pq)
                v = -v
                if v < out[k] - 1e-9:
                    continue
                for k2, e in adj[k]:
                    v2 = v - slope(e) * reach(e)
                    if v2 > out.get(k2, -1e9) + 1e-6:
                        out[k2] = v2
                        cnt += 1
                        heapq.heappush(pq, (-v2, cnt, k2))
            return out

        lift = defaultdict(float)
        local = defaultdict(list)
        lifted = 0
        H = dict(N)
        nearc = {}

        def near_nodes(k):
            """Nodes within 160 m by road."""
            r = nearc.get(k)
            if r is None:
                r = {k: 0.0}
                pq, cnt = [(0.0, 0, k)], 0
                while pq:
                    d, _, u = heapq.heappop(pq)
                    if d > r.get(u, 1e9):
                        continue
                    for k2, e2 in adj[u]:
                        d2 = d + e2.length
                        if d2 < 160.0 and d2 < r.get(k2, 1e9):
                            r[k2] = d2
                            cnt += 1
                            heapq.heappush(pq, (d2, cnt, k2))
                nearc[k] = r
            return r

        def linked(lo, hi):
            """The two points are joined by less road than it takes to climb a storey: a ramp leaving or
            joining its road, not one road over another."""
            for a in (0, 1):
                nn = near_nodes(key(lo[2], a))
                da = lo[3] if a == 0 else lo[2].length - lo[3]
                for b in (0, 1):
                    dn = nn.get(key(hi[2], b))
                    if dn is not None and da + dn + (hi[3] if b == 0 else hi[2].length - hi[3]) < 160.0:
                        return True
            return False
        for _round in range(9):
            # node lifts must not make any way steeper than a road: raise the low end where they would
            H = {k: N[k] + lift[k] for k in N}
            H = settle(dict(spread(H, lambda e: grade(e) + 0.05)))
            for k in N:
                lift[k] = max(lift[k], H[k] - N[k])
            prof = profiles(H, lift, local)

            def zat(e, s):
                S, Z = prof[e.id]
                return float(np.interp(s, S, Z))

            grid = defaultdict(list)
            for e in edges:
                if e.level is None:
                    continue
                sv = np.arange(0.0, e.length, 3.0)
                xv, yv = np.interp(sv, e.s, e.pts[:, 0]), np.interp(sv, e.s, e.pts[:, 1])
                hv = np.arctan2(np.interp(sv + 1.0, e.s, e.pts[:, 1]) - np.interp(sv - 1.0, e.s, e.pts[:, 1]),
                                np.interp(sv + 1.0, e.s, e.pts[:, 0]) - np.interp(sv - 1.0, e.s, e.pts[:, 0]))
                for x, y, se, hd in zip(xv.tolist(), yv.tolist(), sv.tolist(), hv.tolist()):
                    for c_ in {(int((x + dx) // 8), int((y + dy) // 8)) for dx in (-2.0, 2.0) for dy in (-2.0, 2.0)}:
                        grid[c_].append((x, y, e, se, hd))
            for x, y, e, se, hd in jx:
                if e.level is not None:
                    for c_ in {(int((x + dx) // 8), int((y + dy) // 8)) for dx in (-2.0, 2.0) for dy in (-2.0, 2.0)}:
                        grid[c_].append((x, y, e, se, hd))
            need = {}
            for cell in grid.values():
                if len({q[2].level for q in cell}) < 2:
                    continue
                for i in range(len(cell)):
                    for j in range(i + 1, len(cell)):
                        p, q = cell[i], cell[j]
                        if p[2].level == q[2].level or (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 16.0:
                            continue
                        lo, hi = (p, q) if p[2].level < q[2].level else (q, p)
                        if abs(math.sin(p[4] - q[4])) < 0.26:
                            continue  # running alongside each other (two carriageways), not one over the other
                        d = CLEAR - (zat(hi[2], hi[3]) - zat(lo[2], lo[3]))
                        if d > 0.05 and linked(lo, hi):
                            continue  # they meet at a junction close by: same height there on purpose
                        if d > 0.05:
                            kq = (hi[2].id, round(hi[3] / 12.0))
                            if d > need.get(kq, (0.0,))[0]:
                                need[kq] = (d, hi[2], hi[3], lo[2], hi[0], hi[1])
            if not need or _round == 8:
                break
            lifted += len(need)
            seeds = defaultdict(float)
            done = defaultdict(list)  # one lift per stretch of a way per round (neighbouring samples agree)
            for d, e, se, *_ in sorted(need.values(), key=lambda q: -q[0]):
                if any(abs(s2 - se) < 18.0 for s2 in done[e.id]):
                    continue
                done[e.id].append(se)
                near = [i for i, (s2, _) in enumerate(local[e.id]) if abs(s2 - se) < 18.0]
                if near:  # the same crossing as an earlier round: it needs this much more
                    s2, d2 = local[e.id][near[0]]
                    local[e.id][near[0]] = (s2, min(d2 + d, 2.0 * CLEAR))  # (bounded: never a runaway)
                else:
                    local[e.id].append((se, d))
            # node lifts follow from the total lift at every crossing, fading at the road's grade (so the
            # lift is continuous from one way to the next)
            for e in edges:
                if not local.get(e.id):
                    continue
                fa, fb = flat[e.id]
                for se, d in local[e.id]:
                    for end, dist in ((0, max(se - fa, 0.0)), (1, max(e.length - se - fb, 0.0))):
                        k = key(e, end)
                        seeds[k] = max(seeds[k], d - grade(e) * dist)
            add = spread({k: v for k, v in seeds.items() if v > 0.0}, grade)
            for k, v in add.items():
                if v > lift[k]:
                    lift[k] = v
        for e in edges:
            fa, fb = flat[e.id]
            e.zp = (0.0, 0.0, 0.0, grade(e), e.length, fa, fb)
            e.zfix = prof[e.id]
        self._plane = {k[1]: (float(P[k][0]), float(P[k][1]), H[k], grad[k][0], grad[k][1]) for k in N if k[0] == "c"}
        self._zstate = (N, H, lift, flat, local, grad)
        self._open_clear = [(round(q[0], 2), q[1].id, q[1].level, round(q[2]), round(q[1].length), q[3].id, q[3].level,
                             round(q[4]), round(q[5])) for q in sorted(need.values(), key=lambda q: -q[0])]
        self.stats_terrain = {"datum_m": round(self.datum, 1), "lifted": lifted, "unresolved": len(need),
                              "relief_m": round(max(N.values()) - min(N.values()), 1)}
        return defaultdict(float, H)

    def _elevate(self, m: RoadMap, edges, clusters, stoplines):
        """Grade separation in 3D: bridges sit H_LEVEL per OSM layer up; the roads that meet a bridge end
        ramp up to it at a real road grade (5 % freeway, 7 % street), across as many short ways as it
        takes. Heights are for rendering only: the sim keeps lanes 2D and uses Lane.level to keep the
        levels apart."""
        import heapq

        def grade(e):
            return 0.05 if e.hw.startswith(("motorway", "trunk")) else 0.07

        def flats(e):
            """Length kept level at each end: a real junction's footprint (not a pass-through transition,
            where a ramp just changes OSM way and must keep climbing)."""
            out = []
            for n, t in ((e.a, e.trim_a), (e.b, e.length - e.trim_b)):
                c = self.cl_of.get(n)
                # merges / diverges are not flat: the ramp side rides on the through road instead (below)
                out.append(float(t) if c is not None and c.kind in ("junction", "deadend")
                           and not fwy_only(c) else 0.0)
            return out

        def fwy_only(c):
            """A freeway node where several ramps meet (no street, no signal): no flat junction plateau on
            a climbing freeway - it behaves like a merge / diverge."""
            return bool(c.ends) and not c.signal and all(e_.hw.startswith(("motorway", "trunk")) for e_, _ in c.ends)

        flat = {e.id: flats(e) for e in edges}

        def run(e):
            fa, fb = flat[e.id]
            return max(e.length - fa - fb, 0.0)

        adj = defaultdict(list)
        for e in edges:
            ka, kb = self._ekey(e, 0), self._ekey(e, 1)
            adj[ka].append((kb, grade(e) * run(e)))
            adj[kb].append((ka, grade(e) * run(e)))
        caps: dict = {}
        lift: dict = {}  # edge id -> extra deck height where a bridge end leaves too little clearance

        def deck(e):
            return H_LEVEL * max(0, e.level) + lift.get(e.id, 0.0)

        def propagate():
            nh0.clear()
            for e in edges:
                for end in (0, 1):
                    k = self._ekey(e, end)
                    nh0[k] = max(nh0[k], deck(e))
            nh = defaultdict(float, nh0)
            pq = [(-z, i, k) for i, (k, z) in enumerate(nh.items()) if z > 0.0]
            heapq.heapify(pq)
            cnt = len(pq)
            while pq:  # max-plus Dijkstra: a node is as high as any bridge end minus grade x distance
                z, _, k = heapq.heappop(pq)
                z = -z
                if z < nh[k] - 1e-9:
                    continue
                for k2, drop in adj[k]:
                    z2 = min(z - drop, caps.get(k2, 1e9))
                    if z2 > nh[k2] + 1e-6:
                        nh[k2] = z2
                        cnt += 1
                        heapq.heappush(pq, (-z2, cnt, k2))
            return nh

        lanes = m.lanes
        nh0 = defaultdict(float)
        G = self._terrain()
        terrain_mode = G is not None
        jx = []
        if G is not None:
            # the turn / through paths inside junctions cross other roads too (a long merge on a viaduct
            # over a street): they count for bridge clearance, as part of the road end they continue
            end_of = {}
            for e in edges:
                for lid in e.lanes_f:
                    end_of[lid] = (e, 0.0, e.length)  # (way, where its lane starts, where it ends)
                for lid in e.lanes_b:
                    end_of[lid] = (e, e.length, 0.0)
            seen_jx = set()
            for ln in lanes.values():
                if ln.kind != "connector" or ln.length < 6.0:
                    continue
                a_ = next((end_of[q] for q in ln.predecessors if q in end_of), None)
                b_ = next((end_of[q] for q in ln.successors if q in end_of), None)
                if a_ is None and b_ is None:
                    continue
                ss = np.arange(1.5, ln.length, 3.0)
                x_, y_, h_ = ln.poly.at(ss)
                for k in range(len(ss)):
                    if b_ is None or (a_ is not None and ss[k] < ln.length / 2):
                        e_, s_ = a_[0], a_[2]
                    else:
                        e_, s_ = b_[0], b_[1]
                    kk = (int(x_[k] // 3), int(y_[k] // 3), e_.id)
                    if kk not in seen_jx:
                        seen_jx.add(kk)
                        jx.append((float(x_[k]), float(y_[k]), e_, s_, float(h_[k])))
        nh = self._elevate_terrain(edges, flat, grade, G, jx) if G is not None else None
        for it in range(5 if G is None else 0):
            nh = propagate()
            for e in edges:
                base = deck(e)
                za, zb = nh[self._ekey(e, 0)], nh[self._ekey(e, 1)]
                # ends forced further apart than the grade allows (a capped ramp end): this way gets
                # exactly the grade it needs so it still meets both ends
                g_ = max(grade(e), abs(za - zb) / max(run(e), 1.0) * 1.001)
                e.zp = None if max(base, za, zb) <= 0.05 else (base, za, zb, g_, e.length, *flat[e.id])
            # clearance: a ramp-up must not rise into a deck crossing over it -> cap its ends, redo
            grid = defaultdict(list)
            for e in edges:
                if e.level is None:
                    continue
                # the whole way, junction footprints included (a junction can sit right under a bridge)
                for se in np.arange(0.0, e.length, 3.0):
                    x, y = np.interp(se, e.s, e.pts[:, 0]), np.interp(se, e.s, e.pts[:, 1])
                    grid[(int(x // 8), int(y // 8))].append((x, y, e, se, float(self._ez(e, se))))
            capped = 0
            for cell in grid.values():
                for i in range(len(cell)):
                    for j in range(i + 1, len(cell)):
                        p, q = cell[i], cell[j]
                        if p[2].level == q[2].level or (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 16.0:
                            continue
                        lo, hi = (p, q) if p[2].level < q[2].level else (q, p)
                        if hi[4] - lo[4] >= 5.0:
                            continue
                        ends_lo = {self._ekey(lo[2], 0), self._ekey(lo[2], 1)}
                        if ends_lo & {self._ekey(hi[2], 0), self._ekey(hi[2], 1)}:
                            continue  # they meet at a junction: same height there on purpose
                        e = lo[2]
                        top = hi[4] - 5.5
                        stuck = False
                        fa, fb = flat[e.id]
                        for end, dist in ((0, max(lo[3] - fa, 0.0)), (1, max(e.length - lo[3] - fb, 0.0))):
                            k = self._ekey(e, end)
                            want = top + grade(e) * dist
                            if want < nh0[k] - 0.05:
                                stuck = True  # the low road meets a bridge right here: lift the deck above
                            c = max(want, nh0[k])
                            if c < caps.get(k, 1e9) - 0.05:
                                caps[k] = c
                                capped += 1
                        need = lo[4] + 5.5 - H_LEVEL * max(0, hi[2].level)
                        if stuck and need > lift.get(hi[2].id, 0.0) + 0.05:
                            lift[hi[2].id] = min(need, 8.0)
                            capped += 1
            if not capped:
                break
        # merges / diverges: inside the junction zone the ramp side runs right alongside the through road,
        # so it takes the through road's height there (fading back to its own grade beyond)
        trunks = {}
        for c in clusters.values():
            if not c.ends or not (c.kind == "split" or (c.kind == "junction" and fwy_only(c))):
                continue
            top = max(e.nf + e.nb for e, _ in c.ends)
            tr = [e for e, _ in c.ends if e.nf + e.nb == top]

            def outdir(e, end):
                p0 = e.pts[0] if end == 0 else e.pts[-1]
                q0 = e.pts[min(4, len(e.pts) - 1)] if end == 0 else e.pts[max(-5, -len(e.pts))]
                v = q0 - p0
                return v / max(float(np.hypot(*v)), 1e-9)
            # the through road carries on through the other side of the node too (4 lanes becoming 5 at
            # an on-ramp): the biggest leg pointing the opposite way joins the trunk
            end_of = {id(e_): end for e_, end in c.ends}
            for t in list(tr):
                ut = outdir(t, end_of[id(t)])
                if any(q is not t and float(outdir(q, end_of[id(q)]) @ ut) < -0.7 for q in tr):
                    continue  # its continuation is already in the trunk
                opp = [(e_.nf + e_.nb, -float(outdir(e_, end) @ ut), e_) for e_, end in c.ends
                       if e_ not in tr and float(outdir(e_, end) @ ut) < -0.7]
                if opp:
                    tr.append(max(opp, key=lambda q: (q[0], q[1]))[2])
            if len(tr) < len(c.ends):
                trunks[c.id] = ([(e_, end) for e_, end in c.ends if e_ in tr],
                                [(e, end) for e, end in c.ends if e not in tr])

        chains = {}

        def chain(tr):
            """Height-carrying centrelines of a trunk: two legs on opposite sides of the node join into
            one continuous line (so neighbouring lanes get the same height across the node)."""
            key = tuple(id(e_) for e_, _ in tr)
            ch = chains.get(key)
            if ch is not None:
                return ch
            out = []

            def oriented(e_, end, toward):
                P, Z = e_.pts, self._ez(e_, e_.s)
                if (end == 0) == toward:  # starts at the node but we want it ending there, or v.v.
                    P, Z = P[::-1], Z[::-1]
                return P, Z
            if len(tr) == 2:
                (a, ea), (b, eb) = tr
                Pa, Za = oriented(a, ea, True)
                Pb, Zb = oriented(b, eb, False)
                ua = Pa[-1] - Pa[max(-5, -len(Pa))]
                ub = Pb[min(4, len(Pb) - 1)] - Pb[0]
                if float(ua @ ub) > 0:
                    lv = a.level if a.level == b.level else None
                    out.append((np.vstack([Pa, Pb[1:]]), np.concatenate([Za, Zb[1:]]), lv))
            if not out:
                for e_, end in tr:
                    out.append((e_.pts, self._ez(e_, e_.s), e_.level))
            chains[key] = out
            return out

        def ztrunk(tr, x, y, level=None):
            best = None
            for P, Z, lv in chain(tr):
                if level is not None and lv is not None and lv != level:
                    continue
                A, B = P[:-1], P[1:]
                v = B - A
                L2 = np.maximum((v * v).sum(1), 1e-12)
                t = np.clip(((x - A[:, 0]) * v[:, 0] + (y - A[:, 1]) * v[:, 1]) / L2, 0.0, 1.0)
                qx, qy = A[:, 0] + t * v[:, 0], A[:, 1] + t * v[:, 1]
                d2 = (qx - x) ** 2 + (qy - y) ** 2
                i = int(np.argmin(d2))
                if terrain_mode and ((i == 0 and t[i] <= 0.0) or (i == len(A) - 1 and t[i] >= 1.0)):
                    continue  # past the end of the through road: the ground's own height holds there
                z = float(Z[i] + t[i] * (Z[i + 1] - Z[i]))
                if best is None or d2[i] < best[0]:
                    best = (float(d2[i]), z)
            return None if best is None else best[1]

        BLEND = 40.0
        followers = defaultdict(list)
        for cid, (tr, fl) in trunks.items():
            for e, end in fl:
                followers[e.id].append((tr, end, e))
        for eid, lst in followers.items():
            e = lst[0][2]
            S = np.arange(0.0, e.length + 2.0, 2.0)
            S[-1] = min(S[-1], e.length)
            X, Y = np.interp(S, e.s, e.pts[:, 0]), np.interp(S, e.s, e.pts[:, 1])
            prof = self._ez(e, S)
            D = np.zeros(len(S))
            hit = False
            for tr, end, _ in lst:
                zone = S <= e.trim_a if end == 0 else S >= e.trim_b
                if not zone.any():
                    continue
                for k in np.nonzero(zone)[0]:
                    zt = ztrunk(tr, X[k], Y[k], e.level)
                    if zt is not None:
                        D[k] = zt - prof[k]
                        hit = True
                kb = int(np.nonzero(zone)[0].max()) if end == 0 else int(np.nonzero(zone)[0].min())
                dist = np.abs(S - S[kb])
                fade = np.clip(1.0 - dist / BLEND, 0.0, 1.0) * D[kb]
                D = np.where(zone, D, np.where(np.abs(fade) > np.abs(D), fade, D))
            if hit and np.any(np.abs(D) > 0.02):
                if e.zp is None:
                    e.zp = (0.0, 0.0, 0.0, grade(e), e.length, 0.0, 0.0)
                # on top of whatever height profile the road already has (real terrain)
                e.zfix = (S, D if e.zfix is None else D + np.interp(S, e.zfix[0], e.zfix[1]))
        if not os.environ.get("FSD_NO_ALONG") and not terrain_mode:
            self._alongside(edges, grade)
            chains.clear()  # through-road heights may have moved
        split_tr = {cid: tr for cid, (tr, _) in trunks.items()}
        for c in clusters.values():  # pass-through transitions: turn paths ride on the road itself
            if c.kind == "transition" and c.ends:
                split_tr[c.id] = list(c.ends)
        for e in edges:
            if e.zp is None:
                continue
            span = e.trim_b - e.trim_a
            for ids, rev in ((e.lanes_f, False), (e.lanes_b, True)):
                for lid in ids:
                    ln = lanes.get(lid)
                    if ln is None:
                        continue
                    f = np.clip(np.arange(0.0, ln.length + ZSTEP, ZSTEP) / ln.length, 0.0, 1.0)
                    if rev:
                        f = 1.0 - f
                    ln.zk = self._ez(e, e.trim_a + f * span)
        for _ in range(2):  # connectors blend from the lane they leave to the lane they join
            for ln in lanes.values():
                if ln.kind != "connector":
                    continue
                tr = split_tr.get(ln.node)
                if tr is not None:  # merge / diverge: ride on the through road
                    ss = np.arange(0.0, ln.length + ZSTEP, ZSTEP)
                    x_, y_, _ = ln.poly.at(np.minimum(ss, ln.length))
                    zz = [ztrunk(tr, float(a_), float(b_)) for a_, b_ in zip(x_, y_)]
                    if terrain_mode and any(q is None for q in zz):
                        # partly beyond the through road: on the junction's surface between the lanes it joins
                        z0 = max((lanes[q].z_at(lanes[q].length) for q in ln.predecessors if q in lanes), default=0.0)
                        z1 = max((lanes[q].z_at(0.0) for q in ln.successors if q in lanes), default=z0)
                        f = _sstep(np.clip(ss / ln.length, 0.0, 1.0))
                        pl = getattr(self, "_plane", {}).get(ln.node)
                        if pl is not None:
                            pz = pl[2] + pl[3] * (x_ - pl[0]) + pl[4] * (y_ - pl[1])
                            ln.zk = pz + (z0 - float(pz[0])) + ((z1 - float(pz[-1])) - (z0 - float(pz[0]))) * f
                        else:
                            ln.zk = z0 + (z1 - z0) * f
                    elif any(q is not None and q > 0.05 for q in zz):
                        ln.zk = np.array([q if q is not None else 0.0 for q in zz])
                    continue
                z0 = max((lanes[q].z_at(lanes[q].length) for q in ln.predecessors if q in lanes), default=0.0)
                z1 = max((lanes[q].z_at(0.0) for q in ln.successors if q in lanes), default=0.0)
                if max(z0, z1) <= 0.05:
                    continue
                ss = np.arange(0.0, ln.length + ZSTEP, ZSTEP)
                f = np.clip(ss / ln.length, 0.0, 1.0)
                pl = getattr(self, "_plane", {}).get(ln.node) if terrain_mode else None
                if pl is not None:
                    # every turn path through a junction lies on the junction's one (tilted) surface, so
                    # paths that cross are at the same height where they cross; the ends meet their lanes
                    x_, y_, _ = ln.poly.at(np.minimum(ss, ln.length))
                    pz = pl[2] + pl[3] * (x_ - pl[0]) + pl[4] * (y_ - pl[1])
                    d0, d1 = z0 - float(pz[0]), z1 - float(pz[-1])
                    ln.zk = pz + d0 + (d1 - d0) * _sstep(f)
                else:
                    ln.zk = z0 + (z1 - z0) * _sstep(f)
        for c in clusters.values():
            z = nh.get(("c", c.id), 0.0)
            if z > 0.05:
                m.node_z[c.id] = z
                m.sig_z[f"sig_{c.id}"] = z
        for cw in m.crosswalks:
            pl = getattr(self, "_plane", {}).get(cw.node)
            if pl is not None:
                cx_ = sum(q[0] for q in cw.poly) / len(cw.poly)
                cy_ = sum(q[1] for q in cw.poly) / len(cw.poly)
                cw.z = round(pl[2] + pl[3] * (cx_ - pl[0]) + pl[4] * (cy_ - pl[1]), 2)
        for nid in m.ped_nodes:
            if nid.startswith("pc_"):
                z = m.node_z.get(nid[3:nid.rindex("_")], 0.0)
                if z > 0.05:
                    m.ped_z[nid] = z
        for cl in getattr(self, "_legs", {}).values():  # each kerb point at its own road end's height
            for e, end, na, nb in cl:
                z = float(self._ez(e, e.trim_a if end == 0 else e.trim_b))
                for nid in (na, nb):
                    if z > 0.05:
                        m.ped_z[nid] = z
                    else:
                        m.ped_z.pop(nid, None)
        for sl in list(stoplines) + list(getattr(self, "_signs", ())):
            ln = lanes.get(sl.pop("lane", None))
            if ln is not None and ln.zk is not None:
                sl["z"] = round(ln.z_at(ln.length), 2)
        for info, refs in getattr(self, "_walk_infos", ()):  # sidewalk paths at the sidewalk's height
            a, b = info["edge"]
            za, zb = m.ped_z.get(a, 0.0), m.ped_z.get(b, 0.0)
            zs = [za if q is None and i == 0 else (zb if q is None else float(self._ez(q[0], q[1])))
                  for i, q in enumerate(refs)]
            if max(zs) > 0.05:
                info["path"] = [[x, y, round(z, 2)] for (x, y, *_), z in zip(info["path"], zs)]

    def _render(self, m: RoadMap, edges, clusters, stoplines):
        hx, hy = self.hx, self.hy
        surfaces_side, surfaces_road, surfaces_int, marks, labels, piers, decks = [], [], [], [], [], [], []
        lanes = m.lanes
        kept = {e.id for e in edges if any(l in lanes for l in e.lanes_f + e.lanes_b)}
        leg_ends = {(e.id, end) for cl in getattr(self, "_legs", {}).values() for e, end, _, _ in cl}
        walked = set()
        no_side = getattr(self, "_no_side", set())
        side_walk = {info["_side"]: (info, refs) for info, refs in getattr(self, "_walk_infos", ())
                     if "_side" in info and not info.get("_dropped")}
        sided = set(side_walk)
        MAX_CUT = 6.0  # a sidewalk cut back more than this at an end: nobody walks there
        for info, refs in getattr(self, "_walk_infos", ()):
            if info.get("_dropped"):
                continue
            if info["type"] == "walk":
                walked.update(q[0].id for q in refs if q is not None)
            elif len(info["path"]) >= 2:  # corner / median / taper walk: its own strip of pavement
                P = np.asarray([q[:2] for q in info["path"]], float)
                keep = np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 0.05])
                P = P[keep]
                if len(P) < 2:
                    continue
                Z = np.asarray([q[2] if len(q) > 2 else 0.0 for q in info["path"]], float)[keep]
                sw, swz, swsp = _ribbon(P, -0.5, SIDEWALK_W - 0.5, z=Z)
                if sw:
                    surfaces_side.append({"kind": "sidewalk", "poly": sw, "split": swsp, **({"z": swz} if swz else {})})
        label_at: dict[str, list] = defaultdict(list)
        # how each junction is paved: one flat patch (hull of its lane ends) or each turn path on its own
        # (freeway merges / diverges, lane-count tapers, ramps meeting at different heights, sprawling
        # multi-node junctions). Roads stop at the lane ends of ribbon-paved junctions: carrying the
        # road on into the middle laid a second, differently-tilted sheet over the turn paths there
        conn_of = defaultdict(list)
        for ln in lanes.values():
            if ln.kind == "connector" and ln.node is not None:
                conn_of[ln.node].append(ln.id)
        mode = {}
        for c in clusters.values():
            if c.kind == "deadend":
                mode[c.id] = ("dead", None, False)
                continue
            pts, pz = [], []
            for r, at_end in [(r, True) for r in c.ins] + [(r, False) for r in c.outs]:
                for lid in r["lanes"]:
                    ln = lanes.get(lid)
                    if ln is None:
                        continue
                    s0 = ln.length if at_end else 0.0
                    x, y, h = ln.poly.at(s0)
                    nx, ny = math.sin(h), -math.cos(h)
                    w = ln.width / 2 + 0.3
                    pts += [(x + nx * w, y + ny * w), (x - nx * w, y - ny * w)]
                    zz = ln.z_at(s0)
                    pz += [zz, zz]
            hull = _hull(pts) if len(pts) >= 6 else []
            if len(hull) < 3:
                mode[c.id] = ("ribbon", None, False)
                continue
            P = np.asarray(pts)
            span = float(np.ptp(P, axis=0).max())
            zspread = (max(pz) - min(pz)) if pz else 0.0
            pl = getattr(self, "_plane", {}).get(c.id)
            if pl is not None and pz:  # a junction on a slope is one tilted surface, not a set of steps
                zspread = 2.0 * float(np.abs(np.asarray(pz) - (pl[2] + pl[3] * (P[:, 0] - pl[0])
                                                               + pl[4] * (P[:, 1] - pl[1]))).max())
            if c.kind in ("transition", "split") or zspread > 0.5:
                mode[c.id] = ("ribbon", None, False)
            elif span > 45.0:
                mode[c.id] = ("wide", None, False)  # big junction: generous turn-path pavement
            else:
                hz = None
                if max(pz) > 0.05:
                    hz = [round(float(pz[int(np.argmin(np.hypot(P[:, 0] - hx_, P[:, 1] - hy_)))]), 2)
                          for hx_, hy_ in hull]
                mode[c.id] = ("hull", (hull, hz), False)
        end_mode = {}
        for c in clusters.values():
            for e_, end in c.ends:
                end_mode[(e_.id, end)] = mode.get(c.id, ("hull",))[0]
        for e in edges:
            if e.id not in kept:
                continue
            lh, rh = e.half_widths()
            # road surface: the way piece, on into the centre of a flat junction patch
            sa = max(e.trim_a - 0.5, 0.0) if end_mode.get((e.id, 0)) == "ribbon" else 0.0
            sb = min(e.trim_b + 0.5, e.length) if end_mode.get((e.id, 1)) == "ribbon" else e.length
            if (sa, sb) != (0.0, e.length) and sb - sa > 1.0:
                full = _sub(e.pts, e.s, sa, sb)
                zf = self._ez(e, sa + _arc(full))
            else:
                full = e.pts
                zf = self._ez(e, e.s)
            rb, rz, split = _ribbon(full, -(lh + 0.3), rh + 0.3, z=zf)
            if rb:
                sf = {"kind": "road", "poly": rb, "split": split, **({"st": 1} if (e.level or 0) > 0 else {})}
                if rz is not None:
                    sf["z"] = rz
                    gq = self._G if getattr(self, "_G", None) is not None else None
                    if float(np.max(zf)) > 4.0 and (gq is None or (e.level or 0) > 0):
                        # supports every ~24 m wherever the deck is well up (bridges and the high part of
                        # ramps), each standing clear of any road underneath: moved along the deck to the
                        # nearest gap between the lanes below, left out (a longer span) if there is none
                        hv_f = _headings(full)
                        sf_arc = _arc(full)
                        mid_off = (rh - lh) / 2  # deck centre relative to the way's centreline
                        wp = max(1.6, (lh + rh) * 0.5)
                        for s_p in np.arange(12.0, float(sf_arc[-1]) - 4.0, 24.0):
                            for sh in (0.0, 3.0, -3.0, 6.0, -6.0, 9.0, -9.0):
                                sq = float(np.clip(s_p + sh, 0.0, sf_arc[-1]))
                                i = int(np.clip(np.searchsorted(sf_arc, sq), 0, len(full) - 1))
                                zd = float(zf[i])
                                hd = float(hv_f[i])
                                cx_ = float(full[i][0] + mid_off * math.sin(hd))
                                cy_ = float(full[i][1] - mid_off * math.cos(hd))
                                if zd - (float(gq(cx_, cy_)) if gq is not None else 0.0) <= 4.0:
                                    continue
                                clear = True
                                for t_ in np.linspace(-wp / 2 - 0.4, wp / 2 + 0.4, 7):
                                    for l_ in (-0.9, 0.0, 0.9):
                                        qx_ = cx_ + t_ * math.sin(hd) + l_ * math.cos(hd)
                                        qy_ = cy_ - t_ * math.cos(hd) + l_ * math.sin(hd)
                                        if self._road_below(m, qx_, qy_, zd - 3.0):
                                            clear = False
                                            break
                                    if not clear:
                                        break
                                if clear:
                                    piers.append([round(cx_, 2), round(cy_, 2), round(zd, 2), round(lh + rh, 1),
                                                  round(hd, 3)])
                                    break
                surfaces_road.append(sf)
            cp = e.cpts
            zc = self._ez(e, e.trim_a + _arc(cp))
            gq = self._G if getattr(self, "_G", None) is not None else None
            if e.zp is not None and float(zc.max()) > 1.0 and (gq is None or (e.level or 0) > 0):
                # deck edges: fascia below, parapet on top (on real terrain: only real structures)
                own = set(e.lanes_f + e.lanes_b)
                for side, d0 in ((1, rh + 0.3), (-1, -(lh + 0.3))):
                    has_sw = (e.id, side) not in no_side and (not e.hw.startswith(("motorway", "trunk"))
                                                              or e.id in walked)
                    d = d0 + side * (SIDEWALK_W if has_sw else 0.0)
                    op, ix = _offset(cp, d, idx=True)
                    probe = _offset(cp, d + side * 1.5)
                    hv_ = _headings(cp)
                    run = []
                    for k_, (q, i) in enumerate(zip(op, ix)):
                        # where another road joins / runs alongside at deck height (a merge, a parallel
                        # carriageway) there is no wall: it would stand across the traffic
                        qx_ = float(cp[i][0] + (d + side * 1.5) * math.sin(hv_[i]))
                        qy_ = float(cp[i][1] - (d + side * 1.5) * math.cos(hv_[i]))
                        open_ = bool(self._road_at(m, qx_, qy_, float(zc[i]), dz=1.5, margin=0.3, exclude=own))
                        if open_ or float(zc[i]) - (float(gq(q[0], q[1])) if gq is not None else 0.0) < 0.6:
                            if len(run) >= 2:
                                decks.append({"pts": [p_ for p_, _ in run], "z": [z_ for _, z_ in run]})
                            run = []
                        else:
                            run.append((_r2(q), round(float(zc[i]), 2)))
                    if len(run) >= 2:
                        decks.append({"pts": [p_ for p_, _ in run], "z": [z_ for _, z_ in run]})
            if not e.hw.startswith(("motorway", "trunk")) or e.id in walked:
                # on to the crossing line at each corner, so the kerb points peds wait at are on pavement
                hv_e = _headings(e.pts)

                def ext(t_, keep, dmid):
                    if t_ == keep:
                        return keep
                    k_ = min(int(np.searchsorted(e.s, t_)), len(e.pts) - 1)
                    px_, py_ = np.interp(t_, e.s, e.pts[:, 0]), np.interp(t_, e.s, e.pts[:, 1])
                    q = (float(px_ + dmid * math.sin(hv_e[k_])), float(py_ - dmid * math.cos(hv_e[k_])))
                    return keep if self._on_road(m, q[0], q[1], e.level, margin=-0.3) else t_
                ta0 = max(e.trim_a - (CW_HALF + 0.3), 0.0) if (e.id, 0) in leg_ends else e.trim_a
                tb0 = min(e.trim_b + (CW_HALF + 0.3), e.length) if (e.id, 1) in leg_ends else e.trim_b
                for side, d0, d1 in ((1, rh + 0.3, rh + 0.3 + SIDEWALK_W), (-1, -(lh + 0.3 + SIDEWALK_W), -(lh + 0.3))):
                    dm = (d0 + d1) / 2
                    ta, tb = ext(ta0, e.trim_a, dm), ext(tb0, e.trim_b, dm)
                    cps = _sub(e.pts, e.s, ta, tb) if (ta, tb) != (e.trim_a, e.trim_b) else cp
                    zs = self._ez(e, ta + _arc(cps))
                    wi = side_walk.get((e.id, side))
                    span_ = None  # (arc lo, arc hi) of the drawn sidewalk
                    if (e.id, side) in no_side:
                        pass  # this side runs right against another road: no sidewalk there
                    elif wi is None and self._side_on_road(m, e, cp, dm):
                        pass  # no footway here and it would sit on other lanes
                    else:
                        # shorten the ends where they run into another road's lanes (sharp corners)
                        hv_c = _headings(cps)
                        bad = np.zeros(len(cps), bool)
                        dds = np.array([d0 + 0.3, dm, d1 - 0.3])
                        qx_ = (cps[:, 0, None] + dds[None, :] * np.sin(hv_c)[:, None]).ravel()
                        qy_ = (cps[:, 1, None] - dds[None, :] * np.cos(hv_c)[:, None]).ravel()
                        bad = self._on_road_pts(m, np.stack([qx_, qy_], 1), e.level,
                                                margin=0.0).reshape(-1, 3).any(1)
                        if not bad.all():
                            i0 = int(np.argmin(bad))
                            i1 = len(cps) - 1 - int(np.argmin(bad[::-1]))
                            if i1 - i0 >= 1:
                                arcs = ta + _arc(cps)
                                span_ = (float(arcs[i0]), float(arcs[i1]))
                                sw, swz, swsp = _ribbon(cps[i0:i1 + 1], d0, d1, z=zs[i0:i1 + 1])
                                if sw:
                                    surfaces_side.append({"kind": "sidewalk", "poly": sw, "split": swsp,
                                                          **({"st": 1} if (e.level or 0) > 0 else {}),
                                                          **({"z": swz} if swz else {})})
                    if wi is None:
                        continue
                    info, refs = wi
                    if span_ is None or span_[0] - ta > MAX_CUT or tb - span_[1] > MAX_CUT:
                        self._drop_walk(m, info)
                        continue
                    lo, hi = span_
                    keep_i = [k_ for k_, r_ in enumerate(refs) if r_ is None or lo - 0.3 <= r_[1] <= hi + 0.3]
                    if len(keep_i) < 3:
                        self._drop_walk(m, info)
                        continue
                    if len(keep_i) != len(refs):
                        info["path"] = [info["path"][k_] for k_ in keep_i]

            def line(d, color, style, step=3, cp=cp, zc=zc):
                pts, ix = _offset(cp, d, idx=True)
                sel = list(range(0, len(pts), step))
                if len(sel) < 2 or sel[-1] != len(pts) - 1:
                    sel.append(len(pts) - 1)
                mk = {"pts": [_r2(pts[i]) for i in sel], "color": color, "style": style}
                if e.zp is not None:
                    mk["z"] = [round(float(zc[ix[i]]), 2) for i in sel]
                marks.append(mk)

            if e.oneway:
                n = e.nf
                line(-n * e.W / 2, "yellow", "solid")
                line(n * e.W / 2, "white", "solid")
                for k in range(1, n):
                    line((k - n / 2) * e.W, "white", "dashed")
            else:
                line(0.0, "yellow", "double")
                line(e.nf * e.W, "white", "solid")
                line(-e.nb * e.W, "white", "solid")
                for k in range(1, e.nf):
                    line(k * e.W, "white", "dashed")
                for k in range(1, e.nb):
                    line(-k * e.W, "white", "dashed")
            L = float(_arc(cp)[-1])
            if L > 50.0:
                s = _arc(cp)
                i = int(np.searchsorted(s, L / 2))
                i = min(max(i, 1), len(cp) - 1)
                mid = cp[i]
                if all(math.hypot(mid[0] - q[0], mid[1] - q[1]) > 160.0 for q in label_at[e.name]):
                    label_at[e.name].append(mid)
                    d = cp[i] - cp[i - 1]
                    h = math.atan2(d[1], d[0])
                    if abs(h) > math.pi / 2:  # keep text upright-ish
                        h = _wrap(h + math.pi)
                    labels.append({"text": e.name, "x": round(float(mid[0]), 2), "y": round(float(mid[1]), 2),
                                   "heading": round(h, 4), "z": round(float(zc[i]), 2)})
        # junction boxes: hull of lane ends + connectors
        def conn_ribbon(cl, pad=0.3):
            ln = lanes.get(cl)
            if ln is None:
                return
            rb_, rz_, sp_ = _ribbon(ln.poly.pts, -(ln.width / 2 + pad), ln.width / 2 + pad,
                                    z=np.array([ln.z_at(float(q)) for q in ln.poly.s]))
            if rb_:
                sf = {"kind": "intersection", "poly": rb_, "split": sp_, **({"st": 1} if (ln.level or 0) > 0 else {})}
                if rz_ is not None:
                    sf["z"] = rz_
                surfaces_int.append(sf)

        def outside(hull, ln):
            """Does this turn path (either edge of the car) leave the convex junction patch?"""
            H = np.asarray(hull, float)
            if len(H) < 3:
                return True
            if np.sum(H[:, 0] * np.roll(H[:, 1], -1) - np.roll(H[:, 0], -1) * H[:, 1]) < 0:
                H = H[::-1]
            E = np.roll(H, -1, axis=0) - H
            L = np.hypot(E[:, 0], E[:, 1]) + 1e-9
            ss = np.arange(0.0, ln.length + 0.01, 1.5)
            x, y, h = ln.poly.at(ss)
            for off in (ln.width / 2 - 0.2, -(ln.width / 2 - 0.2)):
                qx, qy = x + np.sin(h) * off, y - np.cos(h) * off
                # signed distance inside each edge (left of a CCW edge = inside)
                d = (E[:, 0][None, :] * (qy[:, None] - H[:, 1][None, :])
                     - E[:, 1][None, :] * (qx[:, None] - H[:, 0][None, :])) / L[None, :]
                if np.any(d.min(axis=1) < -0.25):
                    return True
            return False

        for c in clusters.values():
            md, hh, _ = mode.get(c.id, ("ribbon", None, False))
            if md in ("dead", "ribbon"):
                for cl in conn_of.get(c.id, ()):  # turnaround circle / each turn path at its own height
                    conn_ribbon(cl)
                continue
            if md == "wide":
                # the gaps between the turn paths (triangles of grass in the middle of the junction) are
                # paved; nothing is added outside the turn paths: seen from the middle, the patch reaches
                # only as far as the nearest of the turn paths' own outer edges in that direction
                qs, qz = [], []
                for cl in conn_of.get(c.id, ()):
                    ln = lanes.get(cl)
                    if ln is None:
                        continue
                    ss = np.arange(0.0, ln.length + 0.01, 1.5)
                    x, y, h = ln.poly.at(np.minimum(ss, ln.length))
                    zz = np.array([ln.z_at(float(q)) for q in np.minimum(ss, ln.length)]) if ln.zk is not None else np.zeros(len(ss))
                    for off in (ln.width / 2 + 1.4, 0.0, -(ln.width / 2 + 1.4)):
                        qs.append(np.stack([x + np.sin(h) * off, y - np.cos(h) * off], axis=1))
                        qz.append(zz)
                if qs:
                    Q, QZ = np.concatenate(qs), np.concatenate(qz)
                    c0 = Q.mean(0)
                    ang = np.arctan2(Q[:, 1] - c0[1], Q[:, 0] - c0[0])
                    rad = np.hypot(Q[:, 0] - c0[0], Q[:, 1] - c0[1])
                    NB = 72
                    b = np.minimum(((ang + math.pi) / (2 * math.pi) * NB).astype(int), NB - 1)
                    rb = np.zeros(NB)
                    np.maximum.at(rb, b, rad)
                    rb = np.minimum(rb, np.minimum(np.roll(rb, 1), np.roll(rb, -1)))
                    if float(rb.min()) > 2.0:  # (a direction with no turn path at all: no patch)
                        pl = getattr(self, "_plane", {}).get(c.id)
                        th = (np.arange(NB) + 0.5) / NB * 2 * math.pi - math.pi
                        px_, py_ = c0[0] + rb * np.cos(th), c0[1] + rb * np.sin(th)
                        sf = {"kind": "intersection", "poly": [[round(float(a_), 2), round(float(b_), 2)] for a_, b_ in zip(px_, py_)]}
                        if pl is not None:
                            d0 = float(np.median(QZ - (pl[2] + pl[3] * (Q[:, 0] - pl[0]) + pl[4] * (Q[:, 1] - pl[1]))))
                            sf["z"] = np.round(pl[2] + pl[3] * (px_ - pl[0]) + pl[4] * (py_ - pl[1]) + d0, 2).tolist()
                        elif float(QZ.max()) > 0.05:
                            sf["z"] = [round(float(QZ[int(np.argmin(np.hypot(Q[:, 0] - a_, Q[:, 1] - b_)))]), 2)
                                       for a_, b_ in zip(px_, py_)]
                        surfaces_int.append(sf)
                for cl in conn_of.get(c.id, ()):  # wide enough that neighbouring turn paths join up
                    conn_ribbon(cl, pad=1.6)
                continue
            hull, hz = hh
            sf = {"kind": "intersection", "poly": [list(p) for p in hull],
                  **({"st": 1} if c.ends and all((e_.level or 0) > 0 for e_, _ in c.ends) else {})}
            if hz is not None:
                sf["z"] = hz
            surfaces_int.append(sf)
            for cl in conn_of.get(c.id, ()):  # a turn that swings wider than the patch gets its own pavement
                ln = lanes.get(cl)
                if ln is not None and outside(hull, ln):
                    conn_ribbon(cl)
        # lane lines carry on through merges, diverges and lane-count tapers (no unmarked slab of
        # pavement where the ramp joins): edges of every turn path, yellow on the left edge of the road,
        # solid white on the right edge, dashed between lanes
        edge_of_lane = {l: e for e in edges for l in e.lanes_f + e.lanes_b}
        n_in = defaultdict(int)
        for ln in lanes.values():
            if ln.kind == "connector":
                for q in ln.successors:
                    n_in[q] += 1
        for c in clusters.values():
            if c.kind not in ("transition", "split"):
                continue
            for cl in conn_of.get(c.id, ()):
                ln = lanes.get(cl)
                if ln is None or ln.length < 4.0:
                    continue
                pr = next((lanes[q] for q in ln.predecessors if q in lanes), None)
                su = next((lanes[q] for q in ln.successors if q in lanes), None)
                if pr is None or su is None:
                    continue
                single = n_in[su.id] <= 1
                ss = np.arange(0.0, ln.length + 0.01, 3.0)
                if ss[-1] < ln.length - 0.5:
                    ss = np.append(ss, ln.length)
                x_, y_, h_ = ln.poly.at(ss)
                zz = [round(float(ln.z_at(float(q))), 2) for q in ss] if ln.zk is not None else None
                for side in (-1, 1):  # -1 left edge, +1 right edge
                    off = side * ln.width / 2
                    if side < 0:
                        edge = pr.left is None and su.left is None and single
                        col, sty = ("yellow", "solid") if edge else ("white", "dashed")
                    else:
                        edge = pr.right is None and su.right is None and single
                        col, sty = ("white", "solid") if edge else ("white", "dashed")
                    if side > 0 and not edge:
                        continue  # the next lane's left edge draws the line between them
                    pts_ = [[round(float(a + off * math.sin(hh)), 2), round(float(b_ - off * math.cos(hh)), 2)]
                            for a, b_, hh in zip(x_, y_, h_)]
                    mk = {"pts": pts_, "color": col, "style": sty}
                    if zz is not None:
                        mk["z"] = zz
                    marks.append(mk)
        self._ped_live(m)
        hw_ = 0.6
        for nid, (px_, py_) in m.ped_nodes.items():  # a pad of pavement under every kerb point
            z = m.ped_z.get(nid, 0.0)
            sq = [[round(px_ - hw_, 2), round(py_ - hw_, 2)], [round(px_ + hw_, 2), round(py_ - hw_, 2)],
                  [round(px_ + hw_, 2), round(py_ + hw_, 2)], [round(px_ - hw_, 2), round(py_ + hw_, 2)]]
            surfaces_side.append({"kind": "sidewalk", "poly": sq, **({"z": [round(z, 2)] * 4} if z > 0.05 else {})})
        b = (-hx - 60, -hy - 60, hx + 60, hy + 60)
        m.render = {
            "surfaces": [{"kind": "grass", "poly": [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]}]
            + surfaces_side + surfaces_road + surfaces_int,
            "marks": marks,
            "stoplines": stoplines,
            "signs": list(getattr(self, "_signs", ())),
            "labels": labels,
            "piers": piers,
            "decks": decks,
        }


def _tarjan(n: int, adj) -> list[int]:
    """Iterative Tarjan SCC. Returns a component id per vertex."""
    index = [-1] * n
    low = [0] * n
    on = [False] * n
    comp = [-1] * n
    stack: list[int] = []
    counter = 0
    ncomp = 0
    for root in range(n):
        if index[root] != -1:
            continue
        work = [(root, 0)]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on[root] = True
        while work:
            v, i = work[-1]
            if i < len(adj[v]):
                work[-1] = (v, i + 1)
                w = adj[v][i]
                if index[w] == -1:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on[w] = True
                    work.append((w, 0))
                elif on[w]:
                    low[v] = min(low[v], index[w])
            else:
                work.pop()
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
                if low[v] == index[v]:
                    while True:
                        w = stack.pop()
                        on[w] = False
                        comp[w] = ncomp
                        if w == v:
                            break
                    ncomp += 1
    return comp


def available() -> list[str]:
    """Locations whose OSM extract is present on disk."""
    return [k for k, v in LOCATIONS.items() if k in _GENERATED or (OSM_DIR / v["file"]).exists()]


def build_osm(name: str, seed: int = 0) -> RoadMap:
    """Build the lane-level RoadMap for a registered real-world location (see LOCATIONS)."""
    if name.startswith("osm:"):
        name = name[4:]
    if name not in LOCATIONS:
        raise KeyError(f"unknown OSM location {name!r}; known: {', '.join(sorted(LOCATIONS))}")
    _ensure(name)
    back: dict = {}
    for again in (True, True, False):
        b = _Builder(name, seed)
        b.set_back, b.strip_check = back, again
        try:
            return b.build()
        except _SetBack as e:
            for k, x in e.more.items():
                back[k] = back.get(k, 0.0) + x


STRIP_KEEP = 25.0  # a road piece is never set back to less than this (m)


class _SetBack(Exception):
    """Raised part-way through a build: these road ends have to stop further back (see _on_one_strip)."""

    def __init__(self, more):
        super().__init__(f"{len(more)} road ends to set back")
        self.more = more


def _on_one_strip(m) -> dict:
    """Approach lanes that a turn path of their own junction runs on top of before they end — two lanes
    drawn on one strip of road, and nothing that says they meet there. It happens where a slip road joins:
    its lanes are set back further than the main road's (the join needs the length), so its turn path into
    the lane they share runs alongside the main road's last metres, closer than two cars are wide. Drivers
    on the two only learn of each other inside the junction: one car stood on the turn path with its side
    against a queue in the lane (Charlotte), another could not get a gap for two minutes because the join
    it had to judge was 87 m away. A lane ends before the first place another path of its junction comes
    within a body's width of it: returns {(edge id, end): metres to set that end back}."""
    lanes = m.lanes
    by = defaultdict(list)
    for c in lanes.values():
        if c.kind == "connector" and c.node is not None:
            by[c.node].append(c)

    def pts(ln, ss):
        return np.column_stack([np.interp(ss, ln.poly.s, ln.poly.pts[:, 0]), np.interp(ss, ln.poly.s, ln.poly.pts[:, 1])])

    out: dict = {}
    for cs in by.values():
        ins = sorted({p for c in cs for p in c.predecessors if lanes[p].kind == "drive"})
        if len(ins) < 2:
            continue
        tails = {}
        for pid in ins:
            l2 = lanes[pid]
            ss = np.arange(max(l2.length - 60.0, 0.0), l2.length - 0.5 + 1e-6, 0.5)  # (not its very end:
            if len(ss) >= 6:                                         # every path of the junction starts there)
                tails[pid] = (ss, pts(l2, ss))
        for c in cs:
            own = {p.rsplit(":", 1)[0] for p in c.predecessors}
            P = pts(c, np.arange(0.0, c.length + 0.25, 0.5))
            lo, hi = P.min(axis=0) - 2.4, P.max(axis=0) + 2.4
            for pid, (ss, Q) in tails.items():
                road = pid.rsplit(":", 1)[0]
                if road in own:
                    continue  # a lane of the road the path itself comes from
                l2 = lanes[pid]
                if c.level is not None and l2.level is not None and c.level != l2.level:
                    continue
                if (Q.max(axis=0) < lo).any() or (Q.min(axis=0) > hi).any():
                    continue
                near = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1]).min(axis=0) < 2.4
                if near.sum() * 0.5 < 3.0:
                    continue
                key = (road[:-1], 1 if road[-1] == "f" else 0)
                out[key] = max(out.get(key, 0.0), l2.length - float(ss[int(np.argmax(near))]) + 1.0)
    return out


_CACHE_DIR = OSM_DIR / "cache"
WORLDS_KEPT = 60  # generated worlds kept on disk (a few MB each)


def _cache_key(name: str) -> str:
    """Changes whenever anything the built map depends on does: the builder's code or the source data."""
    h = hashlib.sha1(f"{name}|{sys.version_info[:2]}|{np.__version__}".encode())
    here = Path(__file__).resolve()
    for f in (here, here.parent.parent / "roadmap.py", here.parent.parent / "geometry.py"):
        h.update(f.read_bytes())
    if _wg.seed_of(name) is not None:  # a generated world is its seed and the code that draws it
        h.update(_wg.source_hash().encode())
        return h.hexdigest()[:16]
    _ensure(name)
    stem = Path(LOCATIONS[name]["file"]).stem
    for f in (LOCATIONS[name]["file"], stem + "_buildings.json", stem + "_terrain.npz", stem + "_areas.json"):
        p = OSM_DIR / f
        if p.exists():
            st = p.stat()
            h.update(f"{f}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def load_osm(name: str, seed: int = 0) -> RoadMap:
    """build_osm, but built once and kept on disk: building a whole city takes ~25 s of CPU, reading it
    back under 1 s. Every call returns its own copy (a session may alter its signals). `seed` only sets the
    signal offsets, so they are drawn again here exactly as the builder does."""
    if name.startswith("osm:"):
        name = name[4:]
    if name not in LOCATIONS or any(k.startswith("FSD_NO_") for k in os.environ):
        return build_osm(name, seed)
    path = _CACHE_DIR / f"{name}-{_cache_key(name)}.pkl"
    m = None
    if path.exists():
        try:
            with open(path, "rb") as f:
                m = pickle.load(f)
        except Exception:  # truncated / unreadable: build it again
            m = None
    if m is None:
        m = build_osm(name, seed)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with open(tmp, "wb") as f:
                pickle.dump(m, f, protocol=5)
            os.replace(tmp, path)
            for old in _CACHE_DIR.glob(f"{name}-*.pkl"):
                if old != path:
                    old.unlink(missing_ok=True)
            if _wg.seed_of(name) is not None:  # there is always another world: keep the latest few
                _wg.clean(name)
                kept = sorted(_CACHE_DIR.glob("world_*.pkl"), key=lambda f: f.stat().st_mtime, reverse=True)
                for old in kept[WORLDS_KEPT:]:
                    old.unlink(missing_ok=True)
        except OSError:  # no room / read-only: the map still works, it is just not kept
            tmp.unlink(missing_ok=True)
        m.cache_tag = path.name
        return m
    m.cache_tag = path.name
    rng = random.Random(seed)
    for sid in getattr(m, "_sig_draws", ()):
        off = rng.uniform(0.0, 90.0)
        if sid in m.signals:
            m.signals[sid].offset = off
    return m
