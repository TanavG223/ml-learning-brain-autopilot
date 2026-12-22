"""Procedural divided highway: 3 lanes each way, on-ramps with accel lanes, exits with decel lanes."""
from __future__ import annotations

import math

import numpy as np

from ..geometry import Polyline, smoothstep5
from ..roadmap import MPH, Destination, Lane, RoadMap

LANE_W = 3.6
MEDIAN = 3.0
AMP, PERIOD = 60.0, 1600.0
LENGTH = 4200.0
BOUNDS = [0, 400, 650, 950, 1200, 1700, 1950, 2350, 2600, 3000, 3250, 3550, 3800, LENGTH]
AUX = {1: "on", 3: "off", 5: "on", 7: "off", 9: "on", 11: "off"}  # segment index -> aux lane type
EXIT_NAMES = {3: "Exit 12 – Maple Rd", 7: "Exit 14 – Route 9", 11: "Exit 17 – Airport Blvd"}
ON_NAMES = {1: "Lincoln Ave on-ramp", 5: "Harbor Dr on-ramp", 9: "Mill St on-ramp"}
ROAD = "Interstate (sim)"


def _center(x, amp=AMP, y0=0.0):
    x = np.asarray(x, float)
    y = y0 + amp * np.sin(2 * math.pi * x / PERIOD)
    dy = amp * 2 * math.pi / PERIOD * np.cos(2 * math.pi * x / PERIOD)
    h = np.arctan2(dy, np.ones_like(dy))
    return np.stack([x, y], 1), h


def _offset_line(xs, off, amp=AMP, y0=0.0):
    """Points at lateral offset `off` (positive = right of eastbound direction)."""
    c, h = _center(xs, amp, y0)
    return c + off * np.stack([np.sin(h), -np.cos(h)], 1)


def lane_off(k):
    return MEDIAN + LANE_W / 2 + LANE_W * k


def build_highway(seed: int = 0, amp: float = AMP, y0: float = 0.0, name: str = "highway") -> RoadMap:
    m = RoadMap(name)

    def center(x):  # noqa: F811 - shadow module helper with this map's shape
        return _center(x, amp, y0)

    def offset_line(xs, off):  # noqa: F811
        return _offset_line(xs, off, amp, y0)

    limit = 65 * MPH
    ramp_limit = 40 * MPH
    nseg = len(BOUNDS) - 1
    ids = {}
    for si in range(nseg):
        a, b = BOUNDS[si], BOUNDS[si + 1]
        xs = np.arange(a, b + 1e-6, 2.0)
        if xs[-1] < b:
            xs = np.append(xs, b)
        ks = [0, 1, 2] + ([3] if si in AUX else [])
        for k in ks:
            lid = f"hw:{si}:{k}"
            ln = Lane(lid, Polyline(offset_line(xs, lane_off(k))), LANE_W, "drive", ROAD, limit)
            if k == 3:
                ln.aux = AUX[si]
                if ln.aux == "off":
                    ln.exit_name = EXIT_NAMES[si]
            m.add_lane(ln)
            ids[(si, k)] = lid
        for k in (1, 2):
            m.lanes[ids[(si, k)]].left = ids[(si, k - 1)]
            m.lanes[ids[(si, k - 1)]].right = ids[(si, k)]
        if si in AUX:
            aux = m.lanes[ids[(si, 3)]]
            aux.left = ids[(si, 2)]
            if AUX[si] == "off":
                m.lanes[ids[(si, 2)]].right = aux.id
            else:
                m.lanes[ids[(si, 2)]].right = None
    for si in range(nseg - 1):
        for k in (0, 1, 2):
            m.link(ids[(si, k)], ids[(si + 1, k)])
    m.spawn_lanes += [ids[(0, k)] for k in (0, 1, 2)]

    ramp_len = 260.0
    for si, typ in AUX.items():
        a, b = BOUNDS[si], BOUNDS[si + 1]
        t = np.linspace(0.0, 1.0, 140)
        if typ == "on":
            xs = a - ramp_len * (1 - t)
            offs = lane_off(3) + 55.0 * (1 - smoothstep5(t))
            rid = f"ramp_on_{si}"
            name = ON_NAMES[si]
        else:
            xs = b + ramp_len * t
            offs = lane_off(3) + 55.0 * smoothstep5(t)
            rid = f"ramp_off_{si}"
            name = EXIT_NAMES[si]
        c, h = center(xs)
        pts = c + offs[:, None] * np.stack([np.sin(h), -np.cos(h)], 1)
        ln = Lane(rid, Polyline(pts), LANE_W, "ramp", name, ramp_limit)
        ln.lc_ok_until = -1.0
        if typ == "off":
            ln.exit_name = name
        m.add_lane(ln)
        if typ == "on":
            m.link(rid, ids[(si, 3)])
            m.spawn_lanes.append(rid)
        else:
            m.link(ids[(si, 3)], rid)
            m.destinations.append(Destination(f"d_exit_{si}", name, rid, ln.length - 15.0))
    # end of highway destination (middle lane, near end)
    last = ids[(nseg - 1, 1)]
    m.destinations.append(Destination("d_end", "End of highway (downtown)", last, m.lanes[last].length - 30.0))

    # westbound: 3 lanes, no ramps, traffic only
    xs = np.arange(LENGTH, -1e-6, -2.0)
    for k in range(3):
        lid = f"hw_w:{k}"
        pts = offset_line(xs, -lane_off(k))
        m.add_lane(Lane(lid, Polyline(pts), LANE_W, "drive", ROAD + " WB", limit))
        m.spawn_lanes.append(lid)
    for k in (1, 2):
        m.lanes[f"hw_w:{k}"].left = f"hw_w:{k - 1}"
        m.lanes[f"hw_w:{k - 1}"].right = f"hw_w:{k}"

    # ---- render data
    def band(x0, x1, o0, o1, step=10.0):
        xs = np.arange(x0, x1 + 1e-6, step)
        if xs[-1] < x1:
            xs = np.append(xs, x1)
        p0 = offset_line(xs, o0)
        p1 = offset_line(xs, o1)
        return np.round(np.vstack([p0, p1[::-1]]), 2).tolist()

    def line(x0, x1, o, step=10.0):
        xs = np.arange(x0, x1 + 1e-6, step)
        if xs[-1] < x1:
            xs = np.append(xs, x1)
        return np.round(offset_line(xs, o), 2).tolist()

    outer = MEDIAN + 3 * LANE_W
    surfaces = [{"kind": "grass", "poly": [[-100, y0 - 300], [LENGTH + 100, y0 - 300], [LENGTH + 100, y0 + 300], [-100, y0 + 300]]},
                {"kind": "median", "poly": band(0, LENGTH, -MEDIAN, MEDIAN)},
                {"kind": "road", "poly": band(0, LENGTH, MEDIAN, outer + 1.0)},
                {"kind": "road", "poly": band(0, LENGTH, -(outer + 1.0), -MEDIAN)}]
    marks = [{"pts": line(0, LENGTH, MEDIAN), "color": "yellow", "style": "solid"},
             {"pts": line(0, LENGTH, -MEDIAN), "color": "yellow", "style": "solid"}]
    for k in (1, 2):
        o = MEDIAN + LANE_W * k
        marks.append({"pts": line(0, LENGTH, o), "color": "white", "style": "dashed"})
        marks.append({"pts": line(0, LENGTH, -o), "color": "white", "style": "dashed"})
    marks.append({"pts": line(0, LENGTH, -outer), "color": "white", "style": "solid"})
    # eastbound outer edge: solid except along aux lanes
    edge_x = [0.0]
    for si in sorted(AUX):
        edge_x += [BOUNDS[si], BOUNDS[si + 1]]
    edge_x.append(LENGTH)
    for i in range(0, len(edge_x), 2):
        if edge_x[i + 1] > edge_x[i]:
            marks.append({"pts": line(edge_x[i], edge_x[i + 1], outer), "color": "white", "style": "solid"})
    for si in AUX:
        a, b = BOUNDS[si], BOUNDS[si + 1]
        surfaces.append({"kind": "road", "poly": band(a, b, outer, outer + LANE_W + 1.0, 5.0)})
        marks.append({"pts": line(a, b, outer, 5.0), "color": "white", "style": "dashed"})
        marks.append({"pts": line(a, b, outer + LANE_W, 5.0), "color": "white", "style": "solid"})
    for lid, ln in m.lanes.items():
        if ln.kind == "ramp":
            p = ln.poly
            left = p.pts + (-(ln.width / 2 + 0.5)) * np.stack([np.sin(p.hv), -np.cos(p.hv)], 1)
            right = p.pts + (ln.width / 2 + 0.5) * np.stack([np.sin(p.hv), -np.cos(p.hv)], 1)
            surfaces.append({"kind": "ramp", "poly": np.round(np.vstack([left, right[::-1]]), 2).tolist()})
            marks.append({"pts": np.round(left[::3], 2).tolist(), "color": "white", "style": "solid"})
            marks.append({"pts": np.round(right[::3], 2).tolist(), "color": "white", "style": "solid"})
    labels = []
    for x in (200, 1500, 2800, 4000):
        c, h = center([x])
        labels.append({"text": ROAD, "x": round(float(c[0, 0]), 2), "y": round(float(c[0, 1]), 2),
                       "heading": round(float(h[0]), 4)})
    for lid, ln in m.lanes.items():
        if ln.kind == "ramp":
            x, y, h = ln.poly.at(ln.length / 2)
            labels.append({"text": ln.road, "x": round(float(x), 2), "y": round(float(y), 2),
                           "heading": round(float(h), 4)})
    m.render = {"surfaces": surfaces, "marks": marks, "stoplines": [], "labels": labels}
    m.bounds = (-50.0, y0 - 150.0, LENGTH + 50.0, y0 + 150.0)
    m.finalize()
    return m
