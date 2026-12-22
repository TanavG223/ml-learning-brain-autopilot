"""Queen City: a designed city in the mould of Uptown Charlotte, drawn by this file instead of imported.

Why it exists: an imported city carries whatever the survey got wrong (carriageways drawn on top of each
other, lane counts that change mid-block, ramps that start in the middle of a lane), and every such flaw
shows up as a car driving through another or a kerb with a kink in it. Here every road is laid out from a
few numbers, so the geometry is right by construction and can be checked exhaustively:

  * a downtown grid of 130 m blocks: two-way main streets (Tryon, Trade), one-way pairs (College / Church,
    4th / 5th), minor streets with all-way stops, a ring boulevard round it
  * the inner loop freeway (I-277: Brookshire, the east leg, Belk) run clockwise round downtown, three lanes
    each way, on bridges over the streets it has ramps to and under the streets it has none with
  * the interstate (I-77) down the west side, four lanes each way
  * a full cloverleaf where Brookshire crosses I-77 (four loops, weaving lanes over the bridge), a trumpet
    where Belk ends at I-77 (an exit-only lane, a lane drop, a loop and a flyover), and four diamond
    interchanges with ramp signals
  * outer streets, overpasses, a lake with a causeway bridge

Everything is laid out in a local frame (u east, v north, metres, origin at Trade & Tryon) and then turned
by ROT so that nothing in the world is axis-aligned, like Charlotte's own grid.

The output is an OpenStreetMap file, so the same builder (sim/maps/osm.py) turns it into lanes, turn paths,
signals, crosswalks, sidewalks and bridges as for any other city. Two things an .osm file cannot say are
added: a way is drawn where its lanes really are (not on a shared centre line), and is tied to its junction
node by a first / last "stub" segment (`fsd:stub`), so lanes carry straight on across a lane addition, a
lane drop or a ramp join.

    python -m sim.maps.queen_city          # write datasets/osm/queen_city.osm (+ buildings, areas)
"""
from __future__ import annotations

import hashlib
import html
import json
import math
import random
from pathlib import Path as _FsPath

import numpy as np

ROOT = _FsPath(__file__).resolve().parents[2]
OSM_DIR = ROOT / "datasets" / "osm"
NAME = "queen_city"
LAT0, LON0 = 35.2271, -80.8431
HALF = 2200.0  # the map is a square of this half-width (m)
EARTH_R = 6371008.8
ROT = math.radians(38.0)
_DLAT = round(math.degrees(HALF / EARTH_R), 5)
_DLON = round(_DLAT / math.cos(math.radians(LAT0)), 5)
BBOX = (LAT0 - _DLAT, LON0 - _DLON, LAT0 + _DLAT, LON0 + _DLON)  # south, west, north, east

WF, WA, WT = 3.65, 3.5, 3.4  # lane widths the builder gives freeways / arterials / minor streets
MED = 8.0  # freeway median (m)
GAP = 6.0  # a ramp's own lane starts this far past its junction node (the builder's setback there)
ACC, DEC = 220.0, 160.0  # acceleration / deceleration lane lengths (m)
INNER, OUTER = "I-277 Inner Loop", "I-277 Outer Loop"  # clockwise / anticlockwise round downtown
RL = 950.0  # the loop's legs are this far from the centre
RC = 300.0  # ...and its corners have this radius
X77 = -950.0  # I-77


# ----------------------------------------------------------------------------- geometry
def unit(h):
    return np.array([math.cos(h), math.sin(h)])


def right(h):
    return np.array([math.sin(h), -math.cos(h)])


class Path:
    """A sampled line with arc length."""

    def __init__(self, pts):
        p = np.asarray(pts, float)
        keep = np.ones(len(p), bool)
        keep[1:] = np.hypot(*np.diff(p, axis=0).T) > 1e-6
        self.p = p[keep]
        d = np.diff(self.p, axis=0)
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
        self.L = float(self.s[-1])
        hd = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        self.h = np.empty(len(self.p))
        self.h[0], self.h[-1] = hd[0], hd[-1]
        if len(hd) > 1:
            self.h[1:-1] = 0.5 * (hd[:-1] + hd[1:])

    def at(self, s):
        s = min(max(float(s), 0.0), self.L)
        return (np.array([np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])]),
                float(np.interp(s, self.s, self.h)))

    def cut(self, a, b):
        a, b = max(float(a), 0.0), min(float(b), self.L)
        mid = self.p[(self.s > a + 1e-6) & (self.s < b - 1e-6)]
        return Path(np.vstack([self.at(a)[0], mid, self.at(b)[0]]))

    def offset(self, d):
        """The line d metres to the right (left if negative)."""
        return Path(self.p + d * np.stack([np.sin(self.h), -np.cos(self.h)], 1))

    def rev(self):
        return Path(self.p[::-1])

    def project(self, q):
        """Arc length of the point of the line nearest to q."""
        q = np.asarray(q, float)
        a, b = self.p[:-1], self.p[1:]
        ab = b - a
        t = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
        c = a + ab * t[:, None]
        i = int(np.argmin(np.hypot(c[:, 0] - q[0], c[:, 1] - q[1])))
        return float(self.s[i] + t[i] * (self.s[i + 1] - self.s[i]))

    def dist(self, q):
        s = self.project(q)
        return float(np.hypot(*(self.at(s)[0] - np.asarray(q, float))))


def line(a, b, step=6.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(math.ceil(float(np.hypot(*(b - a))) / step)) + 1)
    return Path(a + (b - a) * np.linspace(0.0, 1.0, n)[:, None])


def arc(c, r, a0, a1, step=2.0):
    """Circular arc about c from angle a0 to a1 (radians; a1 < a0 = clockwise)."""
    n = max(6, int(math.ceil(abs(a1 - a0) * r / step)) + 1)
    a = np.linspace(a0, a1, n)
    return Path(np.asarray(c, float) + r * np.stack([np.cos(a), np.sin(a)], 1))


def bez(p0, h0, p1, h1, k=0.40, step=3.0):
    """Smooth curve leaving p0 on heading h0 and arriving at p1 on heading h1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = float(np.hypot(*(p1 - p0)))
    c0, c1 = p0 + k * d * unit(h0), p1 - k * d * unit(h1)
    t = np.linspace(0.0, 1.0, max(8, int(d / step) + 1))[:, None]
    return Path((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t ** 2 * c1 + t ** 3 * p1)


def join(*paths):
    return Path(np.vstack([p.p for p in paths]))


def fillet(pts, radius):
    """Straight legs through pts with every corner rounded to `radius` (a number, or one per corner)."""
    pts = [np.asarray(p, float) for p in pts]
    out = [pts[0][None, :]]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        u1, u2 = (b - a) / np.hypot(*(b - a)), (c - b) / np.hypot(*(c - b))
        turn = math.atan2(u1[0] * u2[1] - u1[1] * u2[0], float(u1 @ u2))
        r = radius[i - 1] if isinstance(radius, (list, tuple)) else radius
        if abs(turn) < 1e-3 or r <= 0:
            out.append(b[None, :])
            continue
        t = r * math.tan(abs(turn) / 2)
        t = min(t, (1.0 if i == 1 else 0.49) * float(np.hypot(*(b - a))),
                (1.0 if i == len(pts) - 2 else 0.49) * float(np.hypot(*(c - b))))
        r = t / math.tan(abs(turn) / 2)
        p_in = b - u1 * t
        n = np.array([-u1[1], u1[0]]) * (1.0 if turn > 0 else -1.0)  # towards the centre
        ctr = p_in + n * r
        a0 = math.atan2(*(p_in - ctr)[::-1])
        out.append(arc(ctr, r, a0, a0 + turn).p)
    out.append(pts[-1][None, :])
    p = np.vstack(out)
    dense = [p[0][None, :]]
    for i in range(len(p) - 1):
        d = float(np.hypot(*(p[i + 1] - p[i])))
        k = max(1, int(math.ceil(d / 6.0)))
        dense.append(p[i] + (p[i + 1] - p[i]) * (np.arange(1, k + 1) / k)[:, None])
    return Path(np.vstack(dense))


# ----------------------------------------------------------------------------- the network being drawn
class Net:
    def __init__(self):
        self.xy: dict[int, tuple[float, float]] = {}
        self.shared: dict[tuple, int] = {}
        self.ways: list[tuple[list[int], dict]] = []
        self.signals: set[int] = set()
        self.pois: list[tuple[str, str, str, tuple]] = []
        self.free: list[tuple[Path, float, int, str]] = []  # (centre line, half width, level, what): grade-separated roadways
        self._id = 1000

    def _new(self, p):
        self._id += 1
        self.xy[self._id] = (float(p[0]), float(p[1]))
        return self._id

    def jn(self, p):
        """The junction node at p (one per place: ways that name it are joined there)."""
        k = (round(float(p[0]), 2), round(float(p[1]), 2))
        if k not in self.shared:
            self.shared[k] = self._new(p)
        return self.shared[k]

    def way(self, seq, tags, stub=""):
        """seq: junction node ids and / or points (each point becomes a node of this way alone)."""
        refs = []
        for x in seq:
            if isinstance(x, (int, np.integer)):
                refs.append(int(x))
            else:
                x = np.asarray(x, float)
                if x.ndim == 2:
                    refs += [self._new(q) for q in x]
                else:
                    refs.append(self._new(x))
        t = {k: str(v) for k, v in tags.items() if v is not None}
        if stub:
            t["fsd:stub"] = stub
        self.ways.append((refs, t))

    def poi(self, name, key, val, p):
        self.pois.append((name, key, val, (float(p[0]), float(p[1]))))


def _lvl(tags, layer):
    return {**tags, **({"bridge": "yes", "layer": layer} if layer else {})}


class Carriage:
    """One direction of a freeway. `path` is the centre of its n through lanes in the direction of travel.
    Ramps join and leave on the right: an on-ramp brings an acceleration lane that runs on for ACC and then
    ends; an off-ramp is led up to by a deceleration lane DEC long. Where the two would nearly meet they
    are one lane (a weaving section). The through lanes never move sideways."""

    def __init__(self, net: Net, name, ref, path: Path, n, mph, start=None, end=None):
        self.net, self.name, self.ref, self.path, self.n, self.mph = net, name, ref, path, n, mph
        self.start, self.end = start, end  # junction nodes a hand-drawn section hands over at (or None)
        self.ev: list[tuple[float, str, int, float]] = []  # (station, on|off, node, lane length)
        self.spans: list[tuple[float, float, int]] = []  # (from, to, layer): on a bridge
        self.rline = path.offset((n / 2 + 0.5) * WF)  # centre of the lane a ramp joins or leaves by

    def station(self, q):
        return self.path.project(q)

    def off_ramp(self, s, dec=DEC):
        """A ramp leaves at station s: (junction node, where its own lane starts, heading)."""
        nd = self.net.jn(self.path.at(s)[0])
        self.ev.append((float(s), "off", nd, dec))
        p, h = self.rline.at(self.rline.project(self.path.at(s + GAP)[0]))
        return nd, p, h

    def on_ramp(self, s, acc=ACC):
        """A ramp joins at station s: (junction node, where its own lane ends, heading)."""
        nd = self.net.jn(self.path.at(s)[0])
        self.ev.append((float(s), "on", nd, acc))
        p, h = self.rline.at(self.rline.project(self.path.at(s - GAP)[0]))
        return nd, p, h

    def bridge(self, s0, s1, layer=1):
        self.spans.append((float(s0), float(s1), layer))

    def build(self):
        net, L = self.net, self.path.L
        ons = sorted(s for s, k, _, _ in self.ev if k == "on")
        offs = sorted(s for s, k, _, _ in self.ev if k == "off")
        aux = []  # [from, to, starts as a lane that opens up, ends as a lane that runs out]
        for s, k, _, ln in self.ev:
            if k == "on":
                e = min(s + ln, L)
                nxt = [o for o in offs if s < o < e + 1.0]
                # (a weave: the lane the ramp brings is the lane the next exit takes away)
                aux.append([s, nxt[0], False, False] if nxt else [s, e, False, True])
            else:
                a = max(s - ln, 0.0)
                prv = [o for o in ons if a - 1.0 < o < s]
                aux.append([prv[-1], s, False, False] if prv else [a, s, True, False])
        merged = []
        for a, b, fa, fb in sorted(aux):
            if merged and a < merged[-1][1] - 1.0:  # they overlap: one lane (a weave seen from both its ramps)
                if b > merged[-1][1]:
                    merged[-1][1], merged[-1][3] = b, fb
                continue
            if merged and merged[-1][3] and fa and a - merged[-1][1] < 60.0:
                # an acceleration lane that would end just as the next deceleration lane begins: one lane
                merged[-1][1], merged[-1][3] = max(b, merged[-1][1]), fb
            else:
                merged.append([a, b, fa, fb])
        merged = [m[:2] for m in merged]
        self.aux = merged
        for s, k, _, _ in self.ev:
            for a, b in merged:
                if a + 1.0 < s < b - 1.0:
                    raise ValueError(f"{self.name}: the {k}-ramp at station {s:.0f} is in the middle of the ramp lane "
                                     f"{a:.0f}-{b:.0f} (it would need a second one)")
        node_at = {round(s, 2): nd for s, _, nd, _ in self.ev}
        cuts = {0.0, L} | {s for s, *_ in self.ev}
        for a, b in merged:
            cuts |= {a, b}
        for a, b, _ in self.spans:
            cuts |= {max(a, 0.0), min(b, L)}
        cuts = sorted(cuts)
        keep = [cuts[0]]
        for c in cuts[1:]:
            if c - keep[-1] < 0.5:
                continue
            if c - keep[-1] < 24.0:
                raise ValueError(f"{self.name}: two changes {c - keep[-1]:.1f} m apart at station {c:.0f}")
            keep.append(c)
        cuts = keep
        for a, b in zip(cuts[:-1], cuts[1:]):
            mid = (a + b) / 2
            wide = any(x - 1e-6 <= a and b <= y + 1e-6 for x, y in merged)
            N = self.n + (1 if wide else 0)
            layer = next((ly for x, y, ly in self.spans if x - 1e-6 <= mid <= y + 1e-6), 0)
            ln = self.path.cut(a, b).offset((N - self.n) / 2 * WF)
            self.net.free.append((ln, N * WF / 2 + 1.5, layer, self.name))
            na = self.start if a == 0.0 else node_at.get(round(a, 2), None)
            nb = self.end if b == L else node_at.get(round(b, 2), None)
            if na is None and a != 0.0:
                na = net.jn(self.path.at(a)[0])
            if nb is None and b != L:
                nb = net.jn(self.path.at(b)[0])
            seq = ([na] if na is not None else []) + [ln.p] + ([nb] if nb is not None else [])
            tags = _lvl({"highway": "motorway", "oneway": "yes", "lanes": N, "maxspeed": f"{self.mph} mph",
                         "name": self.name, "ref": self.ref}, layer)
            net.way(seq, tags, ("a" if na is not None else "") + ("b" if nb is not None else ""))


def ramp(net: Net, name, path: Path, a, b, mph, stub, spans=(), lanes=1, hw="motorway_link"):
    """A ramp along `path` from junction node a to junction node b. `stub`: which ends are tied to their
    node by a stub (a freeway join) rather than ending on it (a street junction). spans: (from, to, layer)."""
    cuts = sorted({0.0, path.L} | {x for s in spans for x in s[:2]})
    nodes = [a] + [net.jn(path.at(c)[0]) for c in cuts[1:-1]] + [b]
    for i, (c0, c1) in enumerate(zip(cuts[:-1], cuts[1:])):
        mid = (c0 + c1) / 2
        layer = next((ly for x, y, ly in spans if x <= mid <= y), 0)
        seg = path.cut(c0, c1)
        net.free.append((seg, lanes * WF / 2 + 1.5, layer, name))
        first, last = i == 0, i == len(cuts) - 2
        pts = seg.p
        st = ""
        if first and "a" in stub:
            st += "a"
        elif not first or "a" not in stub:
            pts = pts[1:]  # this piece starts ON its node
        if last and "b" in stub:
            st += "b"
        else:
            pts = pts[:-1]
        net.way([nodes[i], pts, nodes[i + 1]],
                _lvl({"highway": hw, "oneway": "yes", "lanes": lanes, "maxspeed": f"{mph} mph", "name": name}, layer), st)


# ----------------------------------------------------------------------------- streets
RANK = {"primary": 3, "secondary": 2, "tertiary": 1, "residential": 0}


class Streets:
    """Surface streets given as lines: wherever two meet there is a junction, wherever one crosses a
    freeway roadway that is not on a bridge there, the street goes over it."""

    def __init__(self, net: Net):
        self.net = net
        self.S: list[dict] = []
        self.at: dict[int, set] = {}  # junction node -> streets through it
        self.plain: set[int] = set()  # nodes where one street simply carries on as another

    def add(self, name, pts, hw="tertiary", fwd=1, bwd=1, mph=25, rad=0.0, signal=None):
        """bwd=0: one way, in the order the points are given."""
        path = fillet(pts, rad) if len(pts) > 2 else line(pts[0], pts[1])
        self.S.append({"name": name, "path": path, "hw": hw, "fwd": fwd, "bwd": bwd, "mph": mph, "forced": [],
                       "spans": [], "signal": signal})
        return len(self.S) - 1

    def find(self, name):
        return next(i for i, s in enumerate(self.S) if s["name"] == name)

    def force(self, name, pt, signal=True):
        """A junction node on a street where something that is not a street (a ramp) meets it."""
        i = self.find(name) if isinstance(name, str) else name
        nd = self.net.jn(pt)
        st = self.S[i]
        assert st["path"].dist(pt) < 0.05, (st["name"], pt)
        st["forced"].append((st["path"].project(pt), nd))
        self.at.setdefault(nd, set()).add(i)
        if signal:
            self.net.signals.add(nd)
        return nd

    def join(self, a, b):
        """Street a's end is street b's start: one road under two names."""
        i, j = self.find(a), self.find(b)
        pt = self.S[i]["path"].p[-1]
        assert float(np.hypot(*(self.S[j]["path"].p[0] - pt))) < 0.05, (a, b)
        nd = self.net.jn(pt)
        self.S[i]["forced"].append((self.S[i]["path"].L, nd))
        self.S[j]["forced"].append((0.0, nd))
        self.plain.add(nd)

    def _meet(self):
        S = self.S
        for i in range(len(S)):
            P = S[i]["path"].p
            a, r = P[:-1], P[1:] - P[:-1]
            for j in range(i + 1, len(S)):
                Q = S[j]["path"].p
                if (P[:, 0].max() < Q[:, 0].min() - 1 or Q[:, 0].max() < P[:, 0].min() - 1
                        or P[:, 1].max() < Q[:, 1].min() - 1 or Q[:, 1].max() < P[:, 1].min() - 1):
                    continue
                c, q = Q[:-1], Q[1:] - Q[:-1]
                den = r[:, None, 0] * q[None, :, 1] - r[:, None, 1] * q[None, :, 0]
                ok = np.abs(den) > 1e-9
                den = np.where(ok, den, 1.0)
                dx, dy = c[None, :, 0] - a[:, None, 0], c[None, :, 1] - a[:, None, 1]
                t = (dx * q[None, :, 1] - dy * q[None, :, 0]) / den
                u = (dx * r[:, None, 1] - dy * r[:, None, 0]) / den
                eps = 1e-6
                hit = ok & (t >= -eps) & (t <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)
                for k, m in zip(*np.nonzero(hit)):
                    pt = a[k] + r[k] * min(max(t[k, m], 0.0), 1.0)
                    nd = self.net.jn(pt)
                    if nd in self.plain:
                        continue
                    for idx in (i, j):
                        s = S[idx]["path"].project(pt)
                        if all(abs(s - s0) > 0.5 for s0, _ in S[idx]["forced"]):
                            S[idx]["forced"].append((s, nd))
                        self.at.setdefault(nd, set()).add(idx)

    def _bridges(self):
        """Every crossing of a street and a freeway roadway is on two levels: where the roadway is not on a
        bridge there, the street is."""
        for st in self.S:
            P = st["path"]
            hits = []
            for fp, half, layer, what in self.net.free:
                A, B = P.p, fp.p
                if (A[:, 0].max() < B[:, 0].min() or B[:, 0].max() < A[:, 0].min()
                        or A[:, 1].max() < B[:, 1].min() or B[:, 1].max() < A[:, 1].min()):
                    continue
                a, r = A[:-1], A[1:] - A[:-1]
                c, q = B[:-1], B[1:] - B[:-1]
                den = r[:, None, 0] * q[None, :, 1] - r[:, None, 1] * q[None, :, 0]
                ok = np.abs(den) > 1e-9
                den = np.where(ok, den, 1.0)
                dx, dy = c[None, :, 0] - a[:, None, 0], c[None, :, 1] - a[:, None, 1]
                t = (dx * q[None, :, 1] - dy * q[None, :, 0]) / den
                u = (dx * r[:, None, 1] - dy * r[:, None, 0]) / den
                hit = ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
                for k, m in zip(*np.nonzero(hit)):
                    s = float(P.s[k] + t[k, m] * (P.s[k + 1] - P.s[k]))
                    if any(abs(s - s0) < 1.0 for s0, _ in st["forced"]):
                        continue  # a ramp that ends at this street (its junction), not one that crosses it
                    if layer == 0:
                        hits.append((s, half, what))
            hits.sort()
            groups = []
            for s, half, what in hits:
                if groups and s - groups[-1][1] < 70.0:
                    groups[-1][1] = s
                    groups[-1][2] = max(groups[-1][2], half)
                else:
                    groups.append([s, s, half])
            for s0, s1, half in groups:
                st["spans"].append((s0 - half - 6.0, s1 + half + 6.0, 1))

    def build(self):
        net = self.net
        self._meet()
        self._bridges()
        for i, st in enumerate(self.S):
            P = st["path"]
            cuts = sorted({0.0, P.L} | {x for sp in st["spans"] for x in sp[:2]})
            for s0, _, in [(s, n) for s, n in st["forced"]]:
                for a, b, _ in st["spans"]:
                    if a - 20.0 < s0 < b + 20.0:
                        raise ValueError(f"{st['name']}: a junction at {s0:.0f} m is on / next to its bridge {a:.0f}-{b:.0f}")
            forced = sorted(st["forced"])
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                mid = (c0 + c1) / 2
                layer = next((ly for a, b, ly in st["spans"] if a <= mid <= b), 0)
                seq = []
                if c0 > 0.0 and not any(abs(s - c0) < 0.5 for s, _ in forced):
                    seq.append(net.jn(P.at(c0)[0]))
                stops = [(s, nd) for s, nd in forced if c0 - 0.5 <= s <= c1 + 0.5]
                at_s = c0
                if not seq and not (stops and abs(stops[0][0] - c0) < 0.5):
                    seq.append(P.at(c0)[0])
                for s, nd in stops:
                    inner = P.p[(P.s > at_s + 0.5) & (P.s < s - 0.5)]
                    if len(inner):
                        seq.append(inner)
                    seq.append(nd)
                    at_s = s
                inner = P.p[(P.s > at_s + 0.5) & (P.s < c1 - 0.5)]
                if len(inner):
                    seq.append(inner)
                if not (stops and abs(stops[-1][0] - c1) < 0.5):
                    seq.append(net.jn(P.at(c1)[0]) if c1 < P.L else P.at(c1)[0])
                tags = {"highway": st["hw"], "name": st["name"], "maxspeed": f"{st['mph']} mph"}
                if st["bwd"] == 0:
                    tags.update({"oneway": "yes", "lanes": st["fwd"]})
                else:
                    tags.update({"lanes": st["fwd"] + st["bwd"], "lanes:forward": st["fwd"], "lanes:backward": st["bwd"]})
                net.way(seq, _lvl(tags, layer))
        # signals: every junction on an arterial or a one-way main street; minor streets get signs
        for nd, who in self.at.items():
            if len(who) < 2 or nd in self.plain:
                continue
            ranks = sorted((RANK[self.S[i]["hw"]] for i in who), reverse=True)
            forced = [self.S[i]["signal"] for i in who if self.S[i]["signal"] is not None]
            if (forced and all(forced)) or (not forced and ranks[0] >= 2):
                net.signals.add(nd)


# ----------------------------------------------------------------------------- interchanges
def diamond(net: Net, st: Streets, street, cross, ways, name, reach=260.0, out=75.0, mph=35, acc=ACC, dec=DEC):
    """Freeway over a street, with a ramp to and from each direction meeting the street at a signal."""
    cross = np.asarray(cross, float)
    for cw in ways:
        s0 = cw.station(cross)
        _, h = cw.path.at(s0)
        J = cross + right(h) * out
        nd = st.force(street, J)
        cw.bridge(s0 - 34.0, s0 + 34.0)
        a, p, hh = cw.off_ramp(s0 - reach, dec)
        path = bez(p, hh, J, h)
        ramp(net, f"{name} off-ramp", path, a, nd, mph, "a")
        b, p, hh = cw.on_ramp(s0 + reach, acc)
        path = bez(J, h, p, hh)
        ramp(net, f"{name} on-ramp", path, nd, b, mph, "b")


def cloverleaf(net: Net, c, xe: Carriage, xw: Carriage, yn: Carriage, ys: Carriage, name, r=55.0, clear=12.0, rho=150.0):
    """Full cloverleaf where freeway X (east-west, on the bridge) crosses freeway Y (north-south)."""
    c = np.asarray(c, float)
    dX = MED / 2 + xe.n * WF + WF / 2
    dY = MED / 2 + yn.n * WF + WF / 2
    Dd = 2.0 * (r + (r + clear) / math.sqrt(2.0))
    T = rho * math.tan(math.radians(22.5))
    for cw in (xe, xw):
        s0 = cw.station(c)
        cw.bridge(s0 - 34.0, s0 + 34.0)
    # quadrant (sx, sy): the loop and the outer ramp there, each as (from carriageway, to carriageway)
    quads = {(-1, -1): ((ys, xe), (xe, ys)), (1, -1): ((xe, yn), (yn, xe)),
             (1, 1): ((yn, xw), (xw, yn)), (-1, 1): ((xw, ys), (ys, xw))}
    for (sx, sy), ((lf, lt), (of, ot)) in quads.items():
        K = c + np.array([sx * dY, sy * dX])
        on_x, on_y = lambda t: K + np.array([sx * t, 0.0]), lambda t: K + np.array([0.0, sy * t])  # noqa: E731
        # loop: 270 degrees to the right
        A, B = (on_y(r), on_x(r)) if lf in (yn, ys) else (on_x(r), on_y(r))
        O = K + np.array([sx * r, sy * r])
        a0 = math.atan2(A[1] - O[1], A[0] - O[0])
        lp = arc(O, r, a0, a0 - 1.5 * math.pi)
        na, _, _ = lf.off_ramp(lf.station(A))
        nb, _, _ = lt.on_ramp(lt.station(B))
        ramp(net, f"{name} loop", lp.cut(GAP, lp.L - GAP), na, nb, 25, "ab")
        # outer ramp: round the outside of the loop
        A, B = (on_x(Dd + T), on_y(Dd + T)) if of in (xe, xw) else (on_y(Dd + T), on_x(Dd + T))
        k1, k2 = (on_x(Dd), on_y(Dd)) if of in (xe, xw) else (on_y(Dd), on_x(Dd))
        op = fillet([A, k1, k2, B], rho)
        na, _, _ = of.off_ramp(of.station(A))
        nb, _, _ = ot.on_ramp(ot.station(B))
        ramp(net, f"{name} ramp", op.cut(GAP, op.L - GAP), na, nb, 40, "ab")


def trumpet(net: Net, belk_in: Carriage, nb: Carriage, sb: Carriage):
    """Where the Belk Freeway ends at I-77. Westbound: the right lane is an exit-only lane to I-77 north, the
    next lane ends, and the last one crosses I-77 on a bridge and curls down to I-77 south. Eastbound: a
    loop from I-77 south climbs to the bridge and is joined by the ramp from I-77 north.
    Returns the junction node the eastbound carriageway starts from."""
    yc = -RL
    l_in = [yc + MED / 2 + (k + 0.5) * WF for k in range(3)]  # westbound lanes, median outwards (north)
    l_out = [yc - MED / 2 - (k + 0.5) * WF for k in range(3)]  # eastbound lanes, median outwards (south)
    r = 55.0
    u_nb, u_sb = nb.rline.p[0, 0], sb.rline.p[0, 0]
    x_w, x_e = X77 - 36.0, X77 + 36.0  # the bridge over I-77
    mot = {"highway": "motorway", "oneway": "yes", "maxspeed": "45 mph", "name": belk_in.name, "ref": "I-277"}
    mot_e = {**mot, "name": OUTER}
    W, S, E, N = math.pi, -math.pi / 2, 0.0, math.pi / 2
    # ---- westbound
    e_in = belk_in.end
    u0 = net.xy[e_in][0]
    # exit-only right lane -> I-77 north (a quarter circle to the right)
    rho = (u0 - GAP) - u_nb
    O = np.array([u0 - GAP, l_in[2] + rho])
    q = arc(O, rho, S, S - math.pi / 2)
    n_nb, _, _ = nb.on_ramp(nb.station(q.p[-1]))
    ramp(net, "I-277 to I-77 North", q.cut(0.0, q.L - GAP), e_in, n_nb, 40, "ab")
    # the two lanes that carry on, then one
    u_drop = u0 - 96.0
    c2 = (l_in[0] + l_in[1]) / 2
    n_drop = net.jn((u_drop, l_in[0]))
    two = line((u0 - GAP, c2), (u_drop, c2))
    net.way([e_in, two.p, n_drop], {**mot, "lanes": 2}, "ab")
    net.free.append((two, WF + 1.5, 0, "Belk"))
    n_b1, n_b2 = net.jn((x_e, l_in[0])), net.jn((x_w, l_in[0]))
    one = line((u_drop, l_in[0]), (x_e, l_in[0]))
    net.way([n_drop, one.p[1:-1], n_b1], {**mot, "lanes": 1})
    net.free.append((one, WF / 2 + 1.5, 0, "Belk"))
    br = line((x_e, l_in[0]), (x_w, l_in[0]))
    net.way([n_b1, br.p[1:-1], n_b2], _lvl({**mot, "lanes": 1}, 1))
    # down and round to I-77 south, outside the loop
    Lc = np.array([u_sb - r, l_out[0] - r])  # the loop's centre
    r2 = l_in[0] - Lc[1]
    top = np.array([Lc[0], l_in[0]])
    west = Lc + np.array([-r2, 0.0])
    m_sb = np.array([u_sb, west[1] - 300.0])
    n_sb, p_m, h_m = sb.on_ramp(sb.station(m_sb))
    fly = join(line((x_w, l_in[0]), top), arc(Lc, r2, N, N + math.pi / 2), bez(west, S, p_m, h_m))
    ramp(net, "I-277 to I-77 South", fly, n_b2, n_sb, 30, "b")
    # ---- eastbound
    A = np.array([u_sb, Lc[1]])
    n_off, _, _ = sb.off_ramp(sb.station(A))
    n_c1, n_c2 = net.jn((x_w, l_out[0])), net.jn((x_e, l_out[0]))
    lp = join(arc(Lc, r, E, E - 1.5 * math.pi), line((Lc[0], l_out[0]), (x_w, l_out[0])))
    ramp(net, "I-77 South to I-277", lp.cut(GAP, lp.L), n_off, n_c1, 25, "a")
    br = line((x_w, l_out[0]), (x_e, l_out[0]))
    net.way([n_c1, br.p[1:-1], n_c2], _lvl({**mot_e, "lanes": 1}, 1))
    # the ramp from I-77 north (a quarter circle to the right) joins as the second lane
    v_exit = -RL - 250.0
    rho = l_out[1] - v_exit
    O = np.array([u_nb + rho, v_exit])
    q = arc(O, rho, W, W - math.pi / 2)
    u_join = float(q.p[-1][0])
    n_join = net.jn((u_join, l_out[0]))
    n_nb_off, _, _ = nb.off_ramp(nb.station(q.p[0]))
    ramp(net, "I-77 North to I-277", q.cut(GAP, q.L - GAP), n_nb_off, n_join, 40, "ab")
    one = line((x_e, l_out[0]), (u_join - GAP, l_out[0]))
    net.way([n_c2, one.p[1:], n_join], {**mot_e, "lanes": 1}, "b")
    net.free.append((one, WF / 2 + 1.5, 0, "Belk"))
    u_add = u_join + 130.0
    c2 = (l_out[0] + l_out[1]) / 2
    n_add = net.jn((u_add, l_out[1]))
    two = line((u_join + GAP, c2), (u_add, c2))
    net.way([n_join, two.p, n_add], {**mot_e, "lanes": 2}, "ab")
    net.free.append((two, WF + 1.5, 0, "Belk"))
    return n_add, u_add


# ----------------------------------------------------------------------------- the city
PLACES = [  # (name, osm key, value, (u, v)): where people drive to
    ("Queen City Stadium", "leisure", "stadium", (-330, -455)), ("Spectrum Arena", "leisure", "stadium", (195, 65)),
    ("Discovery Museum", "tourism", "museum", (-65, 325)), ("Central Library", "amenity", "library", (65, 195)),
    ("Convention Center", "amenity", "conference_centre", (195, -325)), ("City Hall", "amenity", "townhall", (325, -65)),
    ("Gateway Station", "amenity", "bus_station", (-455, 65)), ("Carolinas Medical Center", "amenity", "hospital", (195, -1310)),
    ("Central Piedmont College", "amenity", "college", (585, -325)), ("Farmers Market", "amenity", "marketplace", (-585, 325)),
    ("Lakeside Park", "leisure", "park", (1560, 700)), ("Freedom Park", "leisure", "park", (815, -1380)),
    ("Plaza Midwood", "amenity", "theatre", (1560, 325)), ("NoDa Arts District", "amenity", "arts_centre", (715, 1560)),
    ("Johnson C. Smith University", "amenity", "university", (-1310, 325)), ("Wesley Heights", "amenity", "community_centre", (-1310, -325)),
    ("Dilworth", "amenity", "school", (325, -1560)), ("Belmont", "amenity", "school", (325, 1310)),
    ("Elizabeth", "amenity", "cinema", (1310, -325)), ("Lakeview", "amenity", "restaurant", (2480, 520)),
    ("LaSalle Park & Ride", "amenity", "bus_station", (-300, 1840)), ("South End", "amenity", "theatre", (-200, -1690))]
GRID = [-520.0, -390.0, -260.0, -130.0, 0.0, 130.0, 260.0, 390.0, 520.0]
RING = 650.0
LAKE = (1950.0, 760.0)  # centre of the lake (u, v)


def lake_outline(n=96):
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    rr = 1.0 + 0.16 * np.sin(2 * a + 0.6) + 0.10 * np.sin(3 * a + 1.9) + 0.06 * np.sin(5 * a)
    return np.stack([LAKE[0] + 260.0 * rr * np.cos(a), LAKE[1] + 200.0 * rr * np.sin(a)], 1)


def _inside(poly, q):
    x, y = float(q[0]), float(q[1])
    px, py = poly[:, 0], poly[:, 1]
    qx, qy = np.roll(px, 1), np.roll(py, 1)
    c = ((py > y) != (qy > y)) & (x < (qx - px) * (y - py) / np.where(qy == py, 1e-12, qy - py) + px)
    return bool(np.count_nonzero(c) % 2)


def design() -> tuple[Net, dict]:
    net = Net()
    FAR = 3200.0
    # ---- freeways
    al = join(line((-FAR, RL), (RL - RC, RL)), arc((RL - RC, RL - RC), RC, math.pi / 2, 0.0),
              line((RL, RL - RC), (RL, -(RL - RC))), arc((RL - RC, -(RL - RC)), RC, 0.0, -math.pi / 2),
              line((RL - RC, -RL), (X77, -RL)))
    off3 = MED / 2 + 1.5 * WF
    p_in = al.offset(off3)  # clockwise: the inner carriageway
    p_out = al.offset(-off3).rev()
    u_in_end = -700.0
    s_end = p_in.project((u_in_end, -RL + off3))
    belk_end = net.jn(p_in.at(s_end)[0])
    loop_in = Carriage(net, INNER, "I-277", p_in.cut(0.0, s_end), 3, 55, end=belk_end)
    a77 = line((X77, -FAR), (X77, FAR))
    off4 = MED / 2 + 2 * WF
    nb = Carriage(net, "I-77 North", "I-77", a77.offset(off4), 4, 65)
    sb = Carriage(net, "I-77 South", "I-77", a77.offset(-off4).rev(), 4, 65)
    n_add, u_add = trumpet(net, loop_in, nb, sb)
    s_start = p_out.project((u_add, -RL - off3))
    loop_out = Carriage(net, OUTER, "I-277", p_out.cut(s_start, p_out.L), 3, 55, start=n_add)
    cloverleaf(net, (X77, RL), loop_in, loop_out, nb, sb, "I-77 / I-277")

    # ---- streets
    st = Streets(net)
    T, R = "tertiary", "residential"
    # downtown grid
    st.add("Tryon Street", [(0, -FAR), (0, FAR)], "primary", 2, 2, 30)
    st.add("Trade Street", [(-FAR, 0), (1025, 0)], "primary", 2, 2, 30)
    st.add("Independence Boulevard", [(1025, 0), (FAR, 0)], "primary", 3, 3, 40)
    st.add("College Street", [(130, -RING), (130, RING)], "secondary", 3, 0, 30)  # one way north
    st.add("Church Street", [(-130, RING), (-130, -RING)], "secondary", 3, 0, 30)  # one way south
    st.add("4th Street", [(-RING, -130), (RING, -130)], "secondary", 3, 0, 30)  # one way east
    st.add("5th Street", [(RING, 130), (-RING, 130)], "secondary", 3, 0, 30)  # one way west
    for u, nm in ((-390, "Mint Street"), (-260, "Poplar Street"), (260, "Brevard Street"), (390, "Caldwell Street")):
        st.add(nm, [(u, -RING), (u, RING)], T, 1, 1, 25)
    for v, nm in ((-390, "Stonewall Street"), (-260, "3rd Street"), (260, "6th Street"), (390, "7th Street")):
        st.add(nm, [(-RING, v), (RING, v)], T, 1, 1, 25)
    st.add("Graham Street", [(-520, -1500), (-520, 1900)], "secondary", 2, 2, 35)
    st.add("McDowell Street", [(520, -1500), (520, 1500)], "secondary", 2, 2, 35)
    CR = 60.0  # corners where one street turns into another are curves, not junctions
    st.add("9th Street", [(1500, 520), (-1500 + CR, 520)], "secondary", 2, 2, 35)
    st.add("Morehead Street", [(-1500 + CR, -520), (1500, -520)], "secondary", 2, 2, 35)
    # the ring boulevard round downtown: four streets, four curved corners
    st.add("Cedar Street", [(-RING, -RING + CR), (-RING, RING), (-RING + CR, RING)], "secondary", 2, 2, 30, rad=CR)
    st.add("12th Street", [(-RING + CR, RING), (RING, RING), (RING, RING - CR)], "secondary", 2, 2, 30, rad=CR)
    st.add("Kings Drive", [(RING, RING - CR), (RING, -RING), (RING - CR, -RING)], "secondary", 2, 2, 30, rad=CR)
    st.add("Carson Boulevard", [(RING - CR, -RING), (-RING, -RING), (-RING, -RING + CR)], "secondary", 2, 2, 30, rad=CR)
    for a, b in (("Cedar Street", "12th Street"), ("12th Street", "Kings Drive"), ("Kings Drive", "Carson Boulevard"),
                 ("Carson Boulevard", "Cedar Street")):
        st.join(a, b)
    # west of I-77
    st.add("Berryhill Road", [(-1500 + CR, 520), (-1500, 520), (-1500, -520), (-1500 + CR, -520)], "secondary", 2, 2, 35, rad=CR)
    st.join("9th Street", "Berryhill Road")
    st.join("Berryhill Road", "Morehead Street")
    st.add("Summit Avenue", [(-1250, -520), (-1250, 520)], R, 1, 1, 25)
    st.add("Walnut Avenue", [(-1500, 260), (-1250, 260)], R, 1, 1, 25)
    st.add("Grandin Road", [(-1500, -260), (-1250, -260)], R, 1, 1, 25)
    # north
    st.add("Parkwood Avenue", [(-520, 1500), (1500 - CR, 1500)], T, 1, 1, 35)
    st.add("Belmont Avenue", [(-520, 1250), (1500, 1250)], R, 1, 1, 25)
    st.add("Davidson Street", [(260, 1250), (260, 1900)], R, 1, 1, 25)
    st.add("Alexander Street", [(780, 1250), (780, 1900), (260, 1900)], R, 1, 1, 25, rad=CR)
    st.add("Pegram Street", [(1040, 1250), (1040, 1500)], R, 1, 1, 25)
    st.add("Seigle Avenue", [(-260, 1250), (-260, 1500)], R, 1, 1, 25)
    st.add("LaSalle Street", [(-FAR, 1900), (260, 1900)], "secondary", 2, 2, 35)
    # east
    st.add("Eastway Drive", [(1500 - CR, 1500), (1500, 1500), (1500, -520)], T, 1, 1, 35, rad=CR)
    st.join("Parkwood Avenue", "Eastway Drive")
    st.add("Hawthorne Lane", [(1250, -520), (1250, 1250)], R, 1, 1, 25)
    st.add("Central Avenue", [(1250, 260), (FAR, 260)], T, 1, 1, 35)
    st.add("Commonwealth Avenue", [(1250, -260), (1900, -260), (1900, 260)], R, 1, 1, 25, rad=CR)
    st.add("Louise Avenue", [(1250, 780), (1500, 780)], R, 1, 1, 25)
    lake = lake_outline()
    i = st.add("Lakeview Bridge Road", [(1500, 780), (2400, 780), (2550, 260)], T, 1, 1, 35, rad=160.0)
    P = st.S[i]["path"]
    wet = [float(x) for x in np.arange(0.0, P.L, 2.0) if _inside(lake, P.at(x)[0])]
    st.S[i]["spans"].append((wet[0] - 22.0, wet[-1] + 22.0, 1))  # the bridge over the lake
    st.add("Lamar Avenue", [(1250, 1040), (1500, 1040)], R, 1, 1, 25)
    # south
    st.add("Remount Road", [(-520, -1500), (1100, -1500)], T, 1, 1, 35)
    st.add("Woodlawn Road", [(1100, -1500), (FAR, -1500)], T, 1, 1, 35)
    st.add("Queens Road", [(1500, -520), (1500, -850), (1130, -1080), (1100, -1500)], T, 1, 1, 30, rad=130.0)
    st.add("Tremont Avenue", [(-520, -1250), (780, -1250), (780, -1500)], R, 1, 1, 25, rad=CR)
    st.add("Euclid Avenue", [(-260, -1250), (-260, -1500)], R, 1, 1, 25)
    st.add("Dilworth Road", [(-520, -1500), (-520, -1900), (260, -1900), (260, -1250)], R, 1, 1, 25, rad=CR)
    st.add("Clanton Road", [(-FAR, -1700), (260, -1700)], "secondary", 2, 2, 35)

    # ---- interchanges with streets (freeway over street, ramps at ground)
    diamond(net, st, "Tryon Street", (0, RL), (loop_in, loop_out), "North Tryon")
    diamond(net, st, "Tryon Street", (0, -RL), (loop_in, loop_out), "South Tryon")
    diamond(net, st, "Trade Street", (X77, 0), (nb, sb), "West Trade")
    diamond(net, st, "LaSalle Street", (X77, 1900), (nb, sb), "LaSalle", acc=260.0, dec=260.0)
    diamond(net, st, "Clanton Road", (X77, -1700), (nb, sb), "Clanton", reach=220.0, dec=220.0)
    # the east leg: Trade Street ends and Independence Boulevard begins at the outer ramp signal
    diamond(net, st, "Trade Street", (RL, 0), (loop_in,), "East Trade")
    s0 = loop_out.station((RL, 0))
    _, h = loop_out.path.at(s0)
    J = np.array([RL, 0.0]) + right(h) * 75.0
    nd = st.force("Trade Street", J)
    st.S[st.find("Independence Boulevard")]["forced"].append((0.0, nd))
    st.at.setdefault(nd, set()).add(st.find("Independence Boulevard"))
    loop_out.bridge(s0 - 34.0, s0 + 34.0)
    a, p, hh = loop_out.off_ramp(s0 - 260.0)
    ramp(net, "Independence off-ramp", bez(p, hh, J, h), a, nd, 35, "a")
    b, p, hh = loop_out.on_ramp(s0 + 260.0)
    ramp(net, "Independence on-ramp", bez(J, h, p, hh), nd, b, 35, "b")

    for cw in (loop_in, loop_out, nb, sb):
        cw.build()
    st.build()

    for nm, key, val, p in PLACES:
        net.poi(nm, key, val, p)
    extra = {"lake": lake,
             "parks": [np.array([(-378, -248), (-272, -248), (-272, -142), (-378, -142)], float),  # Romare Bearden Park
                       np.array([(142, 402), (248, 402), (248, 508), (142, 508)], float),  # First Ward Park
                       np.array([(800, -1480), (1070, -1480), (1070, -1270), (800, -1270)], float)]}  # Freedom Park
    return net, extra


# ----------------------------------------------------------------------------- checks on the drawing itself
def self_check(net: Net, half: float = HALF, world=None, far: float = 3190.0) -> list[str]:
    """Roads on one level may only meet at a junction node. Anything else is a mistake in this file."""
    world = world or _world
    segs = []
    for wi, (refs, tags) in enumerate(net.ways):
        try:
            lv = int(tags.get("layer", 0))
        except ValueError:
            lv = 0
        st = tags.get("fsd:stub", "")
        r = refs[(1 if "a" in st else 0):(len(refs) - 1 if "b" in st else len(refs))]
        for a, b in zip(r[:-1], r[1:]):
            segs.append((wi, lv, a, b))
    bad = []
    # only a street drawn to run off the map may reach its edge (it becomes a way in and out of the city),
    # and nothing may join or split close to the edge on either side of it
    for refs, tags in net.ways:
        if tags["highway"].startswith("motorway"):
            continue
        uv = np.array([net.xy[r] for r in refs])
        edge = np.max(np.abs(world(uv)), axis=1)
        if edge.max() > half - 30.0 and np.abs(uv).max() < far:
            k = int(np.argmax(edge))
            bad.append(f"{tags.get('name')} comes within {half - edge[k]:.0f} m of the map edge at ({uv[k, 0]:.0f}, {uv[k, 1]:.0f})")
    ends: dict[int, list] = {}
    for refs, tags in net.ways:
        st_ = tags.get("fsd:stub", "")
        r = refs[(1 if "a" in st_ else 0):(len(refs) - 1 if "b" in st_ else len(refs))]
        for k, nd in enumerate(r):
            for o in (k - 1, k + 1):
                if 0 <= o < len(r):
                    ends.setdefault(nd, []).append((np.array(net.xy[r[o]]) - np.array(net.xy[nd]), tags.get("name")))
    for nd, arms in ends.items():
        if len(arms) == 2:
            (a, na), (b, nb) = arms
            cosang = float(a @ b) / max(float(np.hypot(*a) * np.hypot(*b)), 1e-9)
            if cosang > -0.82:  # more than ~35 degrees off straight at a single point
                bad.append(f"{na} / {nb}: a corner with no curve at ({net.xy[nd][0]:.0f}, {net.xy[nd][1]:.0f})")
    for (u, v), nd in net.shared.items():
        inside = half - float(np.max(np.abs(world(np.array([u, v])))))
        if -20.0 < inside < 60.0:
            who = sorted({t.get("name") for refs, t in net.ways if nd in refs})
            bad.append(f"the junction of {', '.join(map(str, who))} at ({u:.0f}, {v:.0f}) is {inside:.0f} m inside the map edge")
    P = np.array([net.xy[a] for _, _, a, _ in segs])
    Q = np.array([net.xy[b] for _, _, _, b in segs])
    cell = 60.0
    grid: dict = {}
    for i in range(len(segs)):
        x0, x1 = sorted((P[i, 0], Q[i, 0]))
        y0, y1 = sorted((P[i, 1], Q[i, 1]))
        for ix in range(int(x0 // cell), int(x1 // cell) + 1):
            for iy in range(int(y0 // cell), int(y1 // cell) + 1):
                grid.setdefault((ix, iy), []).append(i)
    seen = set()
    for lst in grid.values():
        for ii in range(len(lst)):
            i = lst[ii]
            for jj in range(ii + 1, len(lst)):
                j = lst[jj]
                if (i, j) in seen or segs[i][0] == segs[j][0] or segs[i][1] != segs[j][1]:
                    continue
                seen.add((i, j))
                if {segs[i][2], segs[i][3]} & {segs[j][2], segs[j][3]}:
                    continue
                r, q = Q[i] - P[i], Q[j] - P[j]
                den = r[0] * q[1] - r[1] * q[0]
                if abs(den) < 1e-9:
                    continue
                d = P[j] - P[i]
                t = (d[0] * q[1] - d[1] * q[0]) / den
                u = (d[0] * r[1] - d[1] * r[0]) / den
                if 0.0 < t < 1.0 and 0.0 < u < 1.0:
                    x = P[i] + r * t
                    bad.append(f"{net.ways[segs[i][0]][1].get('name')} x {net.ways[segs[j][0]][1].get('name')} "
                               f"cross on level {segs[i][1]} at ({x[0]:.0f}, {x[1]:.0f}) without a junction")
    return bad


# ----------------------------------------------------------------------------- output
def _world(p):
    p = np.asarray(p, float)
    c, s = math.cos(ROT), math.sin(ROT)
    return np.stack([p[..., 0] * c - p[..., 1] * s, p[..., 0] * s + p[..., 1] * c], -1)


def _ll(p):
    w = _world(p)
    ky = EARTH_R * math.pi / 180
    kx = ky * math.cos(math.radians((BBOX[0] + BBOX[2]) / 2))
    return (BBOX[0] + BBOX[2]) / 2 + w[..., 1] / ky, (BBOX[1] + BBOX[3]) / 2 + w[..., 0] / kx


def places() -> list[tuple[str, float, float]]:
    """(name, lat, lon) of every place to drive to."""
    out = []
    for nm, _, _, p in PLACES:
        la, lo = _ll(np.array(p, float))
        out.append((nm, float(la), float(lo)))
    return out


def _buildings(net: Net, extra, seed=7):
    """Footprints + heights: towers downtown, lower blocks round them, houses along the outer streets. The
    builder keeps only those clear of every pavement, so nothing here can end up on a road."""
    rng = random.Random(seed)
    lake = Path(np.vstack([extra["lake"], extra["lake"][:1]]))
    out = []

    inside = _inside

    def box(cu, cv, w, d, h):
        if inside(extra["lake"], (cu, cv)) or lake.dist((cu, cv)) < 30.0 or any(inside(pk, (cu, cv)) for pk in extra["parks"]):
            return
        out.append((h, [(cu - w / 2, cv - d / 2), (cu + w / 2, cv - d / 2), (cu + w / 2, cv + d / 2), (cu - w / 2, cv + d / 2)]))

    lines = [-RING] + GRID + [RING]
    for i in range(len(lines) - 1):
        for j in range(len(lines) - 1):
            u0, u1, v0, v1 = lines[i] + 17.0, lines[i + 1] - 17.0, lines[j] + 17.0, lines[j + 1] - 17.0
            cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
            dist = math.hypot(cu, cv)
            n = 2 if dist < 420 else rng.choice((2, 2, 3))
            w, d = (u1 - u0 - 5.0 * (n - 1)) / n, (v1 - v0 - 5.0 * (n - 1)) / n
            for a in range(n):
                for b in range(n):
                    if rng.random() < 0.08:
                        continue
                    peak = 30.0 + 190.0 * math.exp(-(dist / 330.0) ** 2)
                    h = max(9.0, peak * rng.uniform(0.25, 1.0))
                    box(u0 + w / 2 + a * (w + 5.0), v0 + d / 2 + b * (d + 5.0), w * rng.uniform(0.8, 1.0), d * rng.uniform(0.8, 1.0), round(h, 1))
    # houses and low blocks along the outer streets
    for refs, tags in net.ways:
        if tags.get("highway") not in ("residential", "tertiary", "secondary", "primary") or tags.get("bridge"):
            continue
        P = Path(np.array([net.xy[r] for r in refs]))
        if max(abs(P.p[:, 0]).max(), abs(P.p[:, 1]).max()) <= RING + 1:
            continue
        big = tags["highway"] in ("secondary", "primary")
        s = 22.0
        while s < P.L - 22.0:
            q, h = P.at(s)
            if max(abs(q[0]), abs(q[1])) > RING + 30.0:
                for side in (-1.0, 1.0):
                    if rng.random() < 0.22:
                        continue
                    back = (24.0 if big else 19.0) + rng.uniform(0.0, 4.0)
                    c = q + right(h) * side * back
                    w, d = (rng.uniform(16, 26), rng.uniform(14, 20)) if big else (rng.uniform(9, 13), rng.uniform(8, 11))
                    hh = rng.uniform(8, 22) if big else rng.uniform(5.5, 8.5)
                    ax = abs(math.cos(h)) > 0.7
                    box(c[0], c[1], w if ax else d, d if ax else w, round(hh, 1))
            s += (34.0 if big else 24.0) + rng.uniform(0.0, 6.0)
    els = []
    for k, (h, poly) in enumerate(out):
        la, lo = _ll(np.array(poly + poly[:1]))
        els.append({"type": "way", "id": 900000 + k, "geometry": [{"lat": round(float(a), 8), "lon": round(float(b), 8)}
                                                                  for a, b in zip(la, lo)],
                    "tags": {"building": "yes", "height": str(h)}})
    return {"elements": els}


def _source_hash() -> str:
    return hashlib.sha1(_FsPath(__file__).read_bytes()).hexdigest()[:16]


def generate() -> dict:
    net, extra = design()
    bad = self_check(net)
    if bad:
        raise ValueError("queen_city: the drawing is wrong:\n  " + "\n  ".join(bad[:20]))
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    ids = sorted(net.xy)
    P = np.array([net.xy[i] for i in ids])
    la, lo = _ll(P)
    poi_at = {}
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', f'<osm version="0.6" generator="fsd-remake queen_city {_source_hash()}">']
    for i, a, b in zip(ids, la, lo):
        if i in net.signals:
            lines.append(f'<node id="{i}" lat="{a:.9f}" lon="{b:.9f}"><tag k="highway" v="traffic_signals"/></node>')
        else:
            lines.append(f'<node id="{i}" lat="{a:.9f}" lon="{b:.9f}"/>')
    nid = max(ids) + 1
    for name, key, val, p in net.pois:
        a, b = _ll(np.array(p))
        lines.append(f'<node id="{nid}" lat="{float(a):.9f}" lon="{float(b):.9f}"><tag k="name" v="{html.escape(name)}"/>'
                     f'<tag k="{key}" v="{val}"/></node>')
        poi_at[name] = nid
        nid += 1
    for k, (refs, tags) in enumerate(net.ways):
        body = "".join(f'<nd ref="{r}"/>' for r in refs) + "".join(f'<tag k="{a}" v="{html.escape(b)}"/>' for a, b in tags.items())
        lines.append(f'<way id="{5000 + k}">{body}</way>')
    lines.append("</osm>")
    (OSM_DIR / f"{NAME}.osm").write_text("\n".join(lines))
    (OSM_DIR / f"{NAME}_buildings.json").write_text(json.dumps(_buildings(net, extra)))
    areas = [{"kind": "water", "poly": np.round(_world(extra["lake"]), 2).tolist()}]
    areas += [{"kind": "park", "poly": np.round(_world(pk), 2).tolist()} for pk in extra["parks"]]
    (OSM_DIR / f"{NAME}_areas.json").write_text(json.dumps(areas))
    (OSM_DIR / f"{NAME}.hash").write_text(_source_hash())
    return {"nodes": len(ids), "ways": len(net.ways), "signals": len(net.signals), "pois": len(net.pois)}


def ensure() -> None:
    """Write the files again if this drawing has changed since they were written."""
    h = OSM_DIR / f"{NAME}.hash"
    if not (OSM_DIR / f"{NAME}.osm").exists() or not h.exists() or h.read_text() != _source_hash():
        generate()


if __name__ == "__main__":
    print(generate())
