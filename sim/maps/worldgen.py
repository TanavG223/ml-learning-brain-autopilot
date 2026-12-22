"""Endless random worlds: a seed in, a whole place out — its own road layout, biome, ground, buildings and
weather. No two seeds share a map, so nothing that drives here can have learned the streets.

    osm:world_<seed>                          (anywhere a map name is taken)
    python -m sim.maps.worldgen 17 18 19      # describe (and build) those worlds

How a world is made:
  1. `spec`: biome, layout and size are drawn from the seed
  2. a street graph is laid out flat (u, v): grid / downtown / suburb / radial / rural / hills / coast /
     interchange, with corridors kept free for freeways and rivers, which only some streets cross
  3. a smooth field bends all of it (streets, freeways, rivers alike), so no layout is a drawing-board grid
  4. the drawing goes through queen_city's tools (carriageways, ramps, junctions, bridges) and is written as
     an OpenStreetMap extract, which sim/maps/osm.py builds like any other city
  5. `self_check` rejects a drawing with a mistake in it; another is drawn from the same seed

The biome, layout and weather are facts about the world: the brain is never told any of them.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
import random
import re
from pathlib import Path as _FsPath

import numpy as np

from . import queen_city as qc
from .queen_city import ACC, DEC, EARTH_R, MED, WF, Carriage, Net, Path, Streets, bez, cloverleaf, line, ramp, right

ROOT = _FsPath(__file__).resolve().parents[2]
OSM_DIR = ROOT / "datasets" / "osm"
WORLD_DIR = OSM_DIR / "worlds"
NAME_RE = re.compile(r"world_(\d{1,9})$")
TRIES = 24
HOLDOUT = 900_000_000  # seeds from here on are for final exams only: never look at one while fixing things

# ----------------------------------------------------------------------------- what a biome is
# layouts: how often each layout; states: whose traffic laws; lat: where on the globe; hills: (chance of real
# relief, height m, length m); tall: downtown building height; fill: how built-up the streets are;
# wx: how often each weather. Looks are the viewer's business (viz/src/scene/biome.ts).
BIOMES: dict[str, dict] = {
    "metro":     dict(layouts={"downtown": 4, "radial": 2, "interchange": 3, "grid": 1}, states="NY IL PA MA GA", lat=40.7,
                      hills=(0.0, 0, 0), tall=170, fill=0.95, wx=dict(clear=4, rain=2, heavy_rain=1, fog=1, storm=1, snow=1, changing=2)),
    "temperate": dict(layouts={"grid": 2, "suburb": 3, "radial": 1, "interchange": 3, "downtown": 1}, states="NC VA OH TN MD", lat=36.0,
                      hills=(0.3, 14, 700), tall=60, fill=0.75, wx=dict(clear=5, rain=2, heavy_rain=1, fog=1, storm=1, changing=2)),
    "desert":    dict(layouts={"grid": 2, "suburb": 2, "rural": 2, "interchange": 2}, states="AZ NV NM", lat=33.5,
                      hills=(0.35, 16, 800), tall=35, fill=0.5, wx=dict(clear=9, storm=1, fog=1, changing=1)),
    "canyon":    dict(layouts={"hills": 4, "rural": 2}, states="UT AZ", lat=37.6,
                      hills=(1.0, 46, 620), tall=10, fill=0.25, wx=dict(clear=7, rain=1, storm=1, changing=1)),
    "alpine":    dict(layouts={"hills": 4, "suburb": 1, "rural": 1}, states="CO MT WY", lat=39.6,
                      hills=(1.0, 52, 680), tall=14, fill=0.35, wx=dict(clear=3, snow=5, fog=1, dense_fog=1, changing=1)),
    "forest":    dict(layouts={"hills": 2, "rural": 3, "suburb": 2}, states="WA OR ME", lat=46.0,
                      hills=(0.6, 26, 650), tall=14, fill=0.35, wx=dict(clear=3, rain=4, heavy_rain=2, fog=2, dense_fog=1, changing=1)),
    "autumn":    dict(layouts={"suburb": 3, "rural": 2, "radial": 1, "grid": 1}, states="VT NH NY", lat=43.8,
                      hills=(0.5, 20, 650), tall=20, fill=0.6, wx=dict(clear=5, rain=3, fog=2, dense_fog=1, changing=1)),
    "farmland":  dict(layouts={"rural": 5, "grid": 1}, states="IA KS NE IN", lat=41.5,
                      hills=(0.2, 8, 900), tall=12, fill=0.3, wx=dict(clear=5, storm=2, rain=2, fog=2, dense_fog=1, changing=1)),
    "tropical":  dict(layouts={"coast": 5, "downtown": 1}, states="FL HI", lat=25.8,
                      hills=(0.0, 0, 0), tall=95, fill=0.7, wx=dict(clear=5, heavy_rain=2, storm=2, rain=2, changing=1)),
    "coast":     dict(layouts={"coast": 6}, states="CA OR MA", lat=36.9,
                      hills=(0.0, 0, 0), tall=30, fill=0.7, wx=dict(clear=5, fog=3, dense_fog=1, rain=1, changing=1)),
    "tundra":    dict(layouts={"grid": 2, "rural": 2, "suburb": 2}, states="AK MN ND", lat=47.5,
                      hills=(0.3, 14, 800), tall=18, fill=0.45, wx=dict(snow=7, clear=2, dense_fog=1, changing=1)),
}
# how busy a rush hour there is, next to a big city's: (traffic, people on foot)
BUSY = {"downtown": (0.8, 1.0), "interchange": (0.9, 0.5), "grid": (0.65, 0.6), "coast": (0.6, 0.8), "suburb": (0.55, 0.4),
        "radial": (0.5, 0.7), "rural": (0.28, 0.12), "hills": (0.28, 0.12)}
TIMES = {"day": 4, "dusk": 3, "dawn": 1, "night": 2, "overcast": 2}

ART3 = dict(hw="primary", fwd=3, bwd=3, mph=45)
ART2 = dict(hw="secondary", fwd=2, bwd=2, mph=35)
COLL = dict(hw="tertiary", fwd=1, bwd=1, mph=30)
LOCAL = dict(hw="residential", fwd=1, bwd=1, mph=25)
RURAL = dict(hw="secondary", fwd=1, bwd=1, mph=50)
RURAL4 = dict(hw="primary", fwd=2, bwd=2, mph=55)
RANKS = {"primary": 3, "secondary": 2, "tertiary": 1, "residential": 0}

_FIRST = ("Alder Aspen Birch Cedar Chestnut Cypress Dogwood Elm Hazel Hickory Juniper Laurel Linden Magnolia Maple Oak Olive "
          "Palm Pine Poplar Sequoia Spruce Sycamore Walnut Willow Adams Baker Carver Dalton Emerson Franklin Garfield Harlan "
          "Irving Jackson Kepler Lowell Madison Newton Orchard Prescott Quincy Ramsey Sherman Tucker Vernon Whitman Yates "
          "Bayview Bluff Canal Coral Crescent Falcon Foundry Granite Harbor Heron Highland Hilltop Iron Lakeshore Meadow Mesa "
          "Mill Mission Prairie Quarry Ridge River Saddle Summit Sunset Union Valley Vista").split()
_PLACE = [("leisure", "park", "Park"), ("amenity", "library", "Library"), ("amenity", "hospital", "Hospital"),
          ("tourism", "museum", "Museum"), ("amenity", "school", "School"), ("amenity", "townhall", "Town Hall"),
          ("leisure", "stadium", "Stadium"), ("amenity", "marketplace", "Market"), ("amenity", "theatre", "Theatre"),
          ("amenity", "university", "College"), ("amenity", "bus_station", "Station"), ("amenity", "cinema", "Cinema"),
          ("tourism", "attraction", "Lookout"), ("amenity", "arts_centre", "Arts Center")]


def _pick(rng, weights: dict):
    ks = list(weights)
    return rng.choices(ks, [weights[k] for k in ks])[0]


def seed_of(name: str):
    m = NAME_RE.fullmatch(name[4:] if name.startswith("osm:") else name)
    return int(m.group(1)) if m else None


def spec(seed: int) -> dict:
    """What kind of place this seed is (cheap: nothing is drawn yet)."""
    rng = random.Random(f"world|{seed}")
    biome = rng.choice(list(BIOMES))
    B = BIOMES[biome]
    layout = _pick(rng, B["layouts"])
    half = {"downtown": 800, "grid": 850, "suburb": 1000, "radial": 950, "rural": 1200, "hills": 1100, "coast": 900,
            "interchange": 1480}[layout] * rng.uniform(0.92, 1.12)
    hills = B["hills"]
    # (deep relief and stacked freeways do not go together in a drawing this simple)
    relief = layout != "interchange" and rng.random() < hills[0]
    freeway = {"downtown": 0.45, "grid": 0.6, "suburb": 0.55, "radial": 0.5, "rural": 0.4, "hills": 0.0, "coast": 0.45,
               "interchange": 1.0}[layout]
    return {"seed": seed, "biome": biome, "layout": layout, "half": round(half), "state": rng.choice(B["states"].split()),
            "relief": relief, "freeway": rng.random() < freeway and not relief,
            "river": not relief and layout in ("downtown", "grid", "suburb", "rural") and rng.random() < 0.35,
            "traffic": round(BUSY[layout][0] * rng.uniform(0.8, 1.25), 2), "people": round(BUSY[layout][1] * rng.uniform(0.7, 1.3), 2),
            "time": _pick(rng, TIMES), "city": f"{rng.choice(_FIRST)} {rng.choice(['City', 'Falls', 'Springs', 'Heights', 'Junction', 'Point', 'Grove', 'Harbor'])}",
            "lat": round(B["lat"] + rng.uniform(-0.8, 0.8), 4), "lon": round(-95.0 + rng.uniform(-15, 15), 4)}


def conditions(seed: int, drive: int = 0) -> dict:
    """Traffic and weather for one drive in this world, drawn from what its biome gets."""
    rng = random.Random(f"drive|{seed}|{drive}")
    sp = spec(seed)
    stress = _pick(rng, {"off": 1, "normal": 3, "extreme": 2, "rush_hour": 4, "rush_hour_hard": 2, "merge": 1 if sp["freeway"] else 0,
                         "surprise": 2, "chaos": 1})
    return {"stress": stress, "weather": _pick(rng, BIOMES[sp["biome"]]["wx"])}


def bbox(sp) -> tuple:
    dlat = round(math.degrees(sp["half"] / EARTH_R), 5)
    dlon = round(dlat / math.cos(math.radians(sp["lat"])), 5)
    return (sp["lat"] - dlat, sp["lon"] - dlon, sp["lat"] + dlat, sp["lon"] + dlon)


def location(name: str) -> dict | None:
    """The LOCATIONS entry of a generated world, or None if `name` is not one."""
    seed = seed_of(name)
    if seed is None:
        return None
    sp = spec(seed)
    return {"file": f"worlds/world_{seed}.osm", "state": sp["state"], "city": sp["city"], "whole_city": True, "designed": True,
            "bbox": bbox(sp), "freeway_dests": 4, "generated": True,
            "desc": f"{sp['city']} (random world {seed}): {sp['biome']}, {sp['layout']} streets"}


# ----------------------------------------------------------------------------- the street graph
class Graph:
    """Streets before they are bent: nodes in the flat frame, edges with a line between them. An edge's
    `line` is the street it belongs to; streets run straight on through a junction."""

    def __init__(self):
        self.p: list[np.ndarray] = []
        self.e: dict[int, dict] = {}
        self._n = 0

    def node(self, p):
        self.p.append(np.asarray(p, float))
        return len(self.p) - 1

    def edge(self, a, b, cls, line_, pts=None, keep=False):
        self._n += 1
        pts = np.array([self.p[a], self.p[b]]) if pts is None else np.asarray(pts, float)
        self.e[self._n] = dict(a=a, b=b, cls=cls, line=line_, pts=pts, keep=keep)
        return self._n

    def split(self, k, q):
        """Put a node on edge k at the point of it nearest q."""
        e = self.e.pop(k)
        P = Path(e["pts"])
        s = P.project(q)
        n = self.node(P.at(s)[0])
        a = self.edge(e["a"], n, e["cls"], e["line"], P.cut(0, s).p, e["keep"])
        b = self.edge(n, e["b"], e["cls"], e["line"], P.cut(s, P.L).p, e["keep"])
        return n, a, b

    def inc(self):
        out: dict[int, list] = {}
        for k, e in self.e.items():
            out.setdefault(e["a"], []).append((k, 0))
            out.setdefault(e["b"], []).append((k, 1))
        return out

    def tidy(self):
        """No dead ends inside the map, one connected piece."""
        while True:
            dead = {k for n, L in self.inc().items() if len(L) == 1 and not self.is_out(n) for k, _ in L}
            if not dead:
                break
            for k in dead:
                del self.e[k]
        inc, seen, best = self.inc(), set(), set()
        for n0 in inc:
            if n0 in seen:
                continue
            comp, todo = set(), [n0]
            while todo:
                n = todo.pop()
                if n in comp:
                    continue
                comp.add(n)
                for k, end in inc[n]:
                    todo.append(self.e[k]["b" if end == 0 else "a"])
            seen |= comp
            if len(comp) > len(best):
                best = comp
        self.e = {k: e for k, e in self.e.items() if e["a"] in best}

    def is_out(self, n):
        return n in self.out

    out: set = frozenset()

    def thin(self, rng, p):
        """Take out some of the local streets (never one that is marked to stay)."""
        for k in [k for k, e in self.e.items() if not e["keep"] and rng.random() < p]:
            if k not in self.e:
                continue  # it went with an earlier one
            before = dict(self.e)
            n0 = len({x for e in self.e.values() for x in (e["a"], e["b"])})
            del self.e[k]
            self.tidy()
            if len({x for e in self.e.values() for x in (e["a"], e["b"])}) < n0 - 2:
                self.e = before  # it was holding a whole neighbourhood on


def _fill(rng, a, b, lo, hi):
    """Street positions from a to b (both included), spaced lo..hi."""
    n = max(1, round((b - a) / ((lo + hi) / 2)))
    while n > 1 and (b - a) / n < lo:
        n -= 1
    w = [rng.uniform(0.8, 1.2) for _ in range(n)]
    out = [a]
    for x in w[:-1]:
        out.append(out[-1] + (b - a) * x / sum(w))
    return out + [b]


def _lines(rng, h, lo, hi, gaps):
    """Street positions across [-h, h] with the corridors `gaps` = [(centre, half width)] left free. Returns
    (positions, the set of i where i -> i+1 crosses a corridor)."""
    out, cross, a = [], {}, -h
    for g, (c, w) in enumerate(sorted(gaps)):
        out += _fill(rng, a, c - w, lo, hi)
        cross[len(out) - 1] = g
        a = c + w
    out += _fill(rng, a, h, lo, hi)
    return out, cross


class World:
    """One drawing of one world."""

    def __init__(self, sp, attempt):
        self.sp = sp
        self.rng = rng = random.Random(f"draw|{sp['seed']}|{attempt}")
        self.easy = attempt >= TRIES // 2  # keeps failing: leave the hard extras out
        self.half = float(sp["half"])
        self.far = 2.2 * self.half + 300.0
        self.rot = math.radians(rng.uniform(-14.0, 14.0))
        self.h = (self.half - 140.0) / (math.cos(self.rot) + abs(math.sin(self.rot))) - 25.0
        self.net = Net()
        self.g = Graph()
        self.g.out = set()
        self.fw: list[dict] = []     # freeways: {"axis", "at", "n", "mph", "name", "ref"}
        self.river = None            # {"axis", "at", "w"}
        self.sea = None              # u of the shore
        self.calm: list[tuple] = []  # (u, v, r0, r1): places the bending leaves alone
        self.names = rng.sample([f"{f} {s}" for f in _FIRST for s in ("Street", "Avenue", "Road", "Drive", "Lane", "Boulevard")], 220)
        self.areas: list[dict] = []
        self.water: list[np.ndarray] = []
        self.rounds: set[int] = set()
        self.nosignal = 0.0
        amp = {"downtown": 14, "grid": 26, "suburb": 45, "radial": 25, "rural": 85, "hills": 95, "coast": 40, "interchange": 30}[sp["layout"]]
        lam = {"rural": 1500, "hills": 900}.get(sp["layout"], 1300)
        self.modes = []
        for _ in range(3):
            a, L = rng.uniform(0, 2 * math.pi), lam * rng.uniform(1.0, 1.8)
            k = 2 * math.pi / L
            self.modes.append((k * math.cos(a), k * math.sin(a), rng.uniform(0, 6.28), rng.uniform(0, 6.28),
                               amp * rng.uniform(0.4, 1.0) / 1.7, amp * rng.uniform(0.4, 1.0) / 1.7))

    # -- frames
    def warp(self, p):
        p = np.asarray(p, float)
        x, y = p[..., 0], p[..., 1]
        dx = sum(m[4] * np.sin(m[0] * x + m[1] * y + m[2]) for m in self.modes)
        dy = sum(m[5] * np.sin(m[0] * x + m[1] * y + m[3]) for m in self.modes)
        for u, v, r0, r1 in self.calm:
            t = np.clip((np.hypot(x - u, y - v) - r0) / (r1 - r0), 0.0, 1.0)
            t = t * t * (3 - 2 * t)
            dx, dy = dx * t, dy * t
        return np.stack([x + dx, y + dy], -1)

    def world(self, p):
        p = np.asarray(p, float)
        c, s = math.cos(self.rot), math.sin(self.rot)
        return np.stack([p[..., 0] * c - p[..., 1] * s, p[..., 0] * s + p[..., 1] * c], -1)

    def name(self):
        return self.names.pop()

    def one_way(self, cls, n, back=False):
        return {**cls, "fwd": n, "bwd": 0, "flip": back}

    # -- layouts
    def corridors(self):
        rng, sp = self.rng, self.sp
        gu, gv = [], []
        if sp["layout"] == "interchange":
            c = (rng.uniform(-0.12, 0.12) * self.h, rng.uniform(-0.12, 0.12) * self.h)
            n1, n2 = rng.choice((3, 3, 4)), rng.choice((2, 3, 3))
            self.fw = [dict(axis="v", at=c[0], n=n1, mph=rng.choice((60, 65, 70))), dict(axis="u", at=c[1], n=n2, mph=rng.choice((55, 60, 65)))]
            self.calm.append((c[0], c[1], 620.0, 1050.0))
            gu.append((c[0], 170.0)), gv.append((c[1], 170.0))
        elif sp["freeway"]:
            axis = "v" if sp["layout"] == "coast" else rng.choice("uv")
            at = rng.uniform(-0.45, 0.45) * self.h if sp["layout"] != "coast" else rng.uniform(-0.6, -0.2) * self.h
            self.fw = [dict(axis=axis, at=at, n=rng.choice((2, 3, 3, 4)), mph=rng.choice((55, 65, 65, 70)))]
            (gu if axis == "v" else gv).append((at, 170.0))
        if sp["river"] and not self.easy:
            axis = {"u": "v", "v": "u"}[self.fw[0]["axis"]] if self.fw else rng.choice("uv")
            w = rng.uniform(16, 34)
            at = rng.uniform(-0.5, 0.5) * self.h
            self.river = dict(axis=axis, at=at, w=w)
            (gu if axis == "v" else gv).append((at, w + 75.0))
        nums = rng.sample(range(2, 99), 4)
        for f in self.fw:
            f["name"], f["ref"] = f"I-{nums[-1]}", f"I-{nums.pop()}"
        return gu, gv

    def grid(self, lo, hi, art_every, thin, art=ART2, local=LOCAL, oneways=0, jitter=0.0, through=0.7, span=None):
        """The common ground of most layouts: two families of lines, some of them arterials that run off the
        map, corridors that only arterials (and a few others) cross."""
        rng, g, h = self.rng, self.g, self.h
        gu, gv = self.corridors()
        hu, hv = span or (h, h)
        U, cu = _lines(rng, hu, lo, hi, gu)
        V, cv = _lines(rng, hv, lo, hi, gv)
        nu, nv = len(U), len(V)

        def arterials(n):
            k0 = rng.randrange(min(art_every, n))
            return {k for k in range(n) if k % art_every == k0} or {n // 2}
        au, av = arterials(nu), arterials(nv)
        cls_u = [dict(rng.choice(art) if isinstance(art, tuple) else art) if i in au else dict(local if rng.random() < 0.7 else COLL) for i in range(nu)]
        cls_v = [dict(rng.choice(art) if isinstance(art, tuple) else art) if j in av else dict(local if rng.random() < 0.7 else COLL) for j in range(nv)]
        # one-way pairs: two neighbouring streets, opposite ways, end to end (never the outermost)
        ow_u, ow_v = set(), set()
        for _ in range(oneways):
            n, cl, ow, ar, cr = (nu, cls_u, ow_u, au, cu) if rng.random() < 0.5 else (nv, cls_v, ow_v, av, cv)
            ks = [k for k in range(1, n - 2) if not {k, k + 1} & (ow | ar) and k not in cr]
            if ks:
                k = rng.choice(ks)
                m = rng.choice((2, 2, 3))
                for q, back in ((k, False), (k + 1, True)):
                    cl[q] = self.one_way({**ART2, "mph": 30}, m, back)
                    ow.add(q)
        name_u, name_v = [self.name() for _ in U], [self.name() for _ in V]

        # which lines cross each corridor
        def crossers(ps, cl, ar, ow, wide, what):
            order = sorted(range(len(ps)), key=lambda k: (k not in ow, k not in ar, rng.random()))
            out: list[int] = []
            for k in order:
                need = k in ow
                if need or ((k in ar or rng.random() < 0.35) and all(abs(ps[k] - ps[q]) > wide for q in out)):
                    out.append(k)
            return set(out) or {len(ps) // 2}
        cross_u = {i: crossers(V, cls_v, av, ow_v, 110.0, "u") for i in cu}
        cross_v = {j: crossers(U, cls_u, au, ow_u, 110.0, "v") for j in cv}
        for ks in cross_u.values():  # a street that crosses anything is a proper street
            for k in ks:
                if cls_v[k]["hw"] == "residential":
                    cls_v[k] = dict(COLL)
        for ks in cross_v.values():
            for k in ks:
                if cls_u[k]["hw"] == "residential":
                    cls_u[k] = dict(COLL)

        N = {}
        for i, u in enumerate(U):
            for j, v in enumerate(V):
                ju = jv = 0.0
                fixed = i in au or i in ow_u or any(i in (q, q + 1) for q in cu)
                fixed_v = j in av or j in ow_v or any(j in (q, q + 1) for q in cv)
                crossing = any(i in ks for ks in cross_v.values()) or any(j in ks for ks in cross_u.values())
                if jitter and not crossing:
                    ju = 0.0 if fixed else rng.uniform(-jitter, jitter) * lo
                    jv = 0.0 if fixed_v else rng.uniform(-jitter, jitter) * lo
                N[i, j] = g.node((u + ju, v + jv))
        any_ow = bool(ow_u or ow_v)
        for i in range(nu):
            for j in range(nv):
                if j + 1 < nv and (j not in cv or i in cross_v[j]):
                    keep = i in au or i in ow_u or (any_ow and i in (0, nu - 1)) or j in cv
                    g.edge(N[i, j], N[i, j + 1], cls_u[i], ("u", i, name_u[i]), keep=keep)
                if i + 1 < nu and (i not in cu or j in cross_u[i]):
                    keep = j in av or j in ow_v or (any_ow and j in (0, nv - 1)) or i in cu
                    g.edge(N[i, j], N[i + 1, j], cls_v[j], ("v", j, name_v[j]), keep=keep)
        # ways in and out of the map
        ext = 0
        for i in sorted(au, key=lambda _: rng.random()):
            for j, sg in ((0, -1), (nv - 1, 1)):
                if rng.random() < through or not ext:
                    p = g.node((g.p[N[i, j]][0], sg * self.far))
                    g.out.add(p)
                    pts = np.array([g.p[N[i, j]], g.p[p]])
                    g.edge(*((p, N[i, j]) if sg < 0 else (N[i, j], p)), cls_u[i], ("u", i, name_u[i]), pts[::-1] if sg < 0 else pts, True)
                    ext += 1
        for j in sorted(av, key=lambda _: rng.random()):
            for i, sg in ((0, -1), (nu - 1, 1)):
                if sg > 0 and self.sea is not None:
                    continue
                if rng.random() < through or ext < 3:
                    p = g.node((sg * self.far, g.p[N[i, j]][1]))
                    g.out.add(p)
                    pts = np.array([g.p[N[i, j]], g.p[p]])
                    g.edge(*((p, N[i, j]) if sg < 0 else (N[i, j], p)), cls_v[j], ("v", j, name_v[j]), pts[::-1] if sg < 0 else pts, True)
                    ext += 1
        if self.sp["layout"] == "interchange":  # nothing of the street grid within reach of the cloverleaf
            c = np.array([self.fw[0]["at"], self.fw[1]["at"]])
            for k in [k for k, e in g.e.items() if Path(e["pts"]).dist(c) < 350.0]:
                del g.e[k]
        g.tidy()
        g.thin(rng, thin)
        self.U, self.V, self.N = U, V, N

    def lay_downtown(self):
        self.grid(88, 135, self.rng.choice((3, 4, 5)), 0.07, art=(ART2, ART2, ART3), oneways=self.rng.choice((1, 2, 3)), local=COLL)

    def lay_grid(self):
        self.grid(105, 190, self.rng.choice((2, 3, 4)), self.rng.uniform(0.1, 0.35), art=(ART2, ART2, ART3), oneways=self.rng.choice((0, 0, 1)),
                  jitter=self.rng.choice((0.0, 0.12, 0.2)))

    def lay_interchange(self):
        self.grid(150, 260, 2, 0.25, art=(ART2, ART3), jitter=0.1)

    def lay_coast(self):
        rng = self.rng
        self.sea = self.h * rng.uniform(0.45, 0.75)
        far = self.sea
        # the grid is shifted inland: the last street is the shore road
        self.grid(100, 185, 3, 0.18, art=(ART2, ART2, ART3), oneways=rng.choice((0, 1)), jitter=0.1)
        cut = [n for n, p in enumerate(self.g.p) if p[0] > far]
        self.g.e = {k: e for k, e in self.g.e.items() if e["a"] not in cut and e["b"] not in cut}
        self.g.tidy()
        used = [self.g.p[n][0] for e in self.g.e.values() for n in (e["a"], e["b"]) if n not in self.g.out]
        shore = max(used) + rng.uniform(55, 80)
        v = np.linspace(-self.far, self.far, 160)
        ph = rng.uniform(0, 6)
        bank = shore + 14.0 * np.sin(v / 170.0 + ph) + 14.0
        poly = np.vstack([np.stack([bank, v], 1), [[self.far + 6000.0, self.far], [self.far + 6000.0, -self.far]]])
        self.water.append(np.vstack([self.warp(poly[:-2]), poly[-2:]]))

    def lay_suburb(self, lo=330, hi=520, fill=0.85, art=(ART2, ART2, ART3), local=LOCAL, thin=0.0, art_every=1):
        """Arterials round big blocks; inside each block its own winding streets."""
        rng, g = self.rng, self.g
        self.grid(lo, hi, art_every, thin, art=art, local=COLL, through=0.55)
        # one doorway per arterial edge, shared by the blocks on both sides of it
        side: dict[tuple, int] = {}
        corr = self.gap_edges()
        for k in list(g.e):
            e = g.e[k]
            L = float(np.hypot(*(e["pts"][-1] - e["pts"][0])))
            if e["a"] in g.out or e["b"] in g.out or k in corr or L < 260.0 or e["cls"]["bwd"] == 0:
                continue
            f = rng.uniform(0.40, 0.60)
            n, _, _ = g.split(k, e["pts"][0] + (e["pts"][-1] - e["pts"][0]) * f)
            side[tuple(sorted((e["a"], e["b"])))] = n
        nu, nv = len(self.U), len(self.V)
        for i in range(nu - 1):
            for j in range(nv - 1):
                N = self.N
                doors = []
                for a, b, hd in ((N[i, j], N[i + 1, j], math.pi / 2), (N[i + 1, j], N[i + 1, j + 1], math.pi),
                                 (N[i, j + 1], N[i + 1, j + 1], -math.pi / 2), (N[i, j], N[i, j + 1], 0.0)):
                    n = side.get(tuple(sorted((a, b))))
                    if n is not None:
                        doors.append((n, hd))
                if len(doors) < 2 or rng.random() > fill or self.on_corridor(i, j):
                    continue
                k = min(len(doors), rng.choice((2, 2, 3, 4)))
                doors = rng.sample(doors, k)
                nm = self.name()
                if k == 2:
                    (n1, h1), (n2, h2) = doors
                    pts = bez(g.p[n1], h1, g.p[n2], h2 + math.pi, k=rng.uniform(0.42, 0.6)).p
                    g.edge(n1, n2, dict(local), ("x", n1, nm), pts)
                else:
                    c = np.mean([g.p[N[a, b]] for a in (i, i + 1) for b in (j, j + 1)], axis=0)
                    m = g.node(c + np.array([rng.uniform(-25, 25), rng.uniform(-25, 25)]))
                    for q, (n1, h1) in enumerate(doors):
                        # arrive at the middle square on to the side it came from
                        g.edge(n1, m, dict(local), ("x", m, nm if q < 2 else self.name()), bez(g.p[n1], h1, g.p[m], h1, k=0.45).p)
                    if rng.random() < 0.6:
                        self.rounds.add(m)
        g.tidy()

    def gap_edges(self):
        out = set()
        for k, e in self.g.e.items():
            for f in self.fw + ([self.river] if self.river else []):
                ax = 0 if f["axis"] == "v" else 1
                a, b = self.g.p[e["a"]][ax], self.g.p[e["b"]][ax]
                if min(a, b) < f["at"] < max(a, b):
                    out.add(k)
        return out

    def on_corridor(self, i, j):
        for f in self.fw + ([self.river] if self.river else []):
            lo, hi = (self.U[i], self.U[i + 1]) if f["axis"] == "v" else (self.V[j], self.V[j + 1])
            if lo < f["at"] < hi:
                return True
        return False

    def lay_rural(self):
        big = self.rng.random() < 0.3
        self.nosignal = 0.75
        self.lay_suburb(420, 720, fill=0.45, art=(RURAL, RURAL, RURAL4) if big else (RURAL, {**RURAL, "mph": 55}, {**RURAL, "mph": 45}), art_every=1, thin=0.0)

    def lay_hills(self):
        self.nosignal = 0.6
        self.lay_suburb(380, 620, fill=0.6, art=(RURAL, {**RURAL, "mph": 40}, {**ART2, "mph": 40}), art_every=1)

    def lay_radial(self):
        rng, g = self.rng, self.g
        ns = rng.choice((5, 6, 7, 8))
        reach = self.h * 0.92
        out_fw = self.sp["freeway"] and not self.easy
        if out_fw:
            reach = min(reach, self.h - 190.0)
        r0 = max(95.0 * ns / (2 * math.pi), rng.uniform(95, 130))
        R = [r0]
        while R[-1] + 110.0 < reach * (0.72 if out_fw else 0.9):
            R.append(R[-1] + rng.uniform(110, 190))
        R = [r for r in R if r <= reach * 0.92]
        A = [2 * math.pi * k / ns + (rng.uniform(-0.12, 0.12) * 5 / ns if k else 0.0) for k in range(ns)]
        main = set(rng.sample(range(ns), max(2, ns // 2))) | {0}
        nmr, nms = [self.name() for _ in R], [self.name() for _ in A]
        cr = [dict(ART2) if q == len(R) - 1 or rng.random() < 0.25 else dict(COLL) for q in range(len(R))]
        cs = [dict(rng.choice((ART2, ART2, ART3))) if k in main else dict(COLL) for k in range(ns)]
        N = {(q, k): g.node((r * math.cos(a), r * math.sin(a))) for q, r in enumerate(R) for k, a in enumerate(A)}
        for q, r in enumerate(R):
            for k in range(ns):
                a0, a1 = A[k], A[(k + 1) % ns] + (2 * math.pi if k == ns - 1 else 0.0)
                g.edge(N[q, k], N[q, (k + 1) % ns], cr[q], ("r", q, nmr[q]), qc.arc((0, 0), r, a0, a1).p, keep=q in (0, len(R) - 1))
        for k, a in enumerate(A):
            for q in range(len(R) - 1):
                g.edge(N[q, k], N[q + 1, k], cs[k], ("s", k, nms[k]), keep=k in main)
            if k in main:
                F = self.far / max(abs(math.cos(a)), abs(math.sin(a)))
                p = g.node((F * math.cos(a), F * math.sin(a)))
                g.out.add(p)
                g.edge(N[len(R) - 1, k], p, cs[k], ("s", k, nms[k]), keep=True)
        if out_fw:  # spoke 0 runs due east, out to a freeway that passes the town by
            at = R[-1] + 185.0
            self.fw = [dict(axis="v", at=at, n=rng.choice((2, 3)), mph=65, name=f"I-{rng.randrange(2, 99)}")]
            self.fw[0]["ref"] = self.fw[0]["name"]
        g.tidy()
        g.thin(rng, 0.12)
        self.areas.append({"kind": "park", "poly": self.warp(qc.arc((0, 0), r0 - 22.0, 0.0, 2 * math.pi, 8.0).p[:-1])})

    # -- from graph to streets
    def streets(self, st: Streets):
        """Chains of edges -> street lines, bent into place, tied to a junction node wherever streets meet."""
        g, rng, net = self.g, self.rng, self.net
        for e in g.e.values():  # a gentle bow in some of the plain local streets
            if len(e["pts"]) == 2 and not e["keep"] and rng.random() < 0.4:
                d = e["pts"][1] - e["pts"][0]
                L = float(np.hypot(*d))
                t = np.linspace(0, 1, max(8, int(L / 6)))
                amp = rng.uniform(-0.07, 0.07) * L
                e["pts"] = e["pts"][0] + d * t[:, None] + np.array([-d[1], d[0]]) / L * (amp * np.sin(math.pi * t) ** 2)[:, None]
        inc = g.inc()
        nxt: dict[tuple, tuple] = {}

        def heading(k, end):  # leaving the node at that end
            p = g.e[k]["pts"]
            v = p[1] - p[0] if end == 0 else p[-2] - p[-1]
            return v / np.hypot(*v)
        # small roundabouts, where streets of one lane each way meet
        for n, L in inc.items():
            if n in g.out or len(L) not in (3, 4):
                self.rounds.discard(n)
                continue
            ok = all(g.e[k]["cls"]["fwd"] == 1 and g.e[k]["cls"]["bwd"] == 1 and g.e[k]["cls"]["mph"] <= 50 for k, _ in L)
            H = [heading(k, end) for k, end in L]
            ok &= all(float(a @ b) < 0.45 for i, a in enumerate(H) for b in H[:i])
            if not ok or self.easy or any(n in (g.e[k]["a"], g.e[k]["b"]) for k in self.gap_edges()):
                self.rounds.discard(n)
            elif rng.random() < 0.12:
                self.rounds.add(n)
        for n, L in inc.items():
            if n in self.rounds:
                continue
            if len(L) == 2:
                nxt[L[0]], nxt[L[1]] = L[1], L[0]
                continue
            cand = sorted((float(heading(*x) @ heading(*y)), i, j) for i, x in enumerate(L) for j, y in enumerate(L) if i < j
                          and g.e[x[0]]["line"] == g.e[y[0]]["line"])
            used = set()
            for c, i, j in cand:
                if c < -0.8 and not {i, j} & used:
                    used |= {i, j}
                    nxt[L[i]], nxt[L[j]] = L[j], L[i]
        junction = {n for n, L in inc.items() if len(L) >= 3}
        done = set()
        self.arms: dict[int, list] = {}
        for k0 in sorted(g.e):
            if k0 in done:
                continue
            # walk back to the start of the chain, then forward along it
            k, end = k0, 0
            while (k, end) in nxt:
                k, end = nxt[k, end]
                end = 1 - end
                if k == k0:
                    end = 0
                    break
            chain, start = [], (k, end)
            while True:
                chain.append((k, end))
                done.add(k)
                far = (k, 1 - end)
                if far not in nxt or nxt[far] == start or nxt[far][0] in done:
                    break
                k, end = nxt[far]
            self._street(st, chain, junction)

    def _street(self, st, chain, junction):
        g = self.g
        cls = max((g.e[k]["cls"] for k, _ in chain), key=lambda c: (c["bwd"] == 0, RANKS[c["hw"]], c["fwd"]))
        name = max(((float(np.hypot(*np.diff(g.e[k]["pts"], axis=0).T).sum()), g.e[k]["line"][2]) for k, _ in chain))[1]
        legs, nodes = [], []
        for k, end in chain:
            e = g.e[k]
            legs.append(e["pts"] if end == 0 else e["pts"][::-1])
            nodes.append(e["a"] if end == 0 else e["b"])
        last = g.e[chain[-1][0]]
        nodes.append(last["b"] if chain[-1][1] == 0 else last["a"])
        legs = [Path(self._dense(p)) for p in legs]
        # corners between two pieces that are not junctions become curves
        for i in range(len(legs) - 1):
            if nodes[i + 1] in junction:
                continue
            a, b = legs[i], legs[i + 1]
            turn = abs(math.remainder(b.h[0] - a.h[-1], 2 * math.pi))
            if turn < 0.02:
                continue
            d = min(62.0 * math.tan(min(turn, 2.0) / 2), 62.0, 0.45 * a.L, 0.45 * b.L)
            p, h = a.at(a.L - d)
            q, h2 = b.at(d)
            c = bez(p, h, q, h2, k=0.40)
            legs[i] = Path(np.vstack([a.cut(0, a.L - d).p[:-1], c.p]))
            legs[i + 1] = b.cut(d, b.L)
        legs = [Path(self.warp(p.p)) for p in legs]
        if cls.get("flip"):
            legs, nodes = [p.rev() for p in legs[::-1]], nodes[::-1]
        R = 25.0
        if nodes[0] in self.rounds:
            legs[0] = self._to_ring(legs[0], nodes[0], R, 0)
        if nodes[-1] in self.rounds:
            legs[-1] = self._to_ring(legs[-1], nodes[-1], R, 1)
        P = Path(np.vstack([legs[0].p] + [p.p[1:] for p in legs[1:]]))
        cum = np.concatenate([[0.0], np.cumsum([p.L for p in legs])]) * (P.L / sum(p.L for p in legs))
        i = len(st.S)
        st.S.append({"name": name, "path": P, "hw": cls["hw"], "fwd": cls["fwd"], "bwd": cls["bwd"], "mph": cls["mph"], "forced": [],
                     "spans": [], "signal": None})
        for n, s in zip(nodes, cum):
            if n in junction:
                q = P.at(s)[0]
                nd = self.net.jn(q)
                st.S[i]["forced"].append((float(s), nd))
                if n in self.rounds:
                    self.arms.setdefault(n, []).append(q)
                else:
                    st.at.setdefault(nd, set()).add(i)

    @staticmethod
    def _dense(p, step=6.0):
        P = Path(p)
        n = max(2, int(math.ceil(P.L / step)) + 1)
        return np.array([P.at(s)[0] for s in np.linspace(0.0, P.L, n)])

    def _to_ring(self, P, n, R, end):
        """Street cut back to where it meets the ring round node n."""
        c = self.warp(self.g.p[n])
        d = np.hypot(*(P.p - c).T)
        if end == 0:
            i = int(np.argmax(d > R))
            s = float(np.interp(R, [d[i - 1], d[i]], [P.s[i - 1], P.s[i]]))
            return P.cut(s, P.L)
        i = len(d) - 1 - int(np.argmax(d[::-1] > R))
        s = float(np.interp(R, [d[i + 1], d[i]], [P.s[i + 1], P.s[i]]))
        return P.cut(0.0, s)

    def rings(self):
        for n, arms in self.arms.items():
            c = self.warp(self.g.p[n])
            a = sorted((math.atan2(q[1] - c[1], q[0] - c[0]) % (2 * math.pi), i) for i, q in enumerate(arms))
            seq = []
            for (a0, i), (a1, _) in zip(a, a[1:] + [(a[0][0] + 2 * math.pi, 0)]):
                if a1 - a0 < math.radians(50):
                    raise ValueError("two arms of a roundabout too close together")
                seq += [self.net.jn(arms[i]), qc.arc(c, 25.0, a0, a1).p[1:-1]]
            seq.append(self.net.jn(arms[a[0][1]]))
            self.net.way(seq, {"highway": "tertiary", "oneway": "yes", "lanes": 1, "maxspeed": "15 mph", "junction": "roundabout",
                               "name": self.name().rsplit(" ", 1)[0] + " Circle"})

    # -- freeways and water
    def freeways(self, st: Streets):
        rng, net = self.rng, self.net
        cws = []
        for f in self.fw:
            F = self.far
            ax = line((f["at"], -F), (f["at"], F)) if f["axis"] == "v" else line((-F, f["at"]), (F, f["at"]))
            C = Path(self.warp(ax.p))
            off = MED / 2 + f["n"] / 2 * WF
            nm = ("North", "South") if f["axis"] == "v" else ("East", "West")
            f["mid"] = C
            f["cw"] = (Carriage(net, f"{f['name']} {nm[0]}", f["ref"], C.offset(off), f["n"], f["mph"]),
                       Carriage(net, f"{f['name']} {nm[1]}", f["ref"], C.offset(-off).rev(), f["n"], f["mph"]))
            cws += f["cw"]
        if self.sp["layout"] == "interchange":
            v, u = self.fw
            cloverleaf(net, (v["at"], u["at"]), u["cw"][0], u["cw"][1], v["cw"][0], v["cw"][1], f"{v['name']} / {u['name']}")
        for f in self.fw:
            hits = []
            for i, s in enumerate(st.S):
                x = _cross(s["path"], f["mid"])
                hits += [(i, a, b) for a, b in x]
            hits.sort(key=lambda t: (-RANKS[st.S[t[0]]["hw"]], rng.random()))
            took: list[float] = []
            far = [g_ for g_ in self.fw if g_ is not f]
            for i, a, b in hits:
                s = st.S[i]
                if s["bwd"] == 0 or RANKS[s["hw"]] < 1:
                    continue
                p = f["mid"].at(b)[0]
                gap = 1500.0 if self.easy else 620.0
                if any(abs(b - t) < gap for t in took) or abs(p[1 if f["axis"] == "v" else 0]) > self.half - (430.0) \
                        or np.max(np.abs(self.world(p))) > self.half - 200.0:
                    continue
                if far and self.sp["layout"] == "interchange" and np.hypot(*(p - np.array([self.fw[0]["at"], self.fw[1]["at"]]))) < 640.0:
                    continue
                took.append(b)
                self._diamond(st, i, a, f, b)
            if not took:  # (a freeway nobody can reach is not part of the place)
                raise ValueError("a freeway with no way on or off")
        if self.river is not None:
            f = self.river
            F, w = self.far, f["w"]
            ax = np.linspace(-F, F, 220)
            ph = rng.uniform(0, 6)
            wob = 9.0 * np.sin(ax / 140.0 + ph)
            wid = w + 5.0 * np.sin(ax / 95.0 + 2 * ph)
            A, B = np.stack([ax, f["at"] + wob + wid], 1), np.stack([ax, f["at"] + wob - wid], 1)
            if f["axis"] == "v":
                A, B = A[:, ::-1], B[:, ::-1]
            self.water.append(self.warp(np.vstack([A, B[::-1]])))
            poly = self.water[-1]
            for P, add in [(s["path"], s["spans"].append) for s in st.S] + [(c.path, lambda sp_, c=c: c.bridge(*sp_)) for c in cws]:
                for a, b in _wet(P, poly):
                    add((a - 22.0, b + 22.0, 1))
        for c in cws:
            c.build()

    def _diamond(self, st, i, a, f, b, reach=260.0, out=78.0):
        """Freeway over street i: a ramp to and from each direction, meeting the street at a signal."""
        P, net = st.S[i]["path"], self.net
        cross = P.at(a)[0]
        for cw in f["cw"]:
            s0 = cw.station(cross)
            _, h = cw.path.at(s0)
            r = right(h)
            q = max((a - out, a + out), key=lambda s: float((P.at(s)[0] - cross) @ r))
            J, hj = P.at(q)
            h2 = max((hj + math.pi / 2, hj - math.pi / 2), key=lambda x: math.cos(x - h))
            h2 = h + math.remainder(h2 - h, 2 * math.pi)
            nd = st.force(i, J)
            cw.bridge(s0 - 34.0, s0 + 34.0)
            n1, p, hh = cw.off_ramp(s0 - reach, DEC)
            ramp(net, f"{st.S[i]['name']} off-ramp", bez(p, hh, J, h2), n1, nd, 35, "a")
            n2, p, hh = cw.on_ramp(s0 + reach, ACC)
            ramp(net, f"{st.S[i]['name']} on-ramp", bez(J, h2, p, hh), nd, n2, 35, "b")

    # -- the lot
    def draw(self):
        getattr(self, "lay_" + self.sp["layout"])()
        if len(self.g.e) < 8:
            raise ValueError("hardly any streets")
        st = Streets(self.net)
        self.streets(st)
        self.freeways(st)
        st.build()
        self.rings()
        # not every junction on a main road has a light: some side streets just have a stop sign
        for nd, who in st.at.items():
            if nd not in self.net.signals or len(who) < 2:
                continue
            S = sorted((st.S[i] for i in who), key=lambda s: -RANKS[s["hw"]])
            wide = S[0]["fwd"] + S[0]["bwd"]
            p = self.nosignal if RANKS[S[1]["hw"]] >= 2 else max(self.nosignal, 0.45)
            if wide <= 4 and (RANKS[S[1]["hw"]] < 2 or self.nosignal) and self.rng.random() < p and not any(s["signal"] for s in S) \
                    and nd not in {n for w, t in self.net.ways if t["highway"].endswith("_link") for n in (w[0], w[-1])}:
                self.net.signals.discard(nd)
        self.st = st
        bad = qc.self_check(self.net, self.half, self.world, self.far * 0.9)
        if bad:
            raise ValueError("; ".join(bad[:3]))
        self.places()
        return self

    def places(self):
        rng = self.rng
        spots = []
        for s in self.st.S:
            for q in np.arange(60.0, s["path"].L - 40.0, 90.0):
                p = s["path"].at(q)[0]
                if np.max(np.abs(self.world(p))) < self.half - 140.0:
                    spots.append(p)
        rng.shuffle(spots)
        got: list = []
        kinds = rng.sample(_PLACE, len(_PLACE))
        for p in spots:
            if len(got) >= 10:
                break
            if all(np.hypot(*(p - q)) > 0.28 * self.half for q in got):
                key, val, nm = kinds[len(got)]
                self.net.poi(f"{rng.choice(_FIRST)} {nm}", key, val, p)
                got.append(p)

    def ll(self, p):
        w = self.world(p)
        s, we, n, e = bbox(self.sp)
        ky = EARTH_R * math.pi / 180
        return (s + n) / 2 + w[..., 1] / ky, (we + e) / 2 + w[..., 0] / (ky * math.cos(math.radians((s + n) / 2)))

    def buildings(self):
        """Along every street, by biome: towers in the middle of a big city, houses, barns, or nothing much."""
        rng, B = self.rng, BIOMES[self.sp["biome"]]
        lay = self.sp["layout"]
        core = {"downtown": 0.75, "grid": 0.4, "radial": 0.5, "coast": 0.45}.get(lay, 0.2) * self.half
        out, cells = [], {}
        lakes = [Path(np.vstack([w, w[:1]])) for w in self.water]

        def put(c, h, w, d, hh):
            r = math.hypot(w, d) / 2
            key = (int(c[0] // 45), int(c[1] // 45))
            for ix in range(key[0] - 1, key[0] + 2):
                for iy in range(key[1] - 1, key[1] + 2):
                    for q, r2 in cells.get((ix, iy), ()):
                        if np.hypot(*(q - c)) < (r + r2) * 0.80:
                            return
            if any(qc._inside(wp, c) for wp in self.water) or any(lk.dist(c) < r + 5.0 for lk in lakes):
                return
            if any(a["kind"] == "park" and qc._inside(a["poly"], c) for a in self.areas) or np.max(np.abs(self.world(c))) > self.half + 40.0:
                return
            cells.setdefault(key, []).append((c, r))
            u, v = np.array([math.cos(h), math.sin(h)]) * w / 2, np.array([-math.sin(h), math.cos(h)]) * d / 2
            out.append((round(hh, 1), np.array([c - u - v, c + u - v, c + u + v, c - u + v])))
        for s in sorted(self.st.S, key=lambda s: -RANKS[s["hw"]]):
            P = s["path"]
            half_w = (s["fwd"] + s["bwd"]) * 1.75
            q = 24.0
            while q < P.L - 24.0:
                c0, h = P.at(q)
                k = math.exp(-(float(np.hypot(*c0)) / core) ** 2)
                step = 26.0
                for side in (-1.0, 1.0):
                    if rng.random() > B["fill"] * (0.55 + 0.6 * k):
                        continue
                    if k > 0.25 and B["tall"] > 25:
                        w, d = rng.uniform(20, 32), rng.uniform(18, 28)
                        hh = max(8.0, B["tall"] * k * rng.uniform(0.15, 1.0))
                        step = 34.0
                    elif RANKS[s["hw"]] >= 2 and lay not in ("rural", "hills"):
                        w, d, hh = rng.uniform(16, 28), rng.uniform(13, 20), rng.uniform(5, 13)
                        step = 36.0
                    else:
                        w, d, hh = rng.uniform(9, 14), rng.uniform(8, 11), rng.uniform(4.5, 8.0)
                        step = 26.0 if lay not in ("rural", "hills") else 60.0
                    back = half_w + 6.0 + d / 2 + rng.uniform(1.0, 5.0 if k > 0.25 else 12.0)
                    put(c0 + right(h) * side * back, h, w, d, hh)
                q += step + rng.uniform(0.0, 8.0)
        els = []
        for k, (hh, poly) in enumerate(out):
            la, lo = self.ll(np.vstack([poly, poly[:1]]))
            els.append({"type": "way", "id": 900000 + k, "tags": {"building": "yes", "height": str(hh)},
                        "geometry": [{"lat": round(float(a), 8), "lon": round(float(b), 8)} for a, b in zip(la, lo)]})
        return {"elements": els}

    def terrain(self):
        """Rolling ground (npz fields as data/download/terrain.py writes them)."""
        _, hgt, lam = BIOMES[self.sp["biome"]]["hills"]
        rng = self.rng
        n = int((2 * self.half + 400) / 9)
        x = np.linspace(-1, 1, n) * (self.half + 200)
        X, Y = np.meshgrid(x, -x)
        Z = np.zeros((n, n))
        for q, (share, L) in enumerate(((0.55, lam * 1.7), (0.3, lam), (0.15, lam * 0.6))):
            for _ in range(3):
                a, ph = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
                k = 2 * math.pi / (L * rng.uniform(0.85, 1.2))
                Z += share * hgt / 3 * np.sin(k * (X * math.cos(a) + Y * math.sin(a)) + ph)
        s, w, n_, e = bbox(self.sp)
        f = (self.half + 200) / self.half
        cla, clo = (s + n_) / 2, (w + e) / 2
        return dict(z=(Z + 200.0).astype(np.float32), lon_w=clo - (e - w) / 2 * f, lon_e=clo + (e - w) / 2 * f,
                    lat_n=cla + (n_ - s) / 2 * f, lat_s=cla - (n_ - s) / 2 * f)


def _cross(A: Path, B: Path):
    """Where line A crosses line B: [(arc length on A, arc length on B)]."""
    a, r = A.p[:-1], np.diff(A.p, axis=0)
    c, q = B.p[:-1], np.diff(B.p, axis=0)
    den = r[:, None, 0] * q[None, :, 1] - r[:, None, 1] * q[None, :, 0]
    ok = np.abs(den) > 1e-9
    den = np.where(ok, den, 1.0)
    dx, dy = c[None, :, 0] - a[:, None, 0], c[None, :, 1] - a[:, None, 1]
    t = (dx * q[None, :, 1] - dy * q[None, :, 0]) / den
    u = (dx * r[:, None, 1] - dy * r[:, None, 0]) / den
    return [(float(A.s[i] + t[i, j] * (A.s[i + 1] - A.s[i])), float(B.s[j] + u[i, j] * (B.s[j + 1] - B.s[j])))
            for i, j in zip(*np.nonzero(ok & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)))]


def _wet(P: Path, poly):
    """Stretches of P that are over the water."""
    ss = np.arange(0.0, P.L, 3.0)
    wet = [qc._inside(poly, P.at(s)[0]) for s in ss]
    out = []
    for s, w in zip(ss, wet):
        if w and out and s - out[-1][1] < 60.0:
            out[-1][1] = float(s)
        elif w:
            out.append([float(s), float(s)])
    return out


def draw(seed: int) -> World:
    sp = spec(seed)
    why = []
    for k in range(TRIES):
        try:
            w = World(sp, k).draw()
            w.attempt, w.why = k, why
            return w
        except (ValueError, AssertionError, IndexError) as e:
            why.append(f"{type(e).__name__}: {e}"[:200])
    raise ValueError(f"world {seed} {sp}: no good drawing in {TRIES} tries:\n  " + "\n  ".join(why))


def env(seed: int) -> dict:
    """What the 3D view needs to dress the place (never sent to the brain)."""
    sp = spec(seed)
    return {k: sp[k] for k in ("seed", "biome", "layout", "time", "city", "state", "traffic", "people")}


def files(name: str) -> _FsPath:
    return WORLD_DIR / f"{name}.osm"


def generate(name: str) -> None:
    """Write the extract of world `name` (osm, buildings, water / parks, ground)."""
    w = draw(seed_of(name))
    net = w.net
    WORLD_DIR.mkdir(parents=True, exist_ok=True)
    ids = sorted(net.xy)
    la, lo = w.ll(np.array([net.xy[i] for i in ids]))
    L = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6" generator="fsd-remake worldgen">']
    for i, a, b in zip(ids, la, lo):
        sig = '<tag k="highway" v="traffic_signals"/>' if i in net.signals else ""
        L.append(f'<node id="{i}" lat="{a:.9f}" lon="{b:.9f}">{sig}</node>')
    for k, (nm, key, val, p) in enumerate(net.pois):
        a, b = w.ll(np.array(p))
        L.append(f'<node id="{max(ids) + 1 + k}" lat="{float(a):.9f}" lon="{float(b):.9f}"><tag k="name" v="{html.escape(nm)}"/><tag k="{key}" v="{val}"/></node>')
    for k, (refs, tags) in enumerate(net.ways):
        L.append(f'<way id="{5000 + k}">' + "".join(f'<nd ref="{r}"/>' for r in refs)
                 + "".join(f'<tag k="{a}" v="{html.escape(b)}"/>' for a, b in tags.items()) + "</way>")
    L.append("</osm>")
    f = files(name)
    f.with_name(f"{name}_buildings.json").write_text(json.dumps(w.buildings()))
    areas = [{"kind": "water", "poly": np.round(w.world(p), 2).tolist()} for p in w.water]
    areas += [{"kind": a["kind"], "poly": np.round(w.world(a["poly"]), 2).tolist()} for a in w.areas]
    f.with_name(f"{name}_areas.json").write_text(json.dumps(areas))
    if w.sp["relief"]:
        with open(f.with_name(f"{name}_terrain.npz"), "wb") as fh:
            np.savez_compressed(fh, **w.terrain())
    f.write_text("\n".join(L))


def clean(name: str) -> None:
    """The extract is only needed while the map is built."""
    for s in (".osm", "_buildings.json", "_areas.json", "_terrain.npz"):
        (WORLD_DIR / f"{name}{s}").unlink(missing_ok=True)


def source_hash() -> str:
    h = hashlib.sha1()
    for f in (__file__, qc.__file__):
        h.update(_FsPath(f).read_bytes())
    return h.hexdigest()[:16]


def main():
    import sys
    from .osm import load_osm
    for a in sys.argv[1:]:
        m = load_osm(f"world_{int(a)}")
        print(json.dumps({**env(int(a)), **{k: m.osm_meta[k] for k in ("lanes", "signals", "junctions", "destinations", "build_s")}}))


if __name__ == "__main__":
    main()
