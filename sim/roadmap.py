"""Lane-graph road map shared by the simulator, planner and router."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Polyline

MPH = 0.44704  # m/s per mph
ZSTEP = 4.0  # lane height-profile spacing (m)


@dataclass(eq=False)
class Lane:
    id: str
    poly: Polyline
    width: float
    kind: str  # drive | bike | connector | ramp
    road: str
    speed_limit: float
    successors: list[str] = field(default_factory=list)
    predecessors: list[str] = field(default_factory=list)
    left: str | None = None  # same-direction neighbour usable for lane changes
    right: str | None = None
    # connectors through a signalised intersection
    signal: str | None = None
    phase: str | None = None  # ns | ns_left | ew | ew_left
    movement: str | None = None  # straight | left | right
    node: str | None = None
    # junctions without signals: "stop" (stop sign: full stop, then go in a gap), "yield" (give way without
    # having to stop) or None (has the right of way). pri: 2 = main-road through / right, 1 = main-road left
    # (gives way to oncoming), 0 = side street (gives way to both; equals go in order of arrival)
    control: str | None = None
    pri: int = 2
    # lane changes are prohibited past this arc length (solid line before intersections)
    lc_ok_until: float = 1e9
    aux: str | None = None  # highway auxiliary lane: "on" (accel lane) or "off" (decel lane)
    exit_name: str | None = None  # off-ramp name
    is_bike: bool = False
    freeway: bool = False  # interstate / freeway (or its ramp) on a real map: the nav map says so
    # grade level (OSM layer / bridge / tunnel): roads on different levels cross without meeting.
    # None = changes level (ramp ends, connectors between levels): interacts with everything.
    level: int | None = 0
    lvl_s0: float = 0.0  # the level is firm only between these arc lengths (ends next to a
    lvl_s1: float = 1e9  # different-level lane are transitional)
    zk: object = None  # rendered height (m) every ZSTEP along the lane (bridges / ramps); None = ground

    def z_at(self, s: float) -> float:
        zk = self.zk
        if zk is None:
            return 0.0
        f = min(max(s / ZSTEP, 0.0), len(zk) - 1.0)
        i = min(int(f), len(zk) - 2)
        t = f - i
        return float(zk[i] * (1.0 - t) + zk[i + 1] * t)

    @property
    def length(self) -> float:
        return self.poly.length


@dataclass
class Crosswalk:
    id: str
    node: str
    signal: str
    walk_group: str  # "ns" (peds walk north-south) | "ew"
    a: tuple[float, float]  # corner endpoints (ped path)
    b: tuple[float, float]
    poly: list[tuple[float, float]]
    marked: bool = True  # painted zebra (signalised); unsignalised corners are legal but unmarked crossings


@dataclass
class Destination:
    id: str
    name: str
    lane: str
    s: float
    x: float = 0.0
    y: float = 0.0


@dataclass
class SignalPlan:
    id: str
    x: float
    y: float
    offset: float
    heads: list[dict]
    # (name, duration). Name = active green key, or key+"_Y", or "AR"
    phases: tuple = (
        ("ns", 26.0), ("ns_Y", 3.5), ("AR", 1.5),
        ("ns_left", 7.0), ("ns_left_Y", 3.0), ("AR", 1.5),
        ("ew", 26.0), ("ew_Y", 3.5), ("AR", 1.5),
        ("ew_left", 7.0), ("ew_left_Y", 3.0), ("AR", 1.5),
    )
    walk_time: float = 12.0

    def __post_init__(self):
        self.cycle = sum(d for _, d in self.phases)

    def phase_at(self, t: float):
        tc = (t + self.offset) % self.cycle
        for name, dur in self.phases:
            if tc < dur:
                return name, tc, dur - tc
            tc -= dur
        return self.phases[-1][0], 0.0, 0.0

    permissive_left: bool = True  # flashing yellow arrow: left turns may go (yielding) on the through green

    def color(self, key: str, t: float) -> str:
        """G / Y / R, or "FY" = flashing yellow arrow (permissive left: go only if oncoming is clear)."""
        name, _, _ = self.phase_at(t)
        if name == key:
            return "G"
        if name == key + "_Y":
            return "Y"
        if self.permissive_left and key.endswith("_left"):
            base = key[:-5]
            if name == base:
                return "FY"
            if name == base + "_Y":
                return "Y"
        return "R"

    def time_to_change(self, t: float) -> float:
        return self.phase_at(t)[2]

    def time_left(self, key: str, t: float) -> float:
        """Seconds until the colour of movement `key` changes (G→Y, Y→R, or R→G)."""
        name, elapsed, rem = self.phase_at(t)
        col = self.color(key, t)
        if col != "R":
            return rem
        # red: walk forward through the cycle to the next green for this key
        tc = (t + self.offset) % self.cycle
        acc, started = 0.0, False
        for _ in range(2):
            for nm, dur in self.phases:
                if not started:
                    if tc < dur:
                        started = True
                        acc = dur - tc
                    else:
                        tc -= dur
                    continue
                if nm == key:
                    return acc
                acc += dur
        return acc

    def walk(self, group: str, t: float) -> str:
        """Pedestrian signal for peds walking parallel to `group` traffic."""
        name, elapsed, _ = self.phase_at(t)
        if name != group:
            return "DW"
        return "WALK" if elapsed < self.walk_time else "FDW"

    def groups(self) -> list[str]:
        """Signal groups of this junction ("ns", "ew", and "p3"... where three streets cross)."""
        out = ["ns", "ew"]
        for name, _ in self.phases:
            if name != "AR" and not name.endswith(("_Y", "_left")) and name not in out:
                out.append(name)
        return out

    def state(self, t: float) -> dict:
        st = {}
        for g in self.groups():
            st[g] = self.color(g, t)
            st[g + "_left"] = self.color(g + "_left", t)
        for g in self.groups():
            st["walk_" + g] = self.walk(g, t)
        return st


class RoadMap:
    def __init__(self, name: str):
        self.name = name
        self.lanes: dict[str, Lane] = {}
        self.signals: dict[str, SignalPlan] = {}
        self.crosswalks: list[Crosswalk] = []
        self.destinations: list[Destination] = []
        self.spawn_lanes: list[str] = []  # lanes where traffic enters the map
        self.bike_spawn_lanes: list[str] = []
        self.ped_graph: dict = {}  # node -> list[(node, edge_info)]
        self.ped_nodes: dict = {}  # node -> (x, y)
        self.ped_road_edges: list = []  # sidewalk edges along roads (for jaywalking)
        self.render: dict = {}  # surfaces / marks / labels for the visualizer
        self.node_z: dict = {}  # junction / ped-node id -> rendered height (bridges); absent = ground
        self.sig_z: dict = {}
        self.ped_z: dict = {}
        self.bounds = (0.0, 0.0, 1.0, 1.0)
        self.ruleset = "US-generic (sim)"

    def add_lane(self, lane: Lane):
        self.lanes[lane.id] = lane

    def link(self, a: str, b: str):
        self.lanes[a].successors.append(b)
        self.lanes[b].predecessors.append(a)

    def crosswalks_near(self, x, y, r):
        """Crosswalks whose centre is within r of (x, y) (grid lookup; real cities have thousands)."""
        g = getattr(self, "_cw_grid", None)
        if g is None or getattr(self, "_cw_grid_n", -1) != len(self.crosswalks):
            g = {}
            for cw in self.crosswalks:
                cx, cy = (cw.a[0] + cw.b[0]) / 2, (cw.a[1] + cw.b[1]) / 2
                g.setdefault((int(cx // 40), int(cy // 40)), []).append((cx, cy, cw))
            self._cw_grid, self._cw_grid_n = g, len(self.crosswalks)
        out = []
        k = int(r // 40) + 1
        ix, iy = int(x // 40), int(y // 40)
        for dx in range(-k, k + 1):
            for dy in range(-k, k + 1):
                for cx, cy, cw in g.get((ix + dx, iy + dy), ()):
                    if (cx - x) ** 2 + (cy - y) ** 2 <= r * r:
                        out.append(cw)
        return out

    def finalize(self):
        self._lane_ids = list(self.lanes)
        # coarse spatial index: sample every lane at ~4 m
        pts, owner, ss = [], [], []
        for i, lid in enumerate(self._lane_ids):
            ln = self.lanes[lid]
            s = np.arange(0.0, ln.length + 1e-6, 4.0)
            x, y, _ = ln.poly.at(s)
            pts.append(np.stack([x, y], 1))
            owner.append(np.full(len(s), i))
            ss.append(s)
        self._idx_pts = np.concatenate(pts)
        self._idx_owner = np.concatenate(owner)
        self._idx_s = np.concatenate(ss)
        for d in self.destinations:
            x, y, _ = self.lanes[d.lane].poly.at(d.s)
            d.x, d.y = float(x), float(y)

    def nearest_lane(self, x, y, kinds=("drive", "ramp")):
        d2 = (self._idx_pts[:, 0] - x) ** 2 + (self._idx_pts[:, 1] - y) ** 2
        order = np.argsort(d2)
        for k in order[:200]:
            ln = self.lanes[self._lane_ids[self._idx_owner[k]]]
            if ln.kind in kinds:
                return ln, float(self._idx_s[k])
        return None, 0.0

    def to_json(self) -> dict:
        lanes = []
        for ln in self.lanes.values():
            pts = ln.poly.pts
            step = max(1, len(pts) // 40)
            sel = pts[::step]
            if not np.array_equal(sel[-1], pts[-1]):
                sel = np.vstack([sel, pts[-1]])
            rec = {
                "id": ln.id, "pts": np.round(sel, 2).tolist(), "width": ln.width,
                "kind": "bike" if ln.is_bike else ln.kind, "road": ln.road,
            }
            if ln.zk is not None:
                ss = ln.poly.s[::step]
                if len(ss) < len(sel):
                    ss = np.append(ss, ln.length)
                rec["z"] = [round(ln.z_at(float(q)), 2) for q in ss]
            lanes.append(rec)
        return {
            "name": self.name,
            "bounds": list(self.bounds),
            "surfaces": self.render.get("surfaces", []),
            "marks": self.render.get("marks", []),
            "crosswalks": [{"id": c.id, "poly": [list(p) for p in c.poly], "z": c.z if getattr(c, "z", None) is not None else self.node_z.get(c.node, 0.0),
                            **({} if c.marked else {"marked": False})}
                           for c in self.crosswalks],
            "stoplines": self.render.get("stoplines", []),
            "signs": self.render.get("signs", []),
            "signals": [{"id": s.id, "heads": s.heads, "z": self.sig_z.get(s.id, 0.0)} for s in self.signals.values()],
            "lanes": lanes,
            "destinations": [{"id": d.id, "name": d.name, "x": round(d.x, 2), "y": round(d.y, 2)}
                             for d in self.destinations],
            "labels": self.render.get("labels", []),
            "piers": self.render.get("piers", []),
            "decks": self.render.get("decks", []),
            "buildings": self.render.get("buildings", []),
            **({"areas": self.render["areas"]} if self.render.get("areas") else {}),
            **({"terrain": self.render["terrain"], "building_z": self.render.get("building_z", [])}
               if self.render.get("terrain") else {}),
            **({"env": self.render["env"]} if self.render.get("env") else {}),
        }
