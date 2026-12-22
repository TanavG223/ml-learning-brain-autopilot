"""The map the car carries (like a navigation / HD map bought from a map provider): lanes with their
geometry, how they connect, widths, speed limits, which junction and signal group a turn path belongs
to, crosswalks and named destinations. Built from plain map data handed over once when the drive
starts — never from the simulator's own map objects. Where the lights are is on the map; what they
show is only ever what the cameras read."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Polyline

ZSTEP = 4.0  # lane height-profile spacing (m), as the map data gives it


@dataclass(eq=False)
class Lane:
    id: str
    poly: Polyline
    width: float
    kind: str
    road: str
    speed_limit: float
    successors: list = field(default_factory=list)
    predecessors: list = field(default_factory=list)
    left: str | None = None
    right: str | None = None
    signal: str | None = None
    phase: str | None = None
    movement: str | None = None
    node: str | None = None
    control: str | None = None
    pri: int = 2
    lc_ok_until: float = 1e9
    aux: str | None = None
    exit_name: str | None = None
    is_bike: bool = False
    freeway: bool = False
    level: int | None = 0
    lvl_s0: float = 0.0
    lvl_s1: float = 1e9
    zk: object = None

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
    signal: str | None
    walk_group: str
    a: tuple
    b: tuple
    poly: list
    marked: bool = True


@dataclass
class Destination:
    id: str
    name: str
    lane: str
    s: float
    x: float = 0.0
    y: float = 0.0


LANE_KEYS = ("width", "kind", "road", "speed_limit", "successors", "predecessors", "left", "right", "signal",
             "phase", "movement", "node", "control", "pri", "lc_ok_until", "aux", "exit_name", "is_bike",
             "freeway", "level", "lvl_s0", "lvl_s1")


class HDMap:
    def __init__(self, data: dict):
        self.name = data["name"]
        self.cache_tag = data.get("cache_tag")
        self.bounds = tuple(data.get("bounds", (0.0, 0.0, 1.0, 1.0)))
        self.lanes: dict[str, Lane] = {}
        for rec in data["lanes"]:
            kw = {k: rec[k] for k in LANE_KEYS if k in rec}
            kw["successors"] = list(kw.get("successors", ()))
            kw["predecessors"] = list(kw.get("predecessors", ()))
            zk = rec.get("zk")
            ln = Lane(rec["id"], Polyline(rec["pts"]), **kw, zk=None if zk is None else np.asarray(zk, float))
            self.lanes[ln.id] = ln
        self.crosswalks = [Crosswalk(c["id"], c["node"], c.get("signal"), c.get("walk_group", ""),
                                     tuple(c["a"]), tuple(c["b"]), [tuple(p) for p in c["poly"]],
                                     c.get("marked", True)) for c in data.get("crosswalks", ())]
        self.destinations = [Destination(d["id"], d["name"], d["lane"], d["s"], d.get("x", 0.0), d.get("y", 0.0))
                             for d in data.get("destinations", ())]
        self._finalize()

    def _finalize(self):
        self._lane_ids = list(self.lanes)
        pts, owner, ss = [], [], []
        for i, lid in enumerate(self._lane_ids):
            ln = self.lanes[lid]
            s = np.arange(0.0, ln.length + 1e-6, 4.0)
            x, y, _ = ln.poly.at(s)
            pts.append(np.stack([x, y], 1))
            owner.append(np.full(len(s), i))
            ss.append(s)
        self._idx_pts = np.concatenate(pts) if pts else np.zeros((0, 2))
        self._idx_owner = np.concatenate(owner) if owner else np.zeros(0, int)
        self._idx_s = np.concatenate(ss) if ss else np.zeros(0)

    def nearest_lane(self, x, y, kinds=("drive", "ramp")):
        d2 = (self._idx_pts[:, 0] - x) ** 2 + (self._idx_pts[:, 1] - y) ** 2
        order = np.argsort(d2)
        for k in order[:200]:
            ln = self.lanes[self._lane_ids[self._idx_owner[k]]]
            if ln.kind in kinds:
                return ln, float(self._idx_s[k])
        return None, 0.0

    def crosswalks_near(self, x, y, r):
        """Crosswalks whose centre is within r of (x, y) (grid lookup)."""
        g = getattr(self, "_cw_grid", None)
        if g is None:
            g = {}
            for cw in self.crosswalks:
                cx, cy = (cw.a[0] + cw.b[0]) / 2, (cw.a[1] + cw.b[1]) / 2
                g.setdefault((int(cx // 40), int(cy // 40)), []).append((cx, cy, cw))
            self._cw_grid = g
        out = []
        k = int(r // 40) + 1
        ix, iy = int(x // 40), int(y // 40)
        for dx in range(-k, k + 1):
            for dy in range(-k, k + 1):
                for cx, cy, cw in g.get((ix + dx, iy + dy), ()):
                    if (cx - x) ** 2 + (cy - y) ** 2 <= r * r:
                        out.append(cw)
        return out


def is_hw(lane) -> bool:
    """Highway-type lane (mainline, ramps, metro connectors; interstates and their ramps on real maps)."""
    return lane.freeway or lane.id.startswith(("hw", "ramp", "conn_"))


def turn_path(lane) -> bool:
    """A path through a junction (car turn paths and the bike-lane ones beside them)."""
    return lane.kind == "connector" or lane.node is not None
