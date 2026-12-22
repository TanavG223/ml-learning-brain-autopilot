"""Camera-only perception: 4 cameras (front, rear, left/right blind-spot), field of view, range from
resolution, and occlusion (line of sight blocked by other vehicles).

The planner can be run on what these cameras could actually see (Session.perception = "cameras")
instead of privileged ground truth. Objects briefly hidden stay "tracked" for `coast_s` (a real
tracker coasts through short occlusions).

Range model: an object is detectable when it spans at least `min_px` pixels horizontally.
    pixels = width_m / distance_m / rad_per_px   →   range = width_m / (min_px · rad_per_px)
with rad_per_px = HFOV / horizontal resolution (fisheye: approx. equidistant projection).
Defaults: car 1.8 m wide needs 20 px; pedestrian 0.5 m needs 10 px; cyclist 0.6 m needs 12 px.
These are typical numbers for modern CNN detectors (e.g. ~20 px objects in KITTI "hard" / BDD).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .agents import Actor, Ped


@dataclass
class Camera:
    name: str
    x: float  # mount, metres forward of vehicle centre
    y: float  # metres to the left
    yaw_deg: float  # optical axis, 0 = forward, +left
    hfov_deg: float
    res_w: int
    res_h: int
    model: str = ""
    lens: str = ""

    @property
    def rad_per_px(self):
        return math.radians(self.hfov_deg) / self.res_w

    def range_for(self, width_m: float, min_px: float) -> float:
        return width_m / (min_px * self.rad_per_px)

    def ranges(self):
        return {"vehicle": round(self.range_for(1.8, 20), 1), "pedestrian": round(self.range_for(0.5, 10), 1),
                "cyclist": round(self.range_for(0.6, 12), 1)}

    def to_json(self):
        return {"name": self.name, "x": self.x, "y": self.y, "yaw_deg": self.yaw_deg, "hfov_deg": self.hfov_deg,
                "res": [self.res_w, self.res_h], "ranges_m": self.ranges(), "model": self.model, "lens": self.lens}


def default_rig() -> list[Camera]:
    """4-camera rig — see docs/hardware_cameras.md for part numbers and the reasoning."""
    return [
        Camera("front", 0.6, 0.0, 0.0, 120.0, 3840, 2160, "8.3 MP automotive HDR (Sony IMX728 / onsemi AR0820)",
               "120° HFOV"),
        Camera("rear", -2.3, 0.0, 180.0, 100.0, 2880, 1860, "5.4 MP automotive HDR (Sony IMX490)", "100° HFOV"),
        Camera("left", 0.8, 0.95, 95.0, 190.0, 1920, 1536, "3 MP automotive HDR (Sony IMX623 / onsemi AR0341AT)",
               "190° fisheye"),
        Camera("right", 0.8, -0.95, -95.0, 190.0, 1920, 1536, "3 MP automotive HDR (Sony IMX623 / onsemi AR0341AT)",
               "190° fisheye"),
    ]


def _kind_class(o):
    if isinstance(o, Ped):
        return "pedestrian"
    k = getattr(o, "kind", "car")
    if k in ("ped", "child"):
        return "pedestrian"
    if k == "bike":
        return "cyclist"
    if k == "debris":
        return "debris"
    return "vehicle"


class Tracked(set):
    """Ids the rig is tracking (seen within the coast time); `.visible` are those seen this very frame."""
    visible: set = frozenset()


class CameraRig:
    def __init__(self, cams: list[Camera] | None = None, coast_s: float = 1.0, seed: int = 0):
        self.cams = cams or default_rig()
        import random as _r
        self.rng = _r.Random(seed * 101 + 3)
        self.blackout: dict[str, float] = {}   # camera -> until t (raindrop / spray / wiper smear)
        self.cues: dict | None = None          # what the cameras say about the scene (see scene_cues)
        self._cue_class = "dry"
        self._cue_vis = 3000.0
        self.coast_s = coast_s
        self.last_seen: dict[int, float] = {}
        self.visible: set[int] = set()
        self.tracked: set[int] = Tracked()
        self.per_cam: dict[str, list[int]] = {}
        self.occluded: list[int] = []

    def to_json(self):
        return [c.to_json() for c in self.cams]

    def update(self, world, max_range: float = 180.0):
        ego = world.ego
        objs = [o for o in world.objs if o is not ego and not getattr(o, "dead", False)]
        t = world.t
        ex, ey, eh = ego.x, ego.y, ego.h
        ce, se = math.cos(eh), math.sin(eh)
        near = [o for o in objs if (o.x - ex) ** 2 + (o.y - ey) ** 2 < max_range * max_range]
        self.per_cam = {c.name: [] for c in self.cams}
        vis = set()
        if near:
            # occluders: anything solid and tall-ish (vehicles, cyclists); peds/debris don't block
            occ = [o for o in near if _kind_class(o) in ("vehicle",)]
            if getattr(world, "_multilevel", False):
                # a truck up on an overpass (or down in a cutting) is above/below our line of sight:
                # it can't hide the car stopped on our own road
                occ = [o for o in occ if not world.levels_apart(ego, o)]
            OX = np.array([o.x for o in occ]) if occ else np.zeros(0)
            OY = np.array([o.y for o in occ]) if occ else np.zeros(0)
            OC = np.cos([o.h for o in occ]) if occ else np.zeros(0)
            OS = np.sin([o.h for o in occ]) if occ else np.zeros(0)
            HL = np.array([o.length / 2 for o in occ]) if occ else np.zeros(0)
            HW = np.array([o.width / 2 for o in occ]) if occ else np.zeros(0)
            occ_id = np.array([o.id for o in occ], int) if occ else np.zeros(0, int)
            # sample points per target
            pts, owner = [], []
            for i, o in enumerate(near):
                pts.append((o.x, o.y))
                owner.append(i)
                if _kind_class(o) in ("vehicle", "cyclist") and o.length > 1.0:
                    c, s = math.cos(o.h), math.sin(o.h)
                    for fx, fy in ((0.8, 0.8), (0.8, -0.8), (-0.8, 0.8), (-0.8, -0.8)):
                        dx, dy = fx * o.length / 2, fy * o.width / 2
                        pts.append((o.x + c * dx - s * dy, o.y + s * dx + c * dy))
                        owner.append(i)
            P = np.array(pts)
            own = np.array(owner)
            tid = np.array([near[i].id for i in own])
            cls = [_kind_class(near[i]) for i in own]
            width = np.array([{"vehicle": 1.8, "cyclist": 0.6, "pedestrian": 0.5, "debris": 1.0}[c] for c in cls])
            minpx = np.array([{"vehicle": 20, "cyclist": 12, "pedestrian": 10, "debris": 14}[c] for c in cls])
            wx = getattr(world, "weather", None)
            wx_on = wx is not None and wx.active
            if wx_on:
                c = wx.cur
                vis_m = wx.vis_at(ex, ey)
                # contrast-limited detection range (Koschmieder): lit vehicles a bit beyond the met.
                # visibility, people / bikes / debris well inside it
                rmax = np.array([{"vehicle": 1.15, "cyclist": 0.7, "pedestrian": 0.55, "debris": 0.45}[c_]
                                 for c_ in cls]) * vis_m
                # near the limit, detections flicker frame to frame
                with np.errstate(invalid="ignore"):
                    dist_e = np.hypot(P[:, 0] - ex, P[:, 1] - ey)
                p_det = np.clip((rmax - dist_e) / (0.35 * rmax), 0.0, 1.0)
                flick = np.array([self.rng.random() for _ in range(len(P))]) < p_det
                # raindrops / spray on a lens: a camera goes blind for a moment (front ones are wiped)
                for cam in self.cams:
                    if self.blackout.get(cam.name, -1.0) < t:
                        rate = 0.012 * c["rain"] + 0.006 * c["snow"]
                        if self.rng.random() < rate * (0.5 if cam.name.startswith("front") else 1.0):
                            self.blackout[cam.name] = t + self.rng.uniform(0.3, 1.2)
            for cam in self.cams:
                if wx_on and self.blackout.get(cam.name, -1.0) >= t:
                    self.per_cam[cam.name] = []
                    continue
                cx = ex + cam.x * ce - cam.y * se
                cy = ey + cam.x * se + cam.y * ce
                dx, dy = P[:, 0] - cx, P[:, 1] - cy
                dist = np.hypot(dx, dy)
                bearing = np.arctan2(dy, dx) - (eh + math.radians(cam.yaw_deg))
                bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
                ok = np.abs(bearing) <= math.radians(cam.hfov_deg) / 2
                ok &= dist <= width / (minpx * cam.rad_per_px)
                if wx_on:
                    ok &= flick
                if len(occ) and ok.any():
                    idx = np.nonzero(ok)[0]
                    blocked = self._blocked(cx, cy, P[idx], tid[idx], OX, OY, OC, OS, HL, HW, occ_id)
                    ok[idx[blocked]] = False
                seen = set(tid[ok].tolist())
                self.per_cam[cam.name] = sorted(seen)
                vis |= seen
        for i in vis:
            self.last_seen[i] = t
        self.visible = vis
        self.tracked = Tracked(i for i, ts in self.last_seen.items() if t - ts <= self.coast_s)
        self.tracked.visible = vis  # World.perceived_view coasts the rest instead of serving their true pose
        alive = {o.id for o in objs}
        for i in [i for i in self.last_seen if i not in alive or t - self.last_seen[i] > 10]:
            del self.last_seen[i]
        self.occluded = sorted(o.id for o in near if o.id not in self.tracked
                               and (o.x - ex) ** 2 + (o.y - ey) ** 2 < 80 * 80)
        self.cues = self.scene_cues(world)
        return self.tracked

    def scene_cues(self, world):
        """What an image classifier on these cameras reports about the scene: road surface class
        (dry / wet / snow — from sheen, spray, white cover), how far out it still detects things
        (visibility) and how degraded the image is. Noisy, sometimes wrong, and it only switches class
        after the evidence has held for a while."""
        wx = getattr(world, "weather", None)
        if wx is None or not wx.active:
            self._cue_class, self._cue_vis = "dry", 3000.0
            return {"class": "dry", "vis": 3000.0, "noise": 0.0}
        c = wx.cur
        # haze on a dry-looking road reads as "damp" (the classifier sees the mist, and fog wets roads)
        truth = "snow" if c["snow"] > 0.4 else ("wet" if c["rain"] > 0.12 else ("damp" if c["fog"] > 0.3 else "dry"))
        seen = truth if self.rng.random() > 0.08 else self.rng.choice(["dry", "damp", "wet", "snow"])
        if seen != self._cue_class:
            self._cue_votes = getattr(self, "_cue_votes", 0) + 1
            if self._cue_votes >= 15:  # ~1.5 s of consistent frames
                self._cue_class, self._cue_votes = seen, 0
        else:
            self._cue_votes = 0
        v = wx.vis_at(world.ego.x, world.ego.y) * max(0.5, 1.0 + self.rng.gauss(0.0, 0.12))
        self._cue_vis += (v - self._cue_vis) * 0.3
        noise = min(1.0, (2.0 * c["rain"] + 3.0 * c["fog"] + 2.0 * c["snow"]) / 3.0)
        return {"class": self._cue_class, "vis": float(self._cue_vis), "noise": float(noise)}

    @staticmethod
    def _blocked(cx, cy, P, tid, OX, OY, OC, OS, HL, HW, occ_id):
        """Segment (camera → point) vs oriented boxes, Liang–Barsky in each box frame. (Npts,) bool."""
        # box-frame coordinates of segment start/end: (M, N)
        sx = (cx - OX)[:, None]
        sy = (cy - OY)[:, None]
        ax = sx * OC[:, None] + sy * OS[:, None]
        ay = -sx * OS[:, None] + sy * OC[:, None]
        ex_ = P[None, :, 0] - OX[:, None]
        ey_ = P[None, :, 1] - OY[:, None]
        bx = ex_ * OC[:, None] + ey_ * OS[:, None]
        by = -ex_ * OS[:, None] + ey_ * OC[:, None]
        ddx, ddy = bx - ax, by - ay
        t0 = np.zeros_like(ax)
        t1 = np.ones_like(ax)
        hl, hw = HL[:, None], HW[:, None]
        for p, q in ((-ddx, ax + hl), (ddx, hl - ax), (-ddy, ay + hw), (ddy, hw - ay)):
            with np.errstate(divide="ignore", invalid="ignore"):
                r = q / p
            par = np.abs(p) < 1e-12
            outside = par & (q < 0)
            t1 = np.where(outside, -1.0, t1)
            neg = (p < 0) & ~par
            pos = (p > 0) & ~par
            t0 = np.where(neg, np.maximum(t0, r), t0)
            t1 = np.where(pos, np.minimum(t1, r), t1)
        hit = (t0 < t1) & (t1 > 0.0) & (t0 < 0.97)  # must block before reaching the target point
        hit &= occ_id[:, None] != tid[None, :]  # an object doesn't occlude itself
        return hit.any(axis=0)
