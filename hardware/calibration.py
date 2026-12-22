"""Where a car's four cameras are and how each one bends light: pixels <-> directions <-> positions around the car.

One JSON file per car model (hardware/cars/*.json) gives, for FRONT, LEFT, RIGHT and REAR:

    mount       x, y, z   metres from the middle of the car, on the ground: forward, left, up
    aim         yaw, pitch, roll  degrees: yaw + = turned left, pitch + = tilted down, roll + = right side down
    size        [width, height] of the sensor image in pixels
    lens        {"model": "pinhole", "fx","fy","cx","cy", "dist": [k1,k2,p1,p2,k3]}    or
                {"model": "fisheye", "fx","fy","cx","cy", "k": [k1,k2,k3,k4]}   (Kannala-Brandt, as OpenCV)
    hfov_deg    how wide the lens sees (pixels beyond it are the dark rim of a fisheye)

Everything returned is in the vehicle frame (x forward, y left, z up, origin on the ground under the middle of
the car), the frame the driving brain's sensor messages are built in. Pure numpy, no simulator, no OpenCV.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CARS = Path(__file__).resolve().parent / "cars"
ORDER = ("front", "left", "right", "rear")


def _rot(yaw, pitch, roll):
    """Camera (x right, y down, z ahead) -> vehicle (x forward, y left, z up)."""
    cy, sy, cp, sp, cr, sr = (f(math.radians(a)) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])  # + tilts the nose down
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    axes = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
    return Rz @ Ry @ Rx @ axes


@dataclass
class Camera:
    name: str
    mount: tuple
    aim: tuple            # yaw, pitch, roll (deg)
    size: tuple
    lens: dict
    hfov_deg: float
    R: np.ndarray = field(init=False)
    t: np.ndarray = field(init=False)

    def __post_init__(self):
        if self.lens["model"] not in ("pinhole", "fisheye"):
            raise ValueError(f"{self.name}: unknown lens model {self.lens['model']!r}")
        self.R = _rot(*self.aim)
        self.t = np.array(self.mount, float)

    # ------------------------------------------------------------------ pixel -> direction
    def ray(self, u, v):
        """Unit direction(s) in the vehicle frame seen by pixel (u, v). Shape (..., 3)."""
        L = self.lens
        x = (np.asarray(u, float) - L["cx"]) / L["fx"]
        y = (np.asarray(v, float) - L["cy"]) / L["fy"]
        if L["model"] == "pinhole":
            x, y = self._undistort(x, y)
            d = np.stack([x, y, np.ones_like(x)], -1)
        else:
            r = np.hypot(x, y)
            th = self._theta(r)
            k = np.where(r > 1e-9, np.sin(th) / np.maximum(r, 1e-9), 1.0)
            d = np.stack([x * k, y * k, np.cos(th)], -1)
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return d @ self.R.T

    def _undistort(self, x, y):
        k1, k2, p1, p2, k3 = (list(self.lens.get("dist", ())) + [0.0] * 5)[:5]
        if not any((k1, k2, p1, p2, k3)):
            return x, y
        xu, yu = x, y
        for _ in range(12):  # fixed point: converges for real automotive lenses
            r2 = xu * xu + yu * yu
            rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            xu, yu = ((x - 2 * p1 * xu * yu - p2 * (r2 + 2 * xu * xu)) / rad,
                      (y - p1 * (r2 + 2 * yu * yu) - 2 * p2 * xu * yu) / rad)
        return xu, yu

    def _theta(self, r):
        k = (list(self.lens.get("k", ())) + [0.0] * 4)[:4]
        th = np.asarray(r, float).copy()
        if any(k):
            for _ in range(12):  # Newton on th(1 + k1 th^2 + ...) = r
                t2 = th * th
                f = th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - r
                g = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])))
                th = th - f / np.where(np.abs(g) < 1e-6, 1e-6, g)
        return th

    # ------------------------------------------------------------------ position -> pixel
    def project(self, P):
        """Vehicle-frame points (..., 3) -> (u, v, in view?, distance)."""
        q = (np.asarray(P, float) - self.t) @ self.R
        x, y, z = q[..., 0], q[..., 1], q[..., 2]
        dist = np.sqrt(x * x + y * y + z * z)
        L = self.lens
        r = np.hypot(x, y)
        th = np.arctan2(r, z)
        if L["model"] == "pinhole":
            zz = np.where(z > 1e-6, z, 1e-6)
            a, b = x / zz, y / zz
            k1, k2, p1, p2, k3 = (list(L.get("dist", ())) + [0.0] * 5)[:5]
            r2 = a * a + b * b
            rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            xd = a * rad + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)
            yd = b * rad + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b
            ok = z > 1e-6
        else:
            k = (list(L.get("k", ())) + [0.0] * 4)[:4]
            t2 = th * th
            rd = th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
            s = np.where(r > 1e-9, rd / np.maximum(r, 1e-9), 0.0)
            xd, yd = x * s, y * s
            ok = th <= math.radians(self.hfov_deg) / 2 + 1e-6
        u, v = xd * L["fx"] + L["cx"], yd * L["fy"] + L["cy"]
        ok = ok & (u >= 0) & (u < self.size[0]) & (v >= 0) & (v < self.size[1])
        return u, v, ok, dist

    # ------------------------------------------------------------------ detections -> positions
    def ground_point(self, u, v, ground_z=0.0, max_range=250.0):
        """Where the pixel's line of sight meets the road (vehicle frame), for the point where something
        touches the ground. NaN when it never does (at or above the horizon)."""
        d = self.ray(u, v)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = (ground_z - self.t[2]) / d[..., 2]
        k = np.where((d[..., 2] < -1e-6) & (k < max_range), k, np.nan)
        return self.t + d * k[..., None]

    def point_at(self, u, v, distance):
        """The point `distance` metres from the camera along the pixel's line of sight (vehicle frame)."""
        return self.t + self.ray(u, v) * np.asarray(distance, float)[..., None]

    def rad_per_px(self, u, v):
        """Angle one pixel covers here, sideways (how fine the picture is at this spot)."""
        a, b = self.ray(np.asarray(u, float) - 0.5, v), self.ray(np.asarray(u, float) + 0.5, v)
        return np.arccos(np.clip((a * b).sum(-1), -1, 1))


@dataclass
class CarCalibration:
    car: str
    wheelbase: float
    steer_ratio: float
    length: float
    width: float
    cameras: dict

    @classmethod
    def load(cls, path_or_name="generic_sedan"):
        p = Path(path_or_name)
        if not p.suffix:
            p = CARS / f"{path_or_name}.json"
        return cls.from_dict(json.loads(p.read_text()))

    @classmethod
    def from_dict(cls, d):
        cams = {}
        for name, c in d["cameras"].items():
            a = c["aim"]
            cams[name] = Camera(name, tuple(c["mount"][k] for k in ("x", "y", "z")),
                                (a.get("yaw", 0.0), a.get("pitch", 0.0), a.get("roll", 0.0)), tuple(c["size"]),
                                dict(c["lens"]), float(c["hfov_deg"]))
        out = cls(d["car"], float(d["wheelbase"]), float(d["steer_ratio"]), float(d["length"]), float(d["width"]), cams)
        out.check()
        return out

    def check(self):
        """Refuse a calibration that cannot be right, rather than place cars where they are not."""
        bad = []
        if set(self.cameras) != set(ORDER):
            bad.append(f"needs exactly {', '.join(ORDER)}; got {', '.join(sorted(self.cameras))}")
        look = {"front": 0.0, "left": 90.0, "right": -90.0, "rear": 180.0}
        for n, c in self.cameras.items():
            if abs(c.mount[0]) > self.length / 2 + 0.3 or abs(c.mount[1]) > self.width / 2 + 0.3:
                bad.append(f"{n}: mounted off the car {c.mount}")
            if not 0.2 <= c.mount[2] <= 3.5:
                bad.append(f"{n}: {c.mount[2]} m above the road")
            if n in look and abs((c.aim[0] - look[n] + 180) % 360 - 180) > 40:
                bad.append(f"{n}: looks {c.aim[0]} deg, not {look[n]}")
            if not (0 <= c.lens["cx"] <= c.size[0] and 0 <= c.lens["cy"] <= c.size[1]) or c.lens["fx"] <= 0 or c.lens["fy"] <= 0:
                bad.append(f"{n}: lens centre or focal length")
            if c.lens["model"] == "pinhole" and c.hfov_deg >= 170:
                bad.append(f"{n}: {c.hfov_deg} deg needs the fisheye model")
        if bad:
            raise ValueError(f"calibration of {self.car!r}: " + "; ".join(bad))

    def to_vehicle(self, camera, dets, ground_z=0.0):
        """Detections of one camera -> positions around the car. Each det: {"u","v"} of the point where it
        touches the road (range from the ground plane), or {"u","v","range"} (range given by the detector).
        Returns the same dicts with x, y, z, range, bearing (deg, + left) and sigma_m (1 pixel of error)."""
        cam = self.cameras[camera]
        out = []
        for d in dets:
            if d.get("range") is not None:
                P = cam.point_at(d["u"], d["v"], d["range"])
                near = cam.point_at(d["u"] + 1.0, d["v"], d["range"])
                sig = float(np.linalg.norm(near - P))
            else:
                P = cam.ground_point(d["u"], d["v"], ground_z)
                sig = float(np.linalg.norm(cam.ground_point(d["u"], d["v"] + 1.0, ground_z) - P))
            if not np.isfinite(P).all():
                continue
            out.append(dict(d, x=float(P[0]), y=float(P[1]), z=float(P[2]), camera=camera,
                            range=float(np.hypot(P[0], P[1])), bearing=math.degrees(math.atan2(P[1], P[0])), sigma_m=sig))
        return out
