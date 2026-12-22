"""Which parts of the four camera images the detector looks at, and at what scale.

A detector cannot chew four full-size frames 10-30 times a second on a car computer, so, as production stacks do,
each camera's image is binned down, and the middle of the front image is also taken at near-native resolution to
see far. Still four cameras: `front_far` is a crop of the FRONT frame.

    view        from    what
    front       FRONT   whole width at 1/5 scale (near and wide: crossing traffic, close signals)
    front_far   FRONT   centre 31 degrees at 0.86 scale (cars to ~150 m, signals to ~100 m)
    left/right  LEFT, RIGHT   whole fisheye at 1/3 scale
    rear        REAR    whole width at 1/4.5 scale
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hardware.calibration import CarCalibration

# name, camera, out (W, H), scale, where the crop's middle sits: (u, v) as a share of the image
SPECS = (("front", "front", (768, 256), 5.0, (0.5, 0.5)),
         ("front_far", "front", (512, 288), 1.0 / 0.86, (0.5, 0.463)),
         ("left", "left", (640, 320), 3.0, (0.5, 0.5)),
         ("right", "right", (640, 320), 3.0, (0.5, 0.5)),
         ("rear", "rear", (640, 192), 4.5, (0.5, 0.5)))


@dataclass
class View:
    name: str
    camera: str
    size: tuple      # W, H of the picture the detector gets
    scale: float     # native pixels per picture pixel
    origin: tuple    # native pixel of the picture's top left corner
    cam: object      # hardware.calibration.Camera
    rays: np.ndarray = None   # (H, W, 3) direction of every picture pixel, vehicle frame; NaN off the lens
    fine: np.ndarray = None   # (H, W) angle per picture pixel (rad)

    def native(self, u, v):
        return self.origin[0] + (np.asarray(u, float) + 0.5) * self.scale, self.origin[1] + (np.asarray(v, float) + 0.5) * self.scale

    def ray(self, u, v):
        return self.cam.ray(*self.native(u, v))

    def project(self, P):
        """Vehicle-frame points -> (u, v, inside?, distance) in this picture."""
        u, v, ok, dist = self.cam.project(P)
        u, v = (u - self.origin[0]) / self.scale - 0.5, (v - self.origin[1]) / self.scale - 0.5
        return u, v, ok & (u >= 0) & (v >= 0) & (u <= self.size[0] - 1) & (v <= self.size[1] - 1), dist

    def crop(self, frame):
        """Cut this picture out of a full camera frame (H, W, 3 uint8), averaging when it shrinks."""
        W, H = self.size
        n = max(1, int(round(self.scale)))
        out = np.zeros((H, W, 3), np.float32)
        for k in range(n):  # n x n samples per picture pixel, taken along the diagonal pairs
            f = (k + 0.5) / n
            for g in ((f,) if n == 1 else (f, 1 - f)):
                u = np.clip((self.origin[0] + (np.arange(W) + f) * self.scale).astype(int), 0, frame.shape[1] - 1)
                v = np.clip((self.origin[1] + (np.arange(H) + g) * self.scale).astype(int), 0, frame.shape[0] - 1)
                out += frame[v[:, None], u[None, :]]
        return (out / (n * (1 if n == 1 else 2))).astype(np.uint8)


def build(car="generic_sedan"):
    """The detector's views for one car's calibration."""
    cal = car if isinstance(car, CarCalibration) else CarCalibration.load(car)
    out = []
    for name, cam, (W, H), scale, (cu, cv) in SPECS:
        c = cal.cameras[cam]
        o = (c.size[0] * cu - W * scale / 2, c.size[1] * cv - H * scale / 2)
        v = View(name, cam, (W, H), scale, o, c)
        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        nu, nv = v.native(uu, vv)
        rays = c.ray(nu, nv)
        off = (nu < 0) | (nv < 0) | (nu >= c.size[0]) | (nv >= c.size[1])
        if c.lens["model"] == "fisheye":
            ahead = c.R[:, 2]
            off |= np.arccos(np.clip(rays @ ahead, -1, 1)) > np.radians(c.hfov_deg) / 2
        rays[off] = np.nan
        v.rays = rays
        v.fine = c.rad_per_px(nu, nv) * scale
        out.append(v)
    return out
