"""The device's own four cameras (docs/hardware_cameras.md): where they are mounted on the car, which way
they look, how wide, and the horizontal resolution. The brain uses this to know what it *could* see."""
from __future__ import annotations

import math

# name, mount x (m forward of centre), mount y (m left), yaw (deg, +left), HFOV (deg), horizontal pixels
CAMERAS = (
    ("front", 0.6, 0.0, 0.0, 120.0, 3840),
    ("rear", -2.3, 0.0, 180.0, 100.0, 2880),
    ("left", 0.8, 0.95, 95.0, 190.0, 1920),
    ("right", 0.8, -0.95, -95.0, 190.0, 1920),
)


def rig():
    """[(name, x, y, yaw rad, half HFOV rad, rad per pixel)] — front camera first."""
    return [(n, x, y, math.radians(yaw), math.radians(fov) / 2, math.radians(fov) / px)
            for n, x, y, yaw, fov, px in CAMERAS]
