"""Pictures from the car's four cameras: rays cast into the simulated world, in plain numpy (no GPU, no browser).

The caller hands over the picture elements as plain arrays: per view the mount position and one direction per
pixel (vehicle frame: x forward, y left, z up). Any lens works, because the lens is already in the directions.

What is drawn: road surface and paint from the map, traffic-signal heads with their lit lamp, every road user
as shaded solids with wheels, windows, tail / brake / indicator lamps, roadside clutter (poles, trees, boxes,
a skyline: things a detector must *not* report), shadows under cars, and what weather and darkness do to a
picture (haze by distance, rain streaks, drops on the lens, sensor noise, headlight cones, lit lamps).

It is a drawing, not a photograph: a detector trained on it has to be retrained on real camera data before it
means anything on a real road. What it does test honestly is the whole chain behind a detector: ranges from
pixels, missed and doubled detections, late confirmation, lamps read by colour.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

from .agents import Ped, Vehicle

B = 16                    # pixel blocks used to skip work
RES, HALF = 0.2, 230.0    # ground picture: cell size and half extent (m)
GRASS, ROAD, WHITE, YELLOW, WALK = range(5)
PAL = np.array([[88, 104, 62], [86, 87, 90], [226, 226, 220], [214, 170, 52], [150, 148, 142]], np.float32)
HEIGHT = {"car": 1.5, "truck": 3.6, "bus": 3.2, "bike": 1.7, "moto": 1.6, "ped": 1.72, "child": 1.2, "debris": 0.55,
          "animal": 1.3}
PAINT = np.array([[205, 206, 208], [32, 33, 36], [120, 124, 130], [150, 26, 30], [28, 58, 120], [232, 232, 230],
                  [70, 84, 72], [168, 150, 120], [200, 120, 30], [60, 100, 150]], np.float32)
CLOTH = np.array([[40, 60, 120], [170, 40, 40], [50, 50, 54], [210, 200, 60], [70, 120, 70], [220, 220, 220],
                  [140, 90, 140], [230, 120, 40]], np.float32)
LIGHTS = {"day": (1.0, 0.0), "dusk": (0.42, 0.5), "night": (0.13, 1.0)}  # daylight, how much the headlights matter
LAMP = {"R": (255, 46, 34), "Y": (255, 196, 40), "G": (40, 240, 150), "FY": (255, 196, 40)}


def _hash(*k):
    return zlib.crc32(repr(k).encode())


# ---------------------------------------------------------------------------------------------- the map, drawn
class _Ground:
    """The map as a picture from above, drawn a neighbourhood at a time."""

    def __init__(self, m):
        self.m = m
        c = np.array([[*np.mean(ln.poly.pts, 0), ln.poly.length / 2] for ln in m.lanes.values()])
        self.lanes, self.c = list(m.lanes.values()), c
        self.tiles = {}

    def patch(self, x, y):
        key = (int(x // 90), int(y // 90))
        got = self.tiles.get(key)
        if got is None:
            if len(self.tiles) > 5:
                self.tiles.pop(next(iter(self.tiles)))
            got = self.tiles[key] = self._draw((key[0] + 0.5) * 90, (key[1] + 0.5) * 90)
        return got

    def _draw(self, cx, cy):
        n = int(2 * HALF / RES)
        img = np.zeros((n, n), np.uint8)
        x0, y0 = cx - HALF, cy - HALF

        def stamp(X, Y, v):
            i, j = ((X - x0) / RES).astype(np.int32).ravel(), ((Y - y0) / RES).astype(np.int32).ravel()
            ok = (i >= 0) & (j >= 0) & (i < n) & (j < n)
            if isinstance(v, np.ndarray):
                v = np.broadcast_to(v, X.shape).ravel()[ok]
            img[j[ok], i[ok]] = v

        near = np.nonzero(np.hypot(self.c[:, 0] - cx, self.c[:, 1] - cy) < HALF * 1.45 + self.c[:, 2])[0]
        lanes = [self.lanes[i] for i in near]
        along = {}
        for ln in lanes:
            s = np.arange(0.0, ln.length, RES * 0.8)
            x, y, h = ln.poly.at(s)
            along[ln.id] = (s, x[:, None], y[:, None], np.sin(h)[:, None], np.cos(h)[:, None])
        for extra, val in ((2.6, WALK), (0.9, ROAD)):  # pavement strip first, then the road over it
            for ln in lanes:
                s, x, y, sh, ch = along[ln.id]
                lo = ln.width / 2 + (extra if not ln.left else 0.1)
                hi = ln.width / 2 + (extra if not ln.right else 0.1)
                if val == WALK and (ln.freeway or ln.kind == "connector"):
                    continue
                d = np.arange(-lo, hi, RES * 0.8)[None, :]
                stamp(x + d * sh, y - d * ch, val)
        for ln in lanes:
            if ln.kind == "connector" or ln.node is not None or ln.is_bike:
                continue
            s, x, y, sh, ch = along[ln.id]
            dash = (np.mod(s, 12.0) < 3.0 if ln.freeway else np.mod(s, 9.0) < 3.0)
            for side, nb in ((-1, ln.left), (1, ln.right)):
                keep = dash if nb else np.ones(len(s), bool)
                d = np.array([side * (ln.width / 2 - 0.12), side * (ln.width / 2 + 0.02)])[None, :]
                stamp((x + d * sh)[keep], (y - d * ch)[keep], WHITE if nb or side > 0 else YELLOW)
            if ln.control in ("signal", "stop") or any(self.m.lanes[q].signal for q in ln.successors):
                e = s > ln.length - 0.45
                d = np.arange(-ln.width / 2, ln.width / 2, RES * 0.8)[None, :]
                stamp((x + d * sh)[e], (y - d * ch)[e], WHITE)
        for cw in self.m.crosswalks_near(cx, cy, HALF * 1.4):
            if not cw.marked:
                continue
            (ax, ay), (bx, by) = cw.a, cw.b
            L = math.hypot(bx - ax, by - ay)
            if L < 1:
                continue
            ux, uy = (bx - ax) / L, (by - ay) / L
            q = np.arange(0.0, L, RES * 0.8)
            q = q[np.mod(q, 1.2) < 0.6][:, None]
            d = np.arange(-1.4, 1.4, RES * 0.8)[None, :]
            stamp(ax + q * ux - d * uy, ay + q * uy + d * ux, WHITE)
        return img, x0, y0


def signal_heads(m):
    """Where the signal heads hang, as a map provider would ship it: [{"conns": [turn path ids], "x", "y", "z",
    "h" (direction of the traffic it faces)}]. One head per approach lane and phase, on the far side."""
    got = getattr(m, "_cam_heads", None)
    if got is not None:
        return got
    groups, reach = {}, {}
    for c in m.lanes.values():
        if c.signal is None:
            continue
        x, y, h = (float(v) for v in c.poly.at(0.0))
        ex, ey, _ = (float(v) for v in c.poly.at(c.length))
        groups.setdefault((round(x, 1), round(y, 1), round(h, 1)), {}).setdefault(c.phase, []).append((c.id, x, y, h))
        k = (c.signal, round(h, 0))
        reach[k] = max(reach.get(k, 12.0), min((ex - x) * math.cos(h) + (ey - y) * math.sin(h), 30.0))
    out = []
    for by in groups.values():
        for i, (ph, cs) in enumerate(sorted(by.items(), key=lambda q: str(q[0]))):
            _, x, y, h = cs[0]
            D = reach[(m.lanes[cs[0][0]].signal, round(h, 0))]
            off = 1.4 * i  # a second phase for the same lane hangs beside the first, on the left
            out.append({"conns": [c[0] for c in cs], "x": x + D * math.cos(h) - off * math.sin(h),
                        "y": y + D * math.sin(h) + off * math.cos(h), "z": 5.4, "h": h})
    m._cam_heads = out
    return out


# ---------------------------------------------------------------------------------------------- the pictures
class _View:
    def __init__(self, spec):
        d = np.asarray(spec["rays"], np.float32)
        self.H, self.W = d.shape[:2]
        if self.H % B or self.W % B:
            raise ValueError("view size must be a multiple of 16")
        self.name = spec["name"]
        self.pos = np.asarray(spec["pos"], np.float32)
        idx = np.arange(self.H * self.W).reshape(self.H // B, B, self.W // B, B).transpose(0, 2, 1, 3).reshape(-1)
        self.idx = idx
        self.d = d.reshape(-1, 3)[idx]
        ok = np.isfinite(self.d).all(1)
        self.dead = ~ok                      # outside the lens (fisheye corners)
        self.d[self.dead] = (0, 0, 1)
        blk = self.d.reshape(-1, B * B, 3)
        self.bdir = blk.mean(1)
        self.bdir /= np.maximum(np.linalg.norm(self.bdir, axis=1, keepdims=True), 1e-6)
        self.bang = np.arccos(np.clip((blk * self.bdir[:, None]).sum(2).min(1), -1, 1))
        with np.errstate(divide="ignore"):
            t = -self.pos[2] / self.d[:, 2]
        g = (self.d[:, 2] < -1e-4) & (t * np.hypot(self.d[:, 0], self.d[:, 1]) < HALF - 70.0) & ok
        self.g = np.nonzero(g)[0]
        self.gt = t[g].astype(np.float32)
        self.gx = self.pos[0] + self.d[g, 0] * self.gt
        self.gy = self.pos[1] + self.d[g, 1] * self.gt
        self.sky = np.nonzero(~g)[0]
        self.az = np.arctan2(self.d[~g, 1], self.d[~g, 0]).astype(np.float32)
        self.el = np.arcsin(np.clip(self.d[~g, 2], -1, 1)).astype(np.float32)
        fwd = self.d[:, 0] / np.maximum(np.hypot(self.d[:, 0], self.d[:, 1]), 1e-6)
        self.beam = (np.clip((fwd - 0.80) / 0.17, 0, 1) if self.pos[0] > 0 else np.zeros(len(fwd))).astype(np.float32)


class CamRenderer:
    def __init__(self, views, light="day", seed=0):
        self.views = [_View(v) for v in views]
        self.light = light
        self.rng = np.random.default_rng(seed)
        self.noise = self.rng.normal(0, 1, 1 << 20).astype(np.float32)
        self.grain = self.rng.uniform(0.86, 1.14, (256, 256)).astype(np.float32)
        self._ground, self._sky = {}, {}
        self.drops = {}

    # ------------------------------------------------------------------ what there is to draw
    def _solids(self, w):
        """Every visible thing as boxes in the car's frame: (owner, part, x, y, z0, z1, cos, sin, half L, half W, look)."""
        ego = w.ego
        ce, se = math.cos(ego.h), math.sin(ego.h)
        z_ego = (w.deck_z(ego) or 0.0) if w._multilevel else 0.0
        out, owners = [], []

        def add(owner, part, dx, dy, z0, z1, h, hl, hw, look):
            out.append((owner, part, dx, dy, z0, z1, math.cos(h), math.sin(h), hl, hw, look))

        for o in list(w.vehicles.values()) + list(w.peds.values()) + list(w.actors.values()):
            if o is ego or getattr(o, "dead", False):
                continue
            rx, ry = o.x - ego.x, o.y - ego.y
            if rx * rx + ry * ry > 170.0 ** 2:
                continue
            dx, dy = rx * ce + ry * se, -rx * se + ry * ce
            h = o.h - ego.h
            z = 0.0
            if w._multilevel:
                z = (w.deck_z(o) or 0.0) - z_ego
                if abs(z) > 3.0:
                    continue  # on another deck: hidden by the bridge itself
            animal = "animal" in o.flags
            kind = "animal" if animal else "ped" if isinstance(o, Ped) else getattr(o, "kind", "car")
            H = HEIGHT.get(kind, 1.5)
            i = len(owners)
            hl, hw = o.length / 2, o.width / 2
            brake = getattr(o, "a", 0.0) < -1.0
            blink = getattr(o, "blinker", None) if (w.t * 1.5 + o.id * 0.37) % 1.0 < 0.6 else None
            col = PAINT[_hash("p", o.id) % len(PAINT)]
            look = {"kind": kind, "col": col, "brake": brake, "blink": blink}
            owners.append({"kind": kind, "obj": o, "x": dx, "y": dy, "z": z + H / 2, "H": H, "h": h, "l": o.length,
                           "w": o.width, "brake": brake, "blink": blink})
            if kind in ("ped", "child"):
                look["col"] = CLOTH[_hash("c", o.id) % len(CLOTH)]
                hl, hw = max(hl, 0.16), max(hw, 0.22)
                add(i, "body", dx, dy, z, z + H, h, hl * 0.8, hw * 0.9, look)
            elif kind in ("bike", "moto"):
                look["col"] = CLOTH[_hash("c", o.id) % len(CLOTH)]
                add(i, "frame", dx, dy, z + 0.05, z + 0.95, h, hl, 0.09 if kind == "bike" else 0.2, look)
                add(i, "rider", dx, dy, z + 0.75, z + H, h, 0.22, 0.25, look)
            elif kind == "debris":
                add(i, "junk", dx, dy, z, z + H, h, hl, hw, look)
            elif kind == "animal":
                add(i, "deer", dx, dy, z, z + H * 0.8, h, max(hl, 0.55), max(hw * 0.7, 0.18), look)
                add(i, "junk", dx + math.cos(h) * max(hl, 0.55), dy + math.sin(h) * max(hl, 0.55), z + H * 0.75, z + H * 1.15,
                    h, 0.2, 0.1, look)
            elif kind in ("truck", "bus") or o.length > 6.5:
                add(i, "van", dx, dy, z + 0.35, z + H, h, hl, hw, look)
            else:
                add(i, "car", dx, dy, z + 0.2, z + 0.92, h, hl, hw, look)
                k = -0.08 * o.length
                add(i, "cabin", dx + k * math.cos(h), dy + k * math.sin(h), z + 0.92, z + H, h, hl * 0.52, hw * 0.84, look)
        return out, owners

    def _clutter(self, w, patch):
        """Roadside things nobody should be told about: poles, trees, signs, boxes."""
        ego = w.ego
        img, x0, y0 = patch
        ce, se = math.cos(ego.h), math.sin(ego.h)
        out = []
        cx, cy = int(ego.x // 14), int(ego.y // 14)
        for ix in range(cx - 5, cx + 6):
            for iy in range(cy - 5, cy + 6):
                h = _hash("k", ix, iy, w.map_name)
                if h % 100 > 42:
                    continue
                x, y = ix * 14 + (h >> 8) % 140 / 10, iy * 14 + (h >> 16) % 140 / 10
                j, i = int((y - y0) / RES), int((x - x0) / RES)
                if not (8 <= i < img.shape[0] - 8 and 8 <= j < img.shape[0] - 8) or \
                        img[j - 7:j + 8:7, i - 7:i + 8:7].max() in (ROAD, WHITE, YELLOW):
                    continue
                rx, ry = x - ego.x, y - ego.y
                dx, dy = rx * ce + ry * se, -rx * se + ry * ce
                kind, a = (h >> 24) % 5, (h >> 4) % 7 * 0.45 - ego.h
                c, s = math.cos(a), math.sin(a)
                look = {"kind": "clutter", "col": PAINT[(h >> 12) % len(PAINT)] * 0.8, "brake": False, "blink": None}
                if kind == 0:
                    out.append((-1, "junk", dx, dy, 0, 6.0, c, s, 0.08, 0.08, dict(look, col=PAINT[2] * 0.7)))
                elif kind in (1, 2):
                    out.append((-1, "junk", dx, dy, 0, 2.2, c, s, 0.14, 0.14, dict(look, col=np.array([84, 62, 44.0]))))
                    out.append((-1, "leaf", dx, dy, 2.0, 5.5, c, s, 1.5, 1.5, dict(look, col=np.array([48, 84, 40.0]))))
                elif kind == 3:
                    out.append((-1, "junk", dx, dy, 0, 2.2, c, s, 0.04, 0.04, dict(look, col=PAINT[2])))
                    out.append((-1, "junk", dx, dy, 2.0, 2.8, c, s, 0.03, 0.35, look))
                else:
                    out.append((-1, "junk", dx, dy, 0, 0.6 + (h >> 20) % 10 / 10, c, s, 0.4, 0.4, look))
        return out

    def _heads(self, w):
        ego = w.ego
        ce, se = math.cos(ego.h), math.sin(ego.h)
        lanes = w.map.lanes
        out = []
        for k, hd in enumerate(signal_heads(w.map)):
            rx, ry = hd["x"] - ego.x, hd["y"] - ego.y
            if rx * rx + ry * ry > 170.0 ** 2:
                continue
            out.append((k, rx * ce + ry * se, -rx * se + ry * ce, hd["z"], hd["h"] - ego.h,
                        w.lamp(lanes[hd["conns"][0]]), (lanes[hd["conns"][0]].phase or "").endswith("_left")))
        return out

    # ------------------------------------------------------------------ surfaces
    @staticmethod
    def _skin(part, look, p, face, hl, hw, z0, z1):
        """Colour of a point on a solid. p: box frame (forward, left, up from its floor 0..1). Returns rgb, glows."""
        n = len(p)
        rgb = np.empty((n, 3), np.float32)
        glow = np.zeros(n, bool)
        shade = np.choose(face, (0.78, 0.9, 1.12)).astype(np.float32)
        rgb[:] = look["col"]
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        ends = face == 0
        if part in ("car", "van"):
            zl, zh = (0.5, 0.82) if part == "car" else (0.10, 0.2)
            wheel = (face == 1) & (z < (0.42 if part == "car" else 0.14)) & (np.abs(np.abs(x) - 0.62 * hl) < 0.36)
            rgb[wheel] = 18
            rgb[(z < 0.08)] *= 0.4
            if part == "van":
                front = ends & (x > 0) & (z > 0.45) & (z < 0.85)
                rgb[front] = (34, 42, 52)
                if look["kind"] == "bus":
                    rgb[(face == 1) & (z > 0.5) & (z < 0.8) & (np.mod(x, 1.4) > 0.15)] = (34, 42, 52)
            else:
                rgb[ends & (z > 0.18) & (z < 0.36) & (np.abs(y) < 0.28)] = (210, 210, 205)  # plate
            lamp = ends & (z > zl) & (z < zh) & (np.abs(y) > 0.62 * hw)
            back, front = lamp & (x < 0), lamp & (x > 0)
            rgb[back] = (255, 40, 30) if look["brake"] else (118, 12, 14)
            rgb[front] = (250, 248, 236)
            glow |= front | (back if look["brake"] else False)
            if look["blink"] in ("left", "right"):
                sgn = 1 if look["blink"] == "left" else -1
                amber = (ends & (z > zl) & (z < zh) & (y * sgn > 0.8 * hw)) | \
                        ((face == 1) & (y * sgn > 0) & (z > zl) & (z < zh) & (np.abs(x) > hl - 0.4))
                rgb[amber] = (255, 160, 20)
                glow |= amber
        elif part == "cabin":
            glass = (face != 2) & (z > 0.12) & (z < 0.86)
            rgb[glass] = (36, 44, 54)
            hi = ends & (x < 0) & (z > 0.86) & (np.abs(y) < 0.25)
            if look["brake"]:
                rgb[hi] = (255, 40, 30)
                glow |= hi
        elif part == "body":
            rgb[z < 0.47] = look["col"][::-1] * 0.45 + 22
            rgb[(z > 0.86)] = (186, 140, 112)
        elif part == "frame":
            rgb[:] = 40
            if look["kind"] == "moto":
                b = ends & (x < 0) & (z > 0.55)
                rgb[b] = (255, 40, 30) if look["brake"] else (130, 14, 16)
        elif part == "rider":
            rgb[z > 0.72] = (225, 225, 230)
        elif part == "deer":
            rgb[:] = (128, 92, 60)
        rgb *= shade[:, None]
        return rgb, glow

    # ------------------------------------------------------------------ one frame
    def render(self, w, light=None):
        """{"images": {view: uint8 (H, W, 3)}, "objects": [what is there, car frame], "seen": {view: {i: (visible
        pixels, share not hidden)}}, "signals": [...], "seen_sig": {...}}. The lists are for training and
        scoring; the driving side is only ever given the pictures."""
        day, beam = LIGHTS[light or self.light]
        ego = w.ego
        G = self._ground.get(id(w.map))
        if G is None:
            self._ground = {id(w.map): _Ground(w.map)}
            G = self._ground[id(w.map)]
        patch = G.patch(ego.x, ego.y)
        solids, owners = self._solids(w)
        solids += self._clutter(w, patch)
        heads = self._heads(w)
        wx = getattr(w, "weather", None)
        on = wx is not None and wx.active
        cur = wx.cur if on else {"rain": 0.0, "fog": 0.0, "snow": 0.0}
        vis = max(wx.vis_at(ego.x, ego.y), 20.0) if on else 3000.0
        images, seen, seen_sig = {}, {}, {}
        for v in self.views:
            images[v.name], seen[v.name], seen_sig[v.name] = self._view(v, w, patch, solids, len(owners), heads, day, beam,
                                                                       cur, vis)
        return {"images": images, "objects": owners, "seen": seen, "signals": heads, "seen_sig": seen_sig}

    def _view(self, v, w, patch, solids, n_own, heads, day, beam, cur, vis):
        ego = w.ego
        img, x0, y0 = patch
        ce, se = math.cos(ego.h), math.sin(ego.h)
        N = len(v.d)
        rgb = np.empty((3, N), np.float32)  # (channel first: three times faster to work on)
        depth = np.full(N, 400.0, np.float32)
        glow = np.zeros(N, bool)
        ids = np.full(N, -1, np.int32)
        # road
        wx, wy = ego.x + v.gx * ce - v.gy * se - x0, ego.y + v.gx * se + v.gy * ce - y0
        i, j = (wx / RES).astype(np.int32), (wy / RES).astype(np.int32)
        cls = img[j, i]
        snow = cur["snow"] > 0.4
        pal = PAL.T
        if snow:
            pal = np.where(np.arange(len(PAL)) == GRASS, np.float32(222), pal * 0.55 + 95)
        elif cur["rain"] > 0.1:
            pal = pal * np.float32(0.72 if day > 0.5 else 0.6)
        grain = self.grain[j & 255, i & 255]
        for q in range(3):
            rgb[q, v.g] = pal[q][cls] * grain
        depth[v.g] = v.gt
        # sky and skyline
        a = ((v.az + ego.h) * (180 / math.pi) * 0.7).astype(np.int32) % 252
        tag = _hash("sky", int(ego.x // 220), int(ego.y // 220))
        if self._sky.get("tag") != tag:
            top = np.array([_hash(tag, k // 5) % 100 / 100.0 for k in range(252)], np.float32)
            hue = np.array([[(_hash(tag, k // 5, q) % 70) + 80 for q in range(3)] for k in range(252)], np.float32)
            self._sky = {"tag": tag, "top": np.where(top > 0.35, top * 0.13, 0.015).astype(np.float32), "hue": hue}
        top, hue = self._sky["top"], self._sky["hue"]
        blg = (v.el < top[a]) & (v.el > -0.06)
        up = 1 - 0.25 * np.clip(v.el, 0, 1)
        base = np.array([196, 212, 230], np.float32) if vis > 1500 else np.array([186, 190, 194], np.float32)
        blg = np.nonzero(blg)[0]
        el, az = v.el[blg], v.az[blg]
        wall = np.where((np.mod(el * 90, 1.0) > 0.45) & (np.mod((az + ego.h) * 70, 1.0) > 0.4), np.float32(0.62), np.float32(1))
        low = np.nonzero(v.el <= 0)[0]
        for q in range(3):
            sky = base[q] * up
            sky[low] = PAL[GRASS, q]
            sky[blg] = hue[a[blg], q] * wall
            rgb[q, v.sky] = sky
        # solids
        hits = np.zeros(n_own, np.int64)
        if solids:
            S = np.array([s[2:10] for s in solids], np.float32)
            C = np.stack([S[:, 0] - v.pos[0], S[:, 1] - v.pos[1], (S[:, 2] + S[:, 3]) / 2 - v.pos[2]], 1)
            R = np.sqrt(S[:, 6] ** 2 + S[:, 7] ** 2 + ((S[:, 3] - S[:, 2]) / 2) ** 2)
            D = np.linalg.norm(C, axis=1)
            ang = np.arcsin(np.clip(R / np.maximum(D, 1e-3), 0, 1))
            ang[D < R] = math.pi
            sep = np.arccos(np.clip((C / np.maximum(D, 1e-3)[:, None]) @ v.bdir.T, -1, 1))
            touch = sep <= ang[:, None] + v.bang[None, :]
            for k in np.argsort(D):
                bl = np.nonzero(touch[k])[0]
                if not len(bl):
                    continue
                own, part, dx, dy, zb, zt, ch, sh, hl, hw, look = solids[k]
                px = (bl[:, None] * (B * B) + np.arange(B * B)[None, :]).ravel()
                d = v.d[px]
                ox, oy, oz = v.pos[0] - dx, v.pos[1] - dy, v.pos[2]
                o = (ox * ch + oy * sh, -ox * sh + oy * ch, oz)
                r0 = d[:, 0] * ch + d[:, 1] * sh
                r1 = -d[:, 0] * sh + d[:, 1] * ch
                r2 = d[:, 2]
                lo, hi = np.full(len(px), -1e9, np.float32), np.full(len(px), 1e9, np.float32)
                face = np.zeros(len(px), np.int8)
                for ax, (oo, rr, m0, m1) in enumerate(((o[0], r0, -hl, hl), (o[1], r1, -hw, hw), (o[2], r2, zb, zt))):
                    inv = 1.0 / np.where(np.abs(rr) < 1e-7, 1e-7, rr)
                    t0, t1 = (m0 - oo) * inv, (m1 - oo) * inv
                    a0, a1 = np.minimum(t0, t1), np.maximum(t0, t1)
                    face[a0 > lo] = ax
                    lo, hi = np.maximum(lo, a0), np.minimum(hi, a1)
                hit = (lo < hi) & (lo > 0.05)
                if part == "car" or part == "van":  # the dark patch under it
                    gz = (~hit) & (r2 < -1e-3)
                    if gz.any():
                        tg = -v.pos[2] / r2[gz]
                        und = (np.abs(o[0] + r0[gz] * tg) < hl + 0.15) & (np.abs(o[1] + r1[gz] * tg) < hw + 0.25)
                        q = px[gz][und]
                        q = q[(ids[q] < 0) & (np.abs(depth[q] - tg[und]) < 0.5)]
                        rgb[:, q] *= 0.45
                if not hit.any():
                    continue
                t = lo[hit]
                P = np.stack([o[0] + r0[hit] * t, o[1] + r1[hit] * t, (o[2] + r2[hit] * t - zb) / max(zt - zb, 1e-3)], 1)
                fc = face[hit]
                q = px[hit]
                if part == "deer":
                    leg = (P[:, 2] < 0.5) & (np.abs(np.abs(P[:, 0]) - 0.8 * hl) > 0.09)
                    q, t, P, fc = q[~leg], t[~leg], P[~leg], fc[~leg]
                elif part == "leaf":
                    keep = ((P[:, 2] - 0.5) * 2) ** 2 + (P[:, 0] / hl) ** 2 * 0.5 + (P[:, 1] / hw) ** 2 * 0.5 < 1.0
                    q, t, P, fc = q[keep], t[keep], P[keep], fc[keep]
                if own >= 0:
                    hits[own] += len(q)
                nearer = t < depth[q]
                q, t = q[nearer], t[nearer]
                if not len(q):
                    continue
                col, gl = self._skin(part, look, P[nearer], fc[nearer], hl, hw, zb, zt)
                rgb[:, q], depth[q], glow[q] = col.T, t, gl
                ids[q] = own if own >= 0 else -2
        # signal heads: a black board with round lamps, facing the traffic they are for
        sig_seen = {}
        for k, dx, dy, z, h, colour, arrow in heads:
            c0 = np.array([dx - v.pos[0], dy - v.pos[1], z - v.pos[2]], np.float32)
            D = float(np.linalg.norm(c0))
            nx, ny = -math.cos(h), -math.sin(h)
            if D < 4.0 or (c0[0] * nx + c0[1] * ny) / D > -0.2:
                continue
            bl = np.nonzero(np.arccos(np.clip(v.bdir @ (c0 / D), -1, 1)) <= 1.1 / D + v.bang)[0]
            if not len(bl):
                continue
            px = (bl[:, None] * (B * B) + np.arange(B * B)[None, :]).ravel()
            d = v.d[px]
            den = d[:, 0] * nx + d[:, 1] * ny
            t = (c0[0] * nx + c0[1] * ny) / np.where(np.abs(den) < 1e-6, 1e-6, den)
            side = (t * d[:, 0] - c0[0]) * -ny + (t * d[:, 1] - c0[1]) * nx
            ht = t * d[:, 2] - c0[2]
            rows = 4 if arrow else 3
            Hh = rows * 0.2
            on_it = (t > 0) & (np.abs(side) < 0.32) & (np.abs(ht) < Hh + 0.12)
            q = px[on_it]
            tt = t[on_it]
            free = tt < depth[q]
            q, tt, side, ht = q[free], tt[free], side[on_it][free], ht[on_it][free]
            if not len(q):
                continue
            rgb[:, q], depth[q], glow[q], ids[q] = 20, tt, False, -2
            row = np.clip(((Hh - ht) / 0.4).astype(int), 0, rows - 1)
            cy = Hh - 0.2 - 0.4 * row
            rad = np.hypot(side, ht - cy)
            rgb[:, q[rad < 0.15]] = 44
            order = ("R", "Y", "FY", "G") if arrow else ("R", "Y", "G")
            show = colour in order or colour == "FY"
            if colour == "FY" and (w.t % 1.0) > 0.6:
                show = False
            if show:
                r_on = order.index(colour) if colour in order else 1
                lit = (row == r_on) & (rad < 0.155 + 0.0006 * D)  # (a bright lamp blooms a little)
                rgb[:, q[lit]] = np.array(LAMP[colour], np.float32)[:, None]
                glow[q[lit]] = True
            sig_seen[k] = (len(q), show)
        # light, air, lens, sensor
        lum = np.full(N, day, np.float32)
        if beam > 0:
            lum += beam * (0.75 * v.beam * np.exp(-depth / 38.0) + 0.10)
        lum[glow] = np.maximum(lum[glow], 1.0)
        haze = np.exp(np.minimum(depth, 400.0) * np.float32(-3.0 / vis))
        g = np.nonzero(glow)[0]
        haze[g] = np.sqrt(haze[g])  # lamps carry further
        air = (np.array([196, 200, 204], np.float32) if not snow else np.array([214, 216, 220], np.float32)) * max(day, 0.12)
        lum *= haze
        fog = 1 - haze
        k = int(self.rng.integers(0, len(self.noise) - N))
        sig = 2.5 + (7.0 if day < 0.3 else 3.0 if day < 0.6 else 0.0) + 3.0 * cur["rain"]
        grit = self.noise[k:k + N] * np.float32(sig)
        gain = np.float32(self.rng.uniform(0.93, 1.07))
        out = np.empty((N, 3), np.float32)
        for q in range(3):
            c = rgb[q] * lum + air[q] * fog + grit
            c *= gain
            c[v.dead] = 0
            out[v.idx, q] = c
        out = out.reshape(v.H, v.W, 3)
        rain = cur["rain"] + 0.7 * cur["snow"]
        if rain > 0.05:
            self._wet(out, v, rain, day, w.t)
        n = np.bincount(ids[ids >= 0], minlength=n_own) if n_own else np.zeros(0, int)
        vis_map = {i: (int(n[i]), float(n[i] / max(hits[i], 1))) for i in np.nonzero(n)[0].tolist()}
        return np.clip(out, 0, 255).astype(np.uint8), vis_map, sig_seen

    def _wet(self, out, v, rain, day, t):
        """Streaks in the air and drops on the glass (the front lens is wiped)."""
        rng = self.rng
        for _ in range(int(60 * rain * v.W / 640)):
            x, y, n = int(rng.integers(0, v.W)), int(rng.integers(0, v.H - 12)), int(rng.integers(4, 12))
            out[y:y + n, x] += 38 * max(day, 0.3)
        drops = self.drops.setdefault(v.name, [])
        drops[:] = [d for d in drops if d[3] > t]
        rate = 0.5 if v.name.startswith("front") else 1.0
        while len(drops) < 7 * rain * rate:
            drops.append((int(rng.integers(8, v.W - 24)), int(rng.integers(8, v.H - 24)), int(rng.integers(3, 8)),
                          t + float(rng.uniform(0.4, 3.0))))
        for x, y, r, _ in drops:
            q = out[max(y - r, 0):y + r, max(x - r, 0):x + r]
            q[:] = q.mean((0, 1)) * 0.7 + 0.3 * q[::-1, ::-1]
