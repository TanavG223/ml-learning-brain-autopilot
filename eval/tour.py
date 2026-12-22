"""3D tour of a whole map: renders a chase-cam and an aerial view of every site of a kind and packs them into
contact sheets (runs/tour/<kind>_NN.png, 12 sites per sheet, numbered) for a person to look through.

  kinds: merges   every freeway merge / diverge / lane-count change
         signals  every signalised junction
         bridges  every grade separation (a lane passing over another)
         hot      the worst spots of the last map audit (runs/map_audit/hotspots.json)

Usage:  python -m eval.tour --kind merges [--limit 48] [--sim rush_hour]
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.render_audit import Drawn
from eval.view3d import Cam, agents_of, render

OUT = Path("runs/tour")
TW, TH = 440, 280


def _png(img, path):
    H, W = img.shape[:2]
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(H))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


DIGITS = {  # 3x5 bitmap digits for tile numbers
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111"}


def _label(img, text, x0=6, y0=6, k=4):
    for ci, ch in enumerate(text):
        bm = DIGITS.get(ch)
        if bm is None:
            continue
        for i, bit in enumerate(bm):
            if bit == "1":
                r, c = divmod(i, 3)
                y, x = y0 + r * k, x0 + ci * 4 * k + c * k
                img[y:y + k, x:x + k] = (255, 80, 60)


def sites(m, kind):
    lanes = m.lanes
    out = []
    if kind in ("merges", "signals"):
        by = defaultdict(list)
        for ln in lanes.values():
            if ln.kind == "connector" and ln.node is not None:
                by[ln.node].append(ln)
        for node, cs in sorted(by.items()):
            fw = all(c.freeway for c in cs)
            preds = {p for c in cs for p in c.predecessors}
            succs = {q for c in cs for q in c.successors}
            if kind == "merges":
                if not fw or (len(preds) == len(succs) and len(cs) == len(preds)):
                    continue  # straight lane-for-lane continuation: nothing to see
            else:
                if not any(n.startswith(f"sig_{node}") or n == f"sig_{node}" for n in m.signals):
                    continue
            c = max(cs, key=lambda q: q.length)
            pr = lanes.get(next(iter(c.predecessors), None)) if c.predecessors else None
            x, y, h = c.poly.at(c.length / 2)
            out.append({"label": node, "x": float(x), "y": float(y), "h": float(h), "z": float(c.z_at(c.length / 2)),
                        "approach": (pr.id, max(pr.length - 30.0, 0.0)) if pr is not None else None})
    elif kind == "bridges":
        seen = []
        for ln in lanes.values():
            if ln.kind != "drive" or ln.zk is None or ln.length < 20:
                continue
            zs = np.array([ln.z_at(float(q)) for q in np.arange(0, ln.length, 4.0)])
            if zs.max() < 5.5:
                continue
            i = int(zs.argmax())
            x, y, h = ln.poly.at(i * 4.0)
            if any(math.hypot(x - a, y - b) < 120 for a, b in seen):
                continue
            seen.append((x, y))
            out.append({"label": ln.id, "x": float(x), "y": float(y), "h": float(h), "z": float(zs.max()),
                        "approach": (ln.id, max(i * 4.0 - 40.0, 0.0)), "side": True})
    elif kind == "city":
        # the built-up blocks: a grid of spots, densest first
        B = m.render.get("buildings", [])
        cell = defaultdict(int)
        for b in B:
            cell[(int(b[1] // 350), int(b[2] // 350))] += 1 + (b[0] > 40) * 6
        for (i, j), n_ in sorted(cell.items(), key=lambda kv: -kv[1]):
            out.append({"label": f"{n_} bldgs", "x": i * 350 + 175.0, "y": j * 350 + 175.0, "h": 0.9, "z": 0.0,
                        "approach": None, "city": True})
    elif kind == "hot":
        for h in json.loads(Path("runs/map_audit/hotspots.json").read_text()):
            out.append({"label": str(h["kinds"]), "x": h["x"], "y": h["y"], "h": 0.6, "z": 0.0, "approach": None})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="osm:charlotte_uptown")
    ap.add_argument("--kind", default="merges")
    ap.add_argument("--limit", type=int, default=48)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--sim")
    ap.add_argument("--ticks", type=int, default=0)
    a = ap.parse_args()
    from harness.session import Session
    s = Session(a.map, a.sim or "normal", seed=1)
    m = s.world.map
    mj = s.map_json()["map"]
    D = Drawn(mj)
    for _ in range(a.ticks):
        s.step()
    agents = agents_of(s.world) if a.sim else ()
    ss = sites(m, a.kind)
    print(f"{len(ss)} {a.kind} sites")
    ss = ss[a.start:a.start + a.limit]
    index = []
    sheet, n_sheet = [], 0
    for k, st in enumerate(ss):
        tiles = []
        if st["approach"] is not None:
            lid, s0 = st["approach"]
            ln = m.lanes[lid]
            x, y, h = ln.poly.at(s0)
            z = ln.z_at(s0)
            hx, hy = math.cos(h), math.sin(h)
            chase = Cam((x - hx * 11, y - hy * 11, z + 5.0), (x + hx * 30, y + hy * 30, z), W=TW, H=TH)
        else:
            hx, hy = math.cos(st["h"]), math.sin(st["h"])
            chase = Cam((st["x"] - hx * 45, st["y"] - hy * 45, st["z"] + 9), (st["x"], st["y"], st["z"]), W=TW, H=TH)
        hx, hy = math.cos(st["h"]), math.sin(st["h"])
        if st.get("side"):   # a bridge: stand on the ground beside it and look at the deck and its supports
            chase = Cam((st["x"] - hx * 38 + hy * 48, st["y"] - hy * 38 - hx * 48, 2.2),
                        (st["x"], st["y"], st["z"] * 0.55), W=TW, H=TH)
        if st.get("city"):   # a block of town: street level and from above
            chase = Cam((st["x"] - hx * 150, st["y"] - hy * 150, 28.0), (st["x"], st["y"], 12.0), W=TW, H=TH)
        bird = Cam((st["x"] - hx * 45 + hy * 15, st["y"] - hy * 45 - hx * 15, st["z"] + 55), (st["x"], st["y"], st["z"]),
                   W=TW, H=TH)
        if st.get("city"):
            bird = Cam((st["x"] - hx * 260, st["y"] - hy * 260, 330.0), (st["x"], st["y"], 0.0), W=TW, H=TH)
        for cam in (chase, bird):
            tiles.append(render(mj, D, cam, None, agents, radius=520.0 if st.get("city") else 260.0))
        pair = np.concatenate(tiles, axis=1)
        _label(pair, str(a.start + k))
        sheet.append(pair)
        index.append({"n": a.start + k, **{q: st[q] for q in ("label", "x", "y")}})
        if len(sheet) == 6 or k == len(ss) - 1:
            while len(sheet) < 6:
                sheet.append(np.zeros_like(sheet[0]))
            grid = np.concatenate([np.concatenate(sheet[i:i + 2], axis=1) for i in range(0, 6, 2)], axis=0)
            p = OUT / f"{a.kind}_{a.start // 6 + n_sheet:02d}.png"
            _png(grid, p)
            print(p)
            n_sheet += 1
            sheet = []
    (OUT / f"{a.kind}_index.json").write_text(json.dumps(index, indent=0))


def _read_png(path):
    data = Path(path).read_bytes()
    i = 8
    W = H = None
    idat = b""
    while i < len(data):
        n = struct.unpack(">I", data[i:i + 4])[0]
        t = data[i + 4:i + 8]
        d = data[i + 8:i + 8 + n]
        if t == b"IHDR":
            W, H = struct.unpack(">II", d[:8])
        elif t == b"IDAT":
            idat += d
        i += 12 + n
    raw = zlib.decompress(idat)
    rows = [raw[r * (W * 3 + 1) + 1:(r + 1) * (W * 3 + 1)] for r in range(H)]
    return np.frombuffer(b"".join(rows), np.uint8).reshape(H, W, 3).copy()


if __name__ == "__main__":
    main()
