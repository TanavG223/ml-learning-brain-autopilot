"""Ground heights for an OSM extract: public "terrarium" elevation tiles (AWS Open Data, Mapzen/Tilezen
"Terrain Tiles"; in the US these are USGS 3DEP bare-earth heights), mosaicked and saved next to the extract.

    python data/download/terrain.py charlotte_uptown

Writes datasets/osm/<name>_terrain.npz: z (float32 metres, row 0 = north), lat_n, lat_s, lon_w, lon_e of the
mosaic's outer edges, and the zoom. Decoding is done here (plain PNG, zlib) so no image library is needed.
Source data: public domain (USGS). Attribution for the tile service: Mapzen / Tilezen, AWS Open Data.
"""
from __future__ import annotations

import math
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "datasets" / "osm"
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
UA = "osm-research-client/0.1"
ZOOM = 14


def png_rgb(data: bytes) -> np.ndarray:
    """Decode an 8-bit RGB / RGBA, non-interlaced PNG to an (h, w, 3) uint8 array."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos, idat, w = 8, [], None
    while pos < len(data):
        n, typ = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if typ == b"IHDR":
            w, h, depth, ctype, _, _, lace = struct.unpack(">IIBBBBB", body)
            assert depth == 8 and ctype in (2, 6) and lace == 0, (depth, ctype, lace)
            bpp = 3 if ctype == 2 else 4
        elif typ == b"IDAT":
            idat.append(body)
        elif typ == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    for r in range(h):
        f = raw[r * (stride + 1)]
        line = np.frombuffer(raw, np.uint8, stride, r * (stride + 1) + 1).astype(np.int32)
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 255
        elif f == 1:
            cur = line.copy()
            for c in range(bpp):
                cur[c::bpp] = np.cumsum(line[c::bpp]) & 255
        else:  # 3 (average) and 4 (Paeth) depend on the pixel to the left as decoded: one at a time
            cur = line.copy()
            ln, pv = cur.tolist(), prev.tolist()
            for i in range(stride):
                a = ln[i - bpp] if i >= bpp else 0
                b = pv[i]
                if f == 3:
                    ln[i] = (ln[i] + ((a + b) >> 1)) & 255
                else:
                    c = pv[i - bpp] if i >= bpp else 0
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    ln[i] = (ln[i] + (a if pa <= pb and pa <= pc else (b if pb <= pc else c))) & 255
            cur = np.asarray(ln, np.int32)
        out[r] = cur
        prev = cur
    return out.reshape(h, w, bpp)[:, :, :3]


def tile_xy(lat, lon, z=ZOOM):
    n = 2 ** z
    return (lon + 180.0) / 360.0 * n, (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n


def tile_lat(y, z=ZOOM):
    return math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / 2 ** z))))


def fetch(name: str, bbox, pad=0.004):
    s, w, n, e = bbox
    x0, y0 = (int(v) for v in tile_xy(n + pad, w - pad))
    x1, y1 = (int(v) for v in tile_xy(s - pad, e + pad))
    tiles = OUT / "terrain_tiles" / name
    tiles.mkdir(parents=True, exist_ok=True)
    rows = []
    for ty in range(y0, y1 + 1):
        row = []
        for tx in range(x0, x1 + 1):
            f = tiles / f"{ZOOM}_{tx}_{ty}.png"
            if not f.exists():
                for attempt in range(5):
                    try:
                        req = urllib.request.Request(URL.format(z=ZOOM, x=tx, y=ty), headers={"User-Agent": UA})
                        f.write_bytes(urllib.request.urlopen(req, timeout=60).read())
                        break
                    except Exception as ex:  # noqa: BLE001
                        print("retry", tx, ty, repr(ex)[:80])
                        time.sleep(2 + 3 * attempt)
            px = png_rgb(f.read_bytes()).astype(np.float64)
            row.append(px[:, :, 0] * 256.0 + px[:, :, 1] + px[:, :, 2] / 256.0 - 32768.0)
        rows.append(np.concatenate(row, axis=1))
    z = np.concatenate(rows, axis=0).astype(np.float32)
    n_ = 2 ** ZOOM
    np.savez_compressed(OUT / f"{name}_terrain.npz", z=z, zoom=ZOOM, tx0=x0, ty0=y0,
                        lon_w=x0 / n_ * 360.0 - 180.0, lon_e=(x1 + 1) / n_ * 360.0 - 180.0,
                        lat_n=tile_lat(y0), lat_s=tile_lat(y1 + 1))
    print(f"{name}: {z.shape[1]}x{z.shape[0]} px, {z.min():.1f}..{z.max():.1f} m, tiles x {x0}-{x1} y {y0}-{y1}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from sim.maps.osm import LOCATIONS
    for nm in sys.argv[1:] or ["charlotte_uptown"]:
        fetch(nm, LOCATIONS[nm]["bbox"])
