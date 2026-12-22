"""True-render inspector: contact sheets drawn by the REAL three.js viewer, in headless Chrome.

eval/view3d.py is a separate numpy renderer with its own idea of the map; this one loads viz/dist/inspect.html,
which builds the scene with the live app's own code (World, buildMap, signals, sky; clear daylight, no weather,
no websocket, no render loop) and renders every requested view exactly once into one contact-sheet PNG.
What is in the PNG is what the owner sees in the browser.

  python -m eval.inspect3d --map-json runs/map_now.json --tour bridges --limit 9
  python -m eval.inspect3d --map-json runs/inspect/map_terrain.json --at 120,-340 --at 800,950,45
  python -m eval.inspect3d --tour merges --start 12 --limit 6        (builds osm:charlotte_uptown, ~20 s)
  python -m eval.inspect3d --map-json M.json --views my_views.json   ([{name, pos:[x,y,z], target:[x,y,z], fov?}])

Views: --at x,y[,heading_deg] gives a chase view (12 m behind, 6 m up, along the heading) and an oblique aerial
(70 m up); --tour bridges|merges|signals|city|hot gives two views per site (eval.tour.sites() when a Session is
built; from the map JSON itself for bridges / signals / city / hot when --map-json is given); --views FILE is
passed through. Six views per sheet. Output: runs/inspect/<name>_NN.png (+ <name>_index.json), paths printed.

Safe next to the live demo: a throwaway http.server on a free localhost port (never 8766 / 8790) serves viz/dist
and the map / view files, Chrome runs headless with its own temporary profile at low priority, one frame per
view, and only the Chrome this script started is ever stopped.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import math
import os
import shutil
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path("runs/inspect")
DIST = ROOT / "viz" / "dist"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FORBIDDEN_PORTS = {8766, 8790}
PER_SHEET = 6
GPU_FLAGS = ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]
SOFT_FLAGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]


# ───────────────────────── heights from the map JSON ─────────────────────────

class Heights:
    """Ground / road heights read from the map JSON itself (terrain grid, lane heights), so the cameras stand
    where the rendered map is, whatever the Python map builder currently does."""

    def __init__(self, mj):
        t = mj.get("terrain")
        self.t = None
        if t and t.get("z"):
            self.t = (float(t["x0"]), float(t["y0"]), float(t["step"]), int(t["nx"]), int(t["ny"]),
                      np.asarray(t["z"], float).reshape(int(t["ny"]), int(t["nx"])))
        A, B, ZA, ZB, ids = [], [], [], [], []
        self.lane_ix = {}
        for ln in mj.get("lanes", ()):
            pts = ln.get("pts") or []
            z = ln.get("z")
            if len(pts) < 2:
                continue
            i0 = len(A)
            for i in range(len(pts) - 1):
                A.append(pts[i][:2])
                B.append(pts[i + 1][:2])
                ZA.append(z[i] if z and len(z) == len(pts) else np.nan)
                ZB.append(z[i + 1] if z and len(z) == len(pts) else np.nan)
            self.lane_ix[ln.get("id")] = (i0, len(A))
        self.A = np.asarray(A, float).reshape(-1, 2)
        self.B = np.asarray(B, float).reshape(-1, 2)
        self.ZA = np.asarray(ZA, float)
        self.ZB = np.asarray(ZB, float)

    def ground(self, x, y):
        """terrain height (0 on a map without terrain)"""
        if self.t is None:
            return 0.0
        x0, y0, st, nx, ny, Z = self.t
        fx = min(max((x - x0) / st, 0.0), nx - 1.0)
        fy = min(max((y - y0) / st, 0.0), ny - 1.0)
        i, j = min(int(fx), nx - 2), min(int(fy), ny - 2)
        u, v = fx - i, fy - j
        return float(Z[j, i] * (1 - u) * (1 - v) + Z[j, i + 1] * u * (1 - v) + Z[j + 1, i] * (1 - u) * v + Z[j + 1, i + 1] * u * v)

    def road(self, x, y, lane=None, near_z=None):
        """(z, heading, distance) of the nearest lane centreline point; `lane` restricts it to one lane id,
        `near_z` prefers the level closest to that height where roads cross over each other"""
        if not len(self.A):
            return self.ground(x, y), 0.0, math.inf
        lo, hi = self.lane_ix.get(lane, (0, len(self.A))) if lane is not None else (0, len(self.A))
        A, B = self.A[lo:hi], self.B[lo:hi]
        d = B - A
        L2 = np.maximum((d * d).sum(1), 1e-9)
        t = np.clip((((x - A[:, 0]) * d[:, 0] + (y - A[:, 1]) * d[:, 1]) / L2), 0.0, 1.0)
        px, py = A[:, 0] + d[:, 0] * t, A[:, 1] + d[:, 1] * t
        dist = np.hypot(px - x, py - y)
        z = self.ZA[lo:hi] * (1 - t) + self.ZB[lo:hi] * t
        k = int(dist.argmin())
        if near_z is not None:
            cand = np.nonzero(dist < dist[k] + 6.0)[0]
            zc = np.where(np.isnan(z[cand]), self.ground(x, y), z[cand])
            k = int(cand[np.abs(zc - near_z).argmin()])
        zk = float(z[k]) if not math.isnan(z[k]) else self.ground(float(px[k]), float(py[k]))
        return zk, float(math.atan2(d[k, 1], d[k, 0])), float(dist[k])


# ───────────────────────── views ─────────────────────────

def _view(name, pos, target, H, fov=None, floor=1.6):
    """camera never below the ground it stands on"""
    pos = [float(pos[0]), float(pos[1]), max(float(pos[2]), H.ground(pos[0], pos[1]) + floor)]
    v = {"name": name, "pos": [round(q, 2) for q in pos], "target": [round(float(q), 2) for q in target]}
    if fov:
        v["fov"] = fov
    return v


def views_at(tag, x, y, h, z, H):
    hx, hy = math.cos(h), math.sin(h)
    return [
        _view(f"{tag} chase", (x - hx * 12, y - hy * 12, z + 6.0), (x + hx * 25, y + hy * 25, z + 0.5), H),
        _view(f"{tag} aerial", (x - hx * 60 + hy * 22, y - hy * 60 - hx * 22, z + 70.0), (x, y, z), H),
    ]


def views_site(n, st, H):
    """two views of a tour site: what eval/tour.py shows, in the real renderer"""
    x, y, h, z = st["x"], st["y"], st["h"], st["z"]
    hx, hy = math.cos(h), math.sin(h)
    lab = f"{n} {st['label']}"[:40]
    g = H.ground(x, y)
    if st.get("side"):   # a bridge: stand on the ground beside it and look at the deck and what holds it up
        px, py = x - hx * 38 + hy * 48, y - hy * 38 - hx * 48
        first = _view(f"{lab} side", (px, py, H.ground(px, py) + 2.2), (x, y, g + (z - g) * 0.55), H)
    elif st.get("city"):  # a block of town, from street level upward
        first = _view(f"{lab} street", (x - hx * 150, y - hy * 150, g + 28.0), (x, y, g + 12.0), H)
    elif st.get("approach"):
        ax, ay, ah, az = st["approach"]
        cx, cy = math.cos(ah), math.sin(ah)
        first = _view(f"{lab} chase", (ax - cx * 11, ay - cy * 11, az + 5.0), (ax + cx * 30, ay + cy * 30, az), H)
    else:
        first = _view(f"{lab} approach", (x - hx * 45, y - hy * 45, z + 9.0), (x, y, z), H)
    if st.get("city"):
        bird = _view(f"{lab} aerial", (x - hx * 260, y - hy * 260, g + 330.0), (x, y, g), H)
    else:
        bird = _view(f"{lab} aerial", (x - hx * 45 + hy * 15, y - hy * 45 - hx * 15, z + 55.0), (x, y, z), H)
    return [first, bird]


def json_sites(mj, kind, H):
    """tour sites worked out from the map JSON alone (no Session): bridges, signals, city, hot"""
    out = []
    if kind == "bridges":
        cands = []
        for d in mj.get("decks", ()):
            pts, z = d.get("pts") or [], d.get("z") or []
            n = min(len(pts), len(z))
            if n < 2:
                continue
            g = d.get("g")
            clear = [z[i] - (g[i] if g and len(g) >= n else H.ground(pts[i][0], pts[i][1])) for i in range(n)]
            i = int(np.argmax(clear))
            if clear[i] < 4.0:
                continue
            a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
            cands.append((clear[i], pts[i][0], pts[i][1], math.atan2(b[1] - a[1], b[0] - a[0]), z[i]))
        seen = []
        for c, x, y, h, z in sorted(cands, reverse=True):
            if any(math.hypot(x - a, y - b) < 120 for a, b in seen):
                continue
            seen.append((x, y))
            out.append({"label": f"deck +{c:.0f}m", "x": x, "y": y, "h": h, "z": z, "side": True})
    elif kind == "signals":
        for s in mj.get("signals", ()):
            hs = [q for q in s.get("heads") or [] if q.get("x") is not None]
            if not hs:
                continue
            x = sum(q["x"] for q in hs) / len(hs)
            y = sum(q["y"] for q in hs) / len(hs)
            z = s.get("z")
            h = hs[0].get("heading", 0.0) + math.pi   # the way the traffic facing the first head travels
            out.append({"label": s.get("id", "sig"), "x": x, "y": y, "h": h,
                        "z": float(z) if z is not None else H.road(x, y)[0]})
    elif kind == "city":
        cell = {}
        for b in mj.get("buildings", ()):
            k = (int(b[1] // 350), int(b[2] // 350))
            cell[k] = cell.get(k, 0) + 1 + (b[0] > 40) * 6
        for (i, j), n_ in sorted(cell.items(), key=lambda kv: -kv[1]):
            x, y = i * 350 + 175.0, j * 350 + 175.0
            out.append({"label": f"{n_} bldgs", "x": x, "y": y, "h": 0.9, "z": H.ground(x, y), "city": True})
    elif kind == "hot":
        for h in json.loads(Path("runs/map_audit/hotspots.json").read_text()):
            out.append({"label": str(h["kinds"]), "x": h["x"], "y": h["y"], "h": 0.6, "z": H.road(h["x"], h["y"])[0]})
    else:
        raise SystemExit(f"--tour {kind} needs the lane graph: run without --sites json (a Session is built)")
    return out


def session_sites(m, kind, H):
    """eval.tour.sites() with heights re-read from the rendered JSON"""
    from eval.tour import sites
    out = []
    for st in sites(m, kind):
        s2 = {k: st[k] for k in ("label", "x", "y", "h") if k in st}
        s2["label"] = str(s2["label"])
        for k in ("side", "city"):
            if st.get(k):
                s2[k] = True
        s2["z"] = float(st["z"]) if st.get("side") else H.road(st["x"], st["y"], near_z=float(st.get("z", 0.0)))[0]
        if st.get("approach") is not None and not st.get("side"):
            lid, s0 = st["approach"]
            ln = m.lanes[lid]
            ax, ay, ah = (float(q) for q in ln.poly.at(s0))
            s2["approach"] = [ax, ay, ah, H.road(ax, ay, lane=lid)[0]]
        out.append(s2)
    return out


# ───────────────────────── local server ─────────────────────────

class _Handler(http.server.SimpleHTTPRequestHandler):
    """viz/dist plus /__f/<key> (registered files), POST /__sheet/<n> (the finished PNG), GET /__done/<n>"""

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        u = urlsplit(self.path)
        srv = self.server
        if u.path.startswith("/__f/"):
            p = srv.files.get(u.path[5:])
            if p is None or not Path(p).is_file():
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(Path(p).stat().st_size))
            self.end_headers()
            with open(p, "rb") as f:
                shutil.copyfileobj(f, self.wfile)
            return
        if u.path.startswith("/__done/"):
            try:
                info = json.loads(parse_qs(u.query).get("info", ["{}"])[0])
            except ValueError:
                info = {"ok": False, "error": "unreadable info"}
            srv.done[u.path[8:]] = info
            srv.event.set()
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self):
        u = urlsplit(self.path)
        if not u.path.startswith("/__sheet/"):
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        self.server.sheets[u.path[9:]] = self.rfile.read(n)
        self.send_response(204)
        self.end_headers()


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        # HTTPServer.server_bind() calls socket.getfqdn(), a reverse DNS lookup that can hang for half a minute
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]


def serve(dist):
    for _ in range(20):
        srv = _Server(("127.0.0.1", 0), functools.partial(_Handler, directory=str(dist)))
        if srv.server_address[1] not in FORBIDDEN_PORTS:
            break
        srv.server_close()
    else:
        raise SystemExit("no free port")
    srv.files, srv.done, srv.sheets, srv.event = {}, {}, {}, threading.Event()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ───────────────────────── headless Chrome ─────────────────────────

def _stop(proc):
    """stop the Chrome this script started (its own process group), nothing else"""
    if proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGTERM, 4.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            continue


def shoot(srv, key, url, out, size, profile, gpu, mode, timeout, verbose=False):
    """one contact sheet. mode 'post': the page sends its sheet canvas back as a PNG (exact pixels, and the
    page says when it is done); mode 'screenshot': Chrome's own --screenshot with a virtual-time budget."""
    cmd = [CHROME, "--headless=new", f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
           "--hide-scrollbars", "--mute-audio", "--disable-extensions", "--disable-background-networking",
           "--disable-sync", "--disable-component-update", "--force-device-scale-factor=1",
           f"--window-size={size[0]},{size[1]}", *(GPU_FLAGS if gpu else SOFT_FLAGS)]
    if mode == "screenshot":
        cmd += [f"--screenshot={out}", f"--virtual-time-budget={int(timeout * 1000)}"]
    cmd.append(url)
    srv.event.clear()
    srv.done.pop(key, None)
    srv.sheets.pop(key, None)
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=None if verbose else subprocess.DEVNULL,
                            start_new_session=True, preexec_fn=lambda: os.nice(10))
    try:
        while time.time() - t0 < timeout:
            if key in srv.done and (mode == "post" or proc.poll() is not None):
                break
            if proc.poll() is not None and mode == "post":
                break   # Chrome went away before the page reported
            srv.event.wait(0.2)
            srv.event.clear()
        if mode == "screenshot" and proc.poll() is None:
            try:
                proc.wait(max(1.0, timeout - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                pass
    finally:
        _stop(proc)
    info = srv.done.get(key)
    if mode == "post" and key in srv.sheets and len(srv.sheets[key]) > 1000:
        Path(out).write_bytes(srv.sheets[key])
    ok = bool(info and info.get("ok")) and Path(out).is_file() and Path(out).stat().st_size > 1000
    return ok, info, time.time() - t0


# ───────────────────────── main ─────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="osm:charlotte_uptown", help="map to build when --map-json is not given")
    ap.add_argument("--map-json", help="a ready map JSON (the object the live app receives as `map`)")
    ap.add_argument("--at", action="append", default=[], metavar="x,y[,heading_deg]")
    ap.add_argument("--views", help="JSON array of {name, pos:[x,y,z], target:[x,y,z], fov?} (sim coordinates)")
    ap.add_argument("--tour", choices=["bridges", "merges", "signals", "city", "hot"])
    ap.add_argument("--start", type=int, default=0, help="first tour site")
    ap.add_argument("--limit", type=int, default=9, help="number of tour sites (3 per sheet)")
    ap.add_argument("--sites", choices=["auto", "session", "json"], default="auto",
                    help="where tour sites come from: eval.tour.sites() on a built Session, or the map JSON itself "
                         "(auto: JSON when --map-json is given and the kind allows it)")
    ap.add_argument("--state", help="a state message JSON to freeze into the scene (ego, agents, plan, route)")
    ap.add_argument("--name", help="output name (default: the tour kind / 'at' / the views file name)")
    ap.add_argument("--tile", default="640x400")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--look", choices=["day", "dusk"], default="day")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dist", default=str(DIST), help="built viewer to serve (viz/dist)")
    ap.add_argument("--gpu", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--capture", choices=["post", "screenshot"], default="post")
    ap.add_argument("--timeout", type=float, default=150.0, help="seconds per sheet")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    dist = Path(a.dist)
    if not (dist / "inspect.html").is_file():
        raise SystemExit(f"{dist}/inspect.html not found: run `npm run build` in viz/ first")
    if not Path(CHROME).is_file():
        raise SystemExit(f"Chrome not found at {CHROME}")
    if not (a.at or a.views or a.tour):
        raise SystemExit("give --at, --views or --tour")
    tw, th = (int(q) for q in a.tile.lower().split("x"))
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="inspect3d_"))

    m = None
    want_session = not a.map_json or (a.tour and (a.sites == "session" or (a.sites == "auto" and a.tour == "merges")))
    if want_session:
        t0 = time.time()
        from harness.session import Session
        s = Session(a.map, "normal", seed=1)
        m = s.world.map
        print(f"built {a.map} in {time.time() - t0:.0f} s", file=sys.stderr)
    if a.map_json:
        map_path = Path(a.map_json)
        mj = json.loads(map_path.read_text())
        mj = mj.get("map", mj)
    else:
        mj = s.map_json()["map"]
        map_path = tmp / "map.json"
        map_path.write_text(json.dumps(mj))
    H = Heights(mj)

    views, index_sites = [], []
    if a.tour:
        if m is not None and a.sites != "json":
            ss = session_sites(m, a.tour, H)
        else:
            ss = json_sites(mj, a.tour, H)
        print(f"{len(ss)} {a.tour} sites", file=sys.stderr)
        for k, st in enumerate(ss[a.start:a.start + a.limit]):
            n = a.start + k
            views += views_site(n, st, H)
            index_sites.append({"n": n, "label": st["label"], "x": round(st["x"], 1), "y": round(st["y"], 1),
                                "z": round(st["z"], 1)})
    for k, spec in enumerate(a.at):
        q = [float(v) for v in spec.split(",")]
        z, h, _ = H.road(q[0], q[1])
        if len(q) > 2:
            h = math.radians(q[2])
        views += views_at(f"{q[0]:.0f},{q[1]:.0f}", q[0], q[1], h, z, H)
    if a.views:
        views += json.loads(Path(a.views).read_text())
    if not views:
        raise SystemExit("no views")
    name = a.name or a.tour or (Path(a.views).stem if a.views else "at")
    first_sheet = (a.start * 2) // PER_SHEET if a.tour else 0

    srv = serve(dist)
    port = srv.server_address[1]
    srv.files["map"] = str(map_path)
    if a.state:
        srv.files["state"] = str(Path(a.state))
    results, index = [], []
    use_gpu = a.gpu != "off"
    try:
        for si in range(0, len(views), PER_SHEET):
            chunk = views[si:si + PER_SHEET]
            n = first_sheet + si // PER_SHEET
            key = str(n)
            vp = tmp / f"views_{n}.json"
            vp.write_text(json.dumps(chunk))
            srv.files[f"views_{n}"] = str(vp)
            rows = math.ceil(len(chunk) / a.cols)
            size = (a.cols * tw, rows * th)
            out = out_dir / f"{name}_{n:02d}.png"
            if out.exists():
                out.unlink()
            url = (f"http://127.0.0.1:{port}/inspect.html?map=/__f/map&views=/__f/views_{n}&tw={tw}&th={th}"
                   f"&cols={a.cols}&look={a.look}&done={quote(f'/__done/{key}')}")
            if a.state:
                url += "&state=/__f/state"
            if a.capture == "post":
                url += f"&post={quote(f'/__sheet/{key}')}"
            ok, info, dt = False, None, 0.0
            tries = [True, False] if (use_gpu and a.gpu == "auto") else [use_gpu]
            for gpu in tries:
                profile = tempfile.mkdtemp(prefix="profile_", dir=tmp)
                ok, info, dt = shoot(srv, key, url, out, size, profile, gpu, a.capture, a.timeout, a.verbose)
                shutil.rmtree(profile, ignore_errors=True)
                if ok:
                    break
                use_gpu = False   # the GPU path failed once: stay on software for the rest of this run
                print(f"  sheet {n}: {'GPU' if gpu else 'software'} attempt failed"
                      f" ({(info or {}).get('error') or 'no report from the page'})", file=sys.stderr)
            if ok:
                print(out)
                extra = f"{dt:.1f} s, build {info.get('buildMs')} ms, {info.get('gl', '?')}"
                print(f"  {len(chunk)} views: {', '.join(v.get('name', '?') for v in chunk)}  [{extra}]", file=sys.stderr)
            else:
                print(f"FAILED {out}: {(info or {}).get('error') or 'no report from the page'}", file=sys.stderr)
            results.append(ok)
            index.append({"sheet": str(out), "ok": ok, "views": chunk})
        (out_dir / f"{name}_index.json").write_text(json.dumps({"map": a.map_json or a.map, "sites": index_sites,
                                                                "sheets": index}, indent=1))
    finally:
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(tmp, ignore_errors=True)
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
