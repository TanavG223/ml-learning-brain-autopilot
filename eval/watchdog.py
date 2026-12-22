"""Live crash watcher: a read-only websocket client of the live server that audits every streamed state.

    uv run --with websockets python -m eval.watchdog                       # ws://127.0.0.1:8790/ws
    uv run --with websockets python -m eval.watchdog --url ws://127.0.0.1:8790/ws --out runs/watchdog

IMPORTANT: server/app.py runs one private Session per websocket connection, so this client watches
its OWN session (default map/stress/tour of the server), not the browser's. It sends nothing unless
--reset is given (which only affects its own private session), e.g.
    --reset '{"cmd":"reset","map":"metro","stress":"extreme","tour":true}'

Per state frame (independent geometry, eval/geom2d.py) it flags:
    overlap           ego box overlaps an agent box (penetration > 2 cm)
    missed_collision  overlap with no `collision` event and no metrics.collisions increase within 3 frames
    sim_collision     the server reported a collision (event or counter) — logged even if never seen overlapping
    near_miss         body gap < 0.3 m (one per approach, updated to the minimum)
    teleport          ego moved > v*dt + 1 m between consecutive sim instants
    nan / stall       non-finite state / no frame for > 5 s while connected
Each incident (time, ids, kinds, gap, ego speed, planner reason, 3 s ring of states before it) goes to
<out>/incidents.jsonl and a readable line to <out>/incidents.log, and one alert line to stdout.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np

from eval.geom2d import gap_many, penetration_many

ROOT = Path(__file__).resolve().parent.parent
PEN_EPS = 0.02
NEAR = 0.3


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Watch:
    def __init__(self, out: Path, ring_s=3.0):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.jsonl = open(out / "incidents.jsonl", "a", buffering=1)
        self.log = open(out / "incidents.log", "a", buffering=1)
        self.ring: deque = deque()
        self.ring_s = ring_s
        self.reset_state()
        self.frames = 0
        self.n_inc = 0

    def reset_state(self):
        self.ring.clear()
        self.prev = None
        self.contact: dict = {}
        self.pending: dict = {}  # id -> (frames waited, incident)
        self.near: dict = {}
        self.ncol = None
        self.map_name = None

    def write(self, inc):
        self.n_inc += 1
        inc["wall"] = time.strftime("%Y-%m-%d %H:%M:%S")
        line = (f"{inc['wall']} t={inc.get('t')} {inc['kind'].upper():16s} "
                + " ".join(f"{k}={inc[k]}" for k in ("other_id", "other_kind", "gap_m", "pen_m", "ego_v", "flags",
                                                      "jump_m", "text") if k in inc)
                + f" | {str(inc.get('reason', ''))[:120]}")
        print("ALERT " + line, flush=True)
        self.log.write(line + "\n")
        self.jsonl.write(json.dumps(inc, default=str) + "\n")

    def note(self, text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
        print(line, flush=True)
        self.log.write(line + "\n")

    def on_state(self, st):
        self.frames += 1
        t = st.get("t")
        ego = st.get("ego") or {}
        reason = (st.get("plan") or {}).get("reason", "")
        metrics = st.get("metrics") or {}
        events = st.get("events") or []
        if self.prev is not None and t is not None and t < self.prev["t"] - 1e-6:
            self.note(f"sim time went backwards {self.prev['t']} -> {t}: reset / new session")
            self.reset_state()
        vals = [ego.get(k) for k in ("x", "y", "h", "v")]
        if any(v is None or not math.isfinite(v) for v in vals):
            self.write({"kind": "nan", "t": t, "ego": ego, "reason": reason})
            return
        ex, ey, eh, ev = vals
        el, ew = ego.get("l", 4.7), ego.get("w", 1.9)
        agents = st.get("agents") or []
        bad = [a for a in agents if not all(isinstance(a[i], (int, float)) and math.isfinite(a[i]) for i in (2, 3, 4))]
        if bad:
            self.write({"kind": "nan", "t": t, "ids": [a[0] for a in bad][:10], "reason": reason})
            agents = [a for a in agents if a not in bad]
        # ring buffer of compact states
        near_list = [a for a in agents if abs(a[2] - ex) < 40 and abs(a[3] - ey) < 40]
        self.ring.append({"t": t, "ego": [ex, ey, eh, ev, ego.get("a"), ego.get("lane")], "agents": near_list,
                          "reason": reason, "collisions": metrics.get("collisions")})
        while self.ring and t is not None and self.ring[0]["t"] is not None and t - self.ring[0]["t"] > self.ring_s:
            self.ring.popleft()
        base = {"t": t, "ego_v": round(ev, 2), "ego": {"x": ex, "y": ey, "h": eh, "v": ev, "a": ego.get("a"),
                                                       "lane": ego.get("lane"), "mode": ego.get("mode")},
                "reason": reason, "map": self.map_name}
        # server-side collision reports
        col_events = [e for e in events if e.get("kind") == "collision"]
        ncol = metrics.get("collisions")
        col_now = bool(col_events) or (self.ncol is not None and ncol is not None and ncol > self.ncol)
        for e in col_events:
            self.write({**base, "kind": "sim_collision", "text": e.get("text"), "event_t": e.get("t"),
                        "ring": list(self.ring)})
        if not col_events and self.ncol is not None and ncol is not None and ncol > self.ncol:
            self.write({**base, "kind": "sim_collision", "text": f"metrics.collisions {self.ncol}->{ncol} (no event)",
                        "ring": list(self.ring)})
        self.ncol = ncol
        # teleport
        if self.prev is not None and t is not None and t > self.prev["t"]:
            dt = t - self.prev["t"]
            jump = math.hypot(ex - self.prev["x"], ey - self.prev["y"])
            lim = max(ev, self.prev["v"]) * dt + 1.0
            looped = any("Looping back" in e.get("text", "") or "Reset" in e.get("text", "") for e in events)
            if jump > lim and not looped:
                self.write({**base, "kind": "teleport", "jump_m": round(jump, 2), "limit_m": round(lim, 2),
                            "dt": round(dt, 3)})
        self.prev = {"t": t, "x": ex, "y": ey, "v": ev}
        # geometry
        ebox = (ex, ey, eh, el, ew)
        seen = set()
        if near_list:
            B = np.array([[a[2], a[3], a[4], a[6], a[7]] for a in near_list], float)
            d = np.hypot(B[:, 0] - ex, B[:, 1] - ey)
            R = np.hypot(B[:, 3], B[:, 4]) / 2 + math.hypot(el, ew) / 2 + 1.0
            idx = np.nonzero(d < R)[0]
            if len(idx):
                gaps = gap_many(ebox, B[idx])
                pens = penetration_many(ebox, B[idx])
                for k, i in enumerate(idx):
                    a = near_list[i]
                    aid, g, pen = a[0], float(gaps[k]), float(pens[k])
                    info = {"other_id": aid, "other_kind": a[1], "flags": a[8], "other_v": a[5],
                            "rel": [round(a[2] - ex, 2), round(a[3] - ey, 2)]}
                    if pen > PEN_EPS:
                        seen.add(aid)
                        if aid not in self.contact:
                            inc = {**base, **info, "kind": "overlap", "pen_m": round(pen, 3), "gap_m": 0.0,
                                   "sim_reported": col_now, "ring": list(self.ring)}
                            self.contact[aid] = {"t0": t, "max_pen": pen}
                            if col_now:
                                self.write(inc)
                            else:
                                self.pending[aid] = [0, inc]
                        else:
                            self.contact[aid]["max_pen"] = max(self.contact[aid]["max_pen"], pen)
                    elif g < NEAR:
                        ep = self.near.get(aid)
                        if ep is None:
                            self.near[aid] = {"min": g}
                            self.write({**base, **info, "kind": "near_miss", "gap_m": round(g, 3)})
                        elif g < ep["min"]:
                            ep["min"] = g
                    elif aid in self.near and g > NEAR + 0.3:
                        self.near.pop(aid)
        for aid in [k for k in self.contact if k not in seen]:
            c = self.contact.pop(aid)
            self.note(f"t={t} contact with #{aid} ended after {round(t - c['t0'], 2)} s, max pen {c['max_pen']:.2f} m")
        # resolve pending overlaps: was a collision reported within 3 frames?
        for aid in list(self.pending):
            p = self.pending[aid]
            if col_now:
                p[1]["sim_reported"] = True
                p[1]["reported_after_frames"] = p[0]
                self.write(p[1])
                del self.pending[aid]
                continue
            p[0] += 1
            if p[0] >= 3:
                p[1]["kind"] = "missed_collision"
                p[1]["note"] = "boxes overlap but the server reported no collision within 3 frames"
                self.write(p[1])
                del self.pending[aid]


async def run(a):
    import websockets
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    w = Watch(out)
    w.note(f"watchdog start url={a.url} out={out}")
    backoff = 1.0
    while True:
        try:
            async with websockets.connect(a.url, max_size=None, ping_interval=20, ping_timeout=60) as ws:
                w.note("connected")
                backoff = 1.0
                if a.reset:
                    await ws.send(a.reset)
                    w.note(f"sent to own session: {a.reset}")
                w.reset_state()
                last = time.monotonic()
                stalled = False
                while True:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    except asyncio.TimeoutError:
                        if not stalled:
                            w.write({"kind": "stall", "t": w.prev["t"] if w.prev else None,
                                     "text": f"no frame for {time.monotonic() - last:.1f} s"})
                            stalled = True
                        continue
                    last = time.monotonic()
                    stalled = False
                    msg = json.loads(raw)
                    typ = msg.get("type")
                    if typ == "state":
                        try:
                            w.on_state(msg)
                        except Exception as e:  # noqa: BLE001 - never die on one bad frame
                            w.write({"kind": "watchdog_error", "t": msg.get("t"), "text": f"{type(e).__name__}: {e}"})
                    elif typ == "map":
                        w.reset_state()
                        w.map_name = (msg.get("map") or {}).get("name")
                        w.note(f"map: {w.map_name}")
                    elif typ == "hello":
                        w.note(f"hello: maps={msg.get('maps', [])[:4]}...")
                    elif typ == "error":
                        w.write({"kind": "server_error", "text": msg.get("text")})
                    if w.frames and w.frames % 12000 == 0:
                        w.note(f"heartbeat: {w.frames} frames, {w.n_inc} incidents, t={w.prev and w.prev['t']}")
        except (OSError, Exception) as e:  # noqa: BLE001 - server restarted / down: keep retrying
            w.note(f"disconnected: {type(e).__name__}: {e}; retry in {backoff:.0f}s")
            await asyncio.sleep(backoff)
            backoff = min(30.0, backoff * 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8790/ws")
    ap.add_argument("--out", default="runs/watchdog")
    ap.add_argument("--reset", default=None, help="JSON command sent once per connection to its own session")
    a = ap.parse_args(argv)
    try:
        asyncio.run(run(a))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
