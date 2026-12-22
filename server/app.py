"""Live server: runs a Session per WebSocket client and streams it to the visualizer (see PROTOCOL.md).

Run:  uv run python -m server.app        → http://localhost:8765
"""
from __future__ import annotations

import asyncio
import json
import queue
import random
import subprocess
import sys
import threading
import time
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from harness.session import Session
from sim.world import DT

ROOT = Path(__file__).resolve().parent.parent
LIVE_LOG = ROOT / "runs" / "live_incidents.log"
DIST = ROOT / "viz" / "dist"
SEND_HZ = 20.0
MAX_TICKS_PER_FRAME = 40
MAPS = ["metro", "city", "highway"]
RANDOM = "osm:random"  # the map list's entry for endless random worlds
DEFAULT_MAP = os.environ.get("FSD_DEFAULT_MAP", "metro")
DEFAULT_STRESS = os.environ.get("FSD_DEFAULT_STRESS", "normal")
DEFAULT_WEATHER = os.environ.get("FSD_DEFAULT_WEATHER", "clear")

app = FastAPI(title="FSD Remake live sim")


class Worlds:
    """The endless supply of random worlds (sim/maps/worldgen.py). The next one is built in a process of its
    own while the current one is being driven, so moving on takes about a second."""

    def __init__(self):
        self.rng = random.Random()
        self.next = None
        self.proc = None

    def _draw(self):
        from sim.maps.worldgen import HOLDOUT
        return self.rng.randrange(1_000_000, HOLDOUT)  # (exam worlds are never shown or driven here)

    def prepare(self):
        if self.next is None:
            self.next = self._draw()
            self.proc = subprocess.Popen([sys.executable, "-m", "sim.maps.worldgen", str(self.next)], cwd=ROOT,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=lambda: os.nice(10))

    def take(self) -> dict:
        """The next drive: a world nobody has seen, with weather and traffic to suit it."""
        from sim.maps.worldgen import conditions
        sd = self.next if self.next is not None else self._draw()
        if self.proc is not None:
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.next = self.proc = None
        return {"map": f"osm:world_{sd}", "seed": sd % 1_000_000, **conditions(sd)}


def _np_default(o):
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), default=_np_default)


class SimRunner(threading.Thread):
    """Runs one Session in its own thread at real time × sim_speed and publishes a snapshot every
    50 ms of wall time (also while paused). The asyncio side only forwards messages, so slow planner
    ticks never stall the socket and the client gets a steady 20 Hz stream to interpolate."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        super().__init__(daemon=True)
        self.loop = loop
        self.cmds: queue.Queue = queue.Queue()
        self.out: asyncio.Queue = asyncio.Queue(maxsize=64)
        self.stop_ev = threading.Event()
        self.sess: Session | None = None
        self.step_once = False
        self.user_state: str | None = None
        self._pending_events: list = []
        self.live_mode = "normal"
        self.watched = True  # False while the page is hidden: nobody sees it, so nothing runs
        self._drive_kw: dict = {}
        self._anchor = None  # (t, x, y): where the car was when it last made real progress
        self.worlds: Worlds | None = None  # set while the live drive runs through endless random worlds
        self._restarts: list = []  # wall times of automatic restarts (rate limit)

    def _emit(self, text: str, droppable: bool):
        # runs on the event-loop thread only, so _pending_events needs no lock
        def salvage(t: str):
            # a dropped snapshot is superseded by the next one, but its one-shot events (collisions,
            # warnings) are not: keep them and attach them to the next snapshot that does get queued
            try:
                ev = json.loads(t).get("events") or []
            except Exception:
                ev = []
            self._pending_events.extend(ev)
            del self._pending_events[:-200]

        def put():
            t = text
            if droppable and self.out.qsize() > 20:
                # client is slow: drop this snapshot (the next one supersedes it) — unless it carries
                # one-shot events like a collision, which must reach the client
                if '"events":[]' in t or not (json.loads(t).get("events")):
                    return
                if self._pending_events:
                    d = json.loads(t)
                    d["events"] = self._pending_events + d["events"]
                    t, self._pending_events = dumps(d), []
                try:
                    self.out.put_nowait(t)
                except asyncio.QueueFull:
                    salvage(t)
                return
            if self._pending_events and droppable:
                try:
                    d = json.loads(t)
                    d["events"] = self._pending_events + (d.get("events") or [])
                    t = dumps(d)
                    self._pending_events = []
                except Exception:
                    pass
            try:
                self.out.put_nowait(t)
            except asyncio.QueueFull:
                if droppable:
                    salvage(t)
        self.loop.call_soon_threadsafe(put)

    def _new_session(self, **kw):
        # keep a state the user picked, unless the map is a real place (then its own state applies)
        if self.user_state and not str(kw.get("map_name", "")).startswith("osm:"):
            kw.setdefault("state", self.user_state)
        self._install(Session(**kw), kw)

    def _install(self, sess, kw):
        if self.sess is not None:
            sess.profile, sess.sim_speed = self.sess.profile, self.sess.sim_speed
            sess.perception = self.sess.perception
            try:
                self.sess.close()  # (the old drive's brain process, when the brain runs as its own program)
            except Exception:  # noqa: BLE001
                pass
        self._drive_kw = dict(kw)
        self._anchor = None
        if self.sess is not None and getattr(self.sess, "journal", None) is not None:
            self.sess.journal.close()
        self.sess = sess
        # events still waiting to be sent belong to the session that is gone
        self.loop.call_soon_threadsafe(self._pending_events.clear)
        self._attach_watchdog(sess, kw)
        try:  # the 2nd brain listens to the live drive: thoughts, outcomes, crashes, beliefs
            from brain2.journal import Journal
            label = kw.get("scenario") or f"{kw.get('map_name', 'live')}:{kw.get('stress', '')}:{sess.world.seed}"
            sess.journal = Journal(f"live:{label}")
        except Exception as e:  # noqa: BLE001
            sess.world.event("warn", f"2nd brain unavailable: {e}")
        self._emit(dumps(sess.map_json()), False)

    # ---- live crash watchdog: an independent geometric auditor on *this* session (the one on screen).
    # Every overlap / collision / near-miss / teleport is shown in the event log and written to
    # runs/live_incidents.log, so nothing that happens on screen goes unnoticed.
    SERIOUS = {"crash", "overlap", "missed_collision", "late_collision", "tunnel", "teleport", "nan",
               "exception", "phantom_collision"}

    def _attach_watchdog(self, sess, kw):
        self.aud = None
        self._aud_n = 0
        self._watch_kw = kw
        self._watch_fail = {"overseer": [0, 0.0], "watchdog": [0, 0.0]}  # consecutive failures, last report
        # the overseer: watches the whole simulation around the car (not just the ego), fixes what it can
        # on the spot and logs every problem to runs/overseer.jsonl so it gets fixed in the code
        self.ov = None
        try:
            from eval.overseer import Overseer
            label = kw.get("scenario") or f"live:{kw.get('map_name', '')}:{kw.get('stress', '')}:{sess.world.seed}"
            self.ov = Overseer(sess, label=str(label), repair=True, log=True, emit=True)
        except Exception as e:
            sess.world.event("warn", f"overseer unavailable: {e}")
        try:
            from eval.audit import Auditor
            label = kw.get("scenario") or f"{kw.get('map_name', '')}:{kw.get('stress', '')}:{sess.world.seed}"
            self.aud = Auditor(sess, label=str(label))
        except Exception as e:  # the watcher must never take the sim down
            sess.world.event("warn", f"watchdog unavailable: {e}")

    def _watch_failed(self, who, e) -> bool:
        """A watcher raised. One bad check must not blind it for the rest of the session: say so (at most
        every 10 s) and carry on; after 20 failures in a row give it a fresh start. True = rebuild it."""
        f = self._watch_fail[who]
        f[0] += 1
        if time.time() - f[1] > 10.0:
            f[1] = time.time()
            self.sess.world.event("warn", f"{who} check failed ({f[0]} in a row): {type(e).__name__}: {e}")
        if f[0] >= 20:
            f[0] = 0
            return True
        return False

    def _watch(self):
        ov = getattr(self, "ov", None)
        if ov is not None:
            try:
                ov.step()
                self._watch_fail["overseer"][0] = 0
            except Exception as e:  # the overseer must never take the sim down
                if self._watch_failed("overseer", e):
                    try:
                        from eval.overseer import Overseer
                        self.ov = Overseer(self.sess, label=ov.label, repair=True, log=True, emit=True)
                    except Exception:  # noqa: BLE001
                        pass
        aud = self.aud
        if aud is None:
            return
        try:
            aud.check()
            self._watch_fail["watchdog"][0] = 0
        except Exception as e:
            if self._watch_failed("watchdog", e):
                try:
                    from eval.audit import Auditor
                    self.aud = Auditor(self.sess, label=aud.label)
                    self._aud_n = 0
                except Exception:  # noqa: BLE001
                    pass
            return
        new = aud.incidents[self._aud_n:]
        self._aud_n = len(aud.incidents)
        for inc in new:
            kind = inc.get("kind", "?")
            other = inc.get("other_kind", "")
            oid = inc.get("other_id", "")
            gap = inc.get("gap_m")
            ego_v = inc.get("ego", {}).get("v", 0.0)
            txt = (f"WATCHDOG {kind.upper()}: {other} #{oid}" + (f" gap {gap:.2f} m" if isinstance(gap, (int, float)) else "")
                   + f" at {ego_v * 2.237:.0f} mph — {inc.get('reason', '')[:80]}")
            self.sess.world.event("collision" if kind in self.SERIOUS else "warn", txt)
            try:
                LIVE_LOG.parent.mkdir(parents=True, exist_ok=True)
                with open(LIVE_LOG, "a") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{aud.label}] t={inc.get('t')} {txt}\n")
                with open(LIVE_LOG.with_suffix(".jsonl"), "a") as f:
                    f.write(json.dumps(inc, default=str) + "\n")
            except OSError:
                pass

    def _watch_summary(self):
        aud = self.aud
        if aud is None:
            return None
        return {"counts": dict(aud.counts), "min_gap_m": None if aud.min_gap == float("inf") else round(aud.min_gap, 2),
                "max_pen_m": round(aud.max_pen, 3)}

    def _replay(self, msg):
        """Jump to a few seconds before an incident found by the headless torture test and play it in
        slow motion, so it can be watched: what the cameras saw, what the brain predicted, what it did."""
        from eval.torture import build, job_name, register_levels
        job, t_inc = msg.get("job"), float(msg.get("t", 0.0))
        if not isinstance(job, dict):
            return
        register_levels()
        try:
            sess, _ = build(job)
        except Exception as e:
            self.sess.world.event("warn", f"Could not rebuild incident: {e}")
            return
        t0 = max(0.0, t_inc - float(msg.get("lead", 6.0)))
        self.sess.world.event("info", f"Loading replay: fast-forwarding to {t0:.1f}s…")
        self._emit(dumps(self.sess.state_json()), False)
        w = sess.world
        while w.t < t0:
            sess.step()
        self._install(sess, {"scenario": job_name(job)})
        sess.sim_speed = float(msg.get("speed", 0.5))
        w.event("warn", f"REPLAY {job_name(job)} — incident at t={t_inc:.1f}s (in {t_inc - w.t:.1f}s), slow motion")
        self.live_mode = "replay"

    def _on_cmd(self, msg):
        cmd = msg.get("cmd")
        if cmd == "reset":
            mp = msg.get("map", "city")
            if mp == RANDOM:  # endless random worlds: chosen in the map list
                self.worlds = self.worlds or Worlds()
                self._next_world()
                return
            if not msg.get("_endless"):
                self.worlds = None  # a map of the user's own choice: stay there
            mp = mp if (mp in MAPS or str(mp).startswith(("osm:", "real:"))) else "city"
            stress = msg.get("stress", "normal")
            stress = stress if stress in STRESS_LEVELS else "normal"
            seed = msg.get("seed")
            seed = int(seed) if isinstance(seed, (int, float)) else None
            # live stress modes (the same machinery as the headless torture test / exam)
            base = {"chaos": "extreme", "surprise": "normal", "merge": "rush_hour_hard"}.get(stress, stress)
            if base in ("rush_hour", "rush_hour_hard"):
                from sim.world import STRESS
                if base not in STRESS["highway" if mp == "highway" else ("metro" if mp == "metro" else "city")]:
                    base = "rush_hour" if base == "rush_hour_hard" else "extreme"
            if base in ("mayhem", "crowd", "rush", "tbone"):
                from eval.torture import register_levels
                register_levels()
                from sim.world import STRESS
                if base not in STRESS["highway" if mp == "highway" else ("metro" if mp == "metro" else "city")]:
                    base = "mayhem"
            from sim.weather import KINDS as WX
            wx = msg.get("weather")
            if wx not in WX:  # keep whatever weather the user picked before
                wx = getattr(getattr(self.sess.world, "weather", None), "name", "clear") if self.sess else "clear"
            try:
                self._new_session(map_name=mp, stress=base, seed=seed, weather=wx)
            except Exception as e:  # e.g. unknown osm map
                self.sess.world.event("warn", f"Could not load map {mp}: {e}")
                return
            w = self.sess.world
            if stress == "chaos":
                from eval.torture import Chaos
                w.scenario_hook = Chaos(w, w.seed)
            elif stress == "surprise":
                from eval.exam import Wildcard
                wc = Wildcard(w, w.seed)
                wc.holdout = False  # exam-only hazard types stay exam-only
                w.scenario_hook = wc
            self.live_mode = stress
            w.event("info", f"Reset: {mp}, stress={stress}, seed={w.seed}")
            if stress == "merge" and mp.startswith("osm:"):
                # merge test: start on a city on-ramp, heavy freeway traffic, then roam
                if not self.sess.start_on_ramp(random.Random(w.seed)):
                    w.event("warn", "No on-ramp found on this map")
            elif msg.get("tour") or mp == "metro" or mp.startswith("osm:"):
                self.sess.command({"cmd": "tour", "on": True})
        elif cmd == "replay":
            self._replay(msg)
        elif cmd == "scenario":
            from sim.scenarios import REGISTRY
            sid = msg.get("id")
            if sid not in REGISTRY:
                self.sess.world.event("warn", f"Unknown scenario {sid}")
                return
            driver = msg.get("driver", "planner")
            seed = msg.get("seed")
            seed = int(seed) if isinstance(seed, (int, float)) else random.randrange(1_000_000)
            self._new_session(scenario=sid, driver=driver, seed=seed)
        elif cmd == "watching":
            self.watched = bool(msg.get("on", True))
        elif cmd == "step":
            self.step_once = True
        elif cmd == "state":
            self.user_state = str(msg.get("value") or "").upper() or None
            self.sess.command(msg)
        else:
            self.sess.command(msg)

    # ---- the live drive never ends: trips follow one another (tour / roam), and if the simulation or the
    # brain fails, or the car makes no progress for STUCK_S of sim time, the failure is written down and a
    # fresh drive starts on the same map, traffic and weather.
    STUCK_S = 300.0

    def _log_incident(self, kind, text):
        try:
            LIVE_LOG.parent.mkdir(parents=True, exist_ok=True)
            w = self.sess.world if self.sess is not None else None
            where = f"{w.map_name} seed {w.seed} t={w.t:.1f}" if w is not None else "?"
            with open(LIVE_LOG, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{kind}] {where}: {text}\n")
        except Exception:  # noqa: BLE001
            pass

    WORLD_S = float(os.environ.get("FSD_WORLD_S", "420"))  # sim time in one random world before the tour heads for a road out of it

    def _next_world(self, note=""):
        """Drive on into a world that has never existed before."""
        d = self.worlds.take()
        self._on_cmd({"cmd": "reset", "map": d["map"], "seed": d["seed"], "stress": d["stress"], "weather": d["weather"],
                      "_endless": True})
        env = self.sess.world.map.render.get("env") or {}
        self.sess.world.event("info", f"{note}New world: {env.get('city')}, {env.get('state')} — {env.get('biome')}, "
                                      f"{env.get('layout')} streets, {env.get('time')}, {d['weather'].replace('_', ' ')}, {d['stress'].replace('_', ' ')} traffic")
        self._arr0 = None
        self.worlds.prepare()

    def _check_world(self):
        """Time to move on? After WORLD_S the tour takes a road off the map; the next arrival (or the edge
        of the map) ends this world, and a crash ends it once it has been seen."""
        sess = self.sess
        w = sess.world
        if sess.scenario is not None or sess.manual:
            return
        if sess.left_map:
            if self.worlds is not None:
                self._next_world("Left town. ")
            else:
                self._restart_drive("left_map", "drove off the edge of the map")
            return
        if self.worlds is None:
            return
        if w.ego_collisions and w.t - w.ego_collisions[-1]["t"] > 20.0:
            self._next_world("After the crash. ")
        elif w.t > self.WORLD_S:
            if not sess.leave_ok:
                sess.leave_ok, self._arr0 = True, sess.arrivals
            elif sess.arrivals > (self._arr0 or 0) + 1 or w.t > 2.0 * self.WORLD_S:
                self._next_world()

    def _restart_drive(self, kind, text):
        """Write the failure down and start a fresh drive (same map / traffic / weather, new seed)."""
        self._log_incident(kind, text)
        now = time.monotonic()
        self._restarts = [r for r in self._restarts if now - r < 120.0] + [now]
        if len(self._restarts) > 3:
            self.stop_ev.wait(10.0)  # failing over and over: don't spin
        if self.worlds is not None:
            try:
                self._next_world(f"After: {text}. ")
            except Exception as e:  # noqa: BLE001
                self._log_incident("restart_failed", repr(e))
            return
        kw = dict(self._drive_kw or {"map_name": DEFAULT_MAP, "stress": DEFAULT_STRESS, "weather": DEFAULT_WEATHER})
        kw.pop("scenario", None)
        kw.pop("params", None)
        kw["seed"] = None
        try:
            self._new_session(**kw)
            if not str(kw.get("map_name", "")).startswith("real:"):
                self.sess.command({"cmd": "tour", "on": True})
            self.sess.world.event("warn", f"New drive started after: {text}")
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self._log_incident("restart_failed", str(e))

    def _check_progress(self):
        """Stuck for STUCK_S of sim time on a live drive (not a scenario, not driving by hand): restart."""
        sess = self.sess
        if sess is None or sess.scenario is not None or sess.manual:
            self._anchor = None
            return
        w = sess.world
        e = w.ego
        a = self._anchor
        if a is None or (e.x - a[1]) ** 2 + (e.y - a[2]) ** 2 > 15.0 ** 2:
            self._anchor = (w.t, e.x, e.y)
        elif w.t - a[0] > self.STUCK_S:
            self._anchor = None
            self._restart_drive("stuck", f"the car made no progress for {self.STUCK_S:.0f} s of sim time "
                                         f"(last reason: {(sess.plan or {}).get('reason')})")

    def run(self):
        while not self.stop_ev.is_set():  # (keep trying: the live drive must come up)
            try:
                if DEFAULT_MAP == RANDOM:
                    self.worlds = Worlds()
                    self._next_world()
                    break
                self._new_session(map_name=DEFAULT_MAP, stress=DEFAULT_STRESS, seed=None, weather=DEFAULT_WEATHER)
                self.live_mode = DEFAULT_STRESS
                if not DEFAULT_MAP.startswith("real:"):
                    self.sess.command({"cmd": "tour", "on": True})
                break
            except Exception as e:
                self._emit(json.dumps({"type": "error", "text": str(e)}), False)
                self._log_incident("start_failed", repr(e))
                self.stop_ev.wait(10.0)
        period = 1.0 / SEND_HZ
        acc = 0.0
        last = time.perf_counter()
        next_send = last
        # how fast the sim really runs: sim seconds stepped per wall second it was asked to run, over the
        # last few seconds; and sim time thrown away because the machine could not keep up
        self.perf = {"rtf": 1.0, "dropped_s": 0.0}
        win_wall = win_sim = 0.0
        slow_told = 0.0
        while not self.stop_ev.is_set():
            while True:
                try:
                    msg = self.cmds.get_nowait()
                except queue.Empty:
                    break
                try:
                    self._on_cmd(msg)
                except Exception as e:  # never kill the sim thread on a bad command
                    self.sess.world.event("warn", f"command failed: {e}")
            now = time.perf_counter()
            elapsed, last = now - last, now
            sess = self.sess
            if not self.watched:  # (a 'watching' / any other command is picked up within 0.2 s)
                next_send = now
                self.stop_ev.wait(0.2)
                last = time.perf_counter()
                continue
            if not sess.paused:
                acc += elapsed * sess.sim_speed
                win_wall += elapsed * sess.sim_speed
                n = 0
                while acc >= DT and n < MAX_TICKS_PER_FRAME:
                    try:
                        sess.step()
                    except Exception as e:
                        import traceback
                        traceback.print_exc()
                        self._restart_drive("exception", f"sim step failed: {e!r}")
                        break
                    self._watch()
                    if sess.world.tick % 20 == 0:
                        self._check_progress()
                        if self.sess is sess:
                            try:
                                self._check_world()
                            except Exception as e:  # noqa: BLE001 (this world stays; try again with another)
                                self._log_incident("world_failed", repr(e))
                    if self.sess is not sess:
                        break  # a fresh drive replaced this one
                    acc -= DT
                    win_sim += DT
                    n += 1
                    if time.perf_counter() >= next_send:
                        break  # publish on time; keep the remaining sim time for the next frame
                if acc > DT * MAX_TICKS_PER_FRAME:
                    self.perf["dropped_s"] = round(self.perf["dropped_s"] + acc, 2)
                    acc = 0.0  # can't keep up: drop time instead of spiralling — and say so (below)
                if win_wall >= 3.0:
                    self.perf["rtf"] = round(win_sim / win_wall, 2)
                    if self.perf["rtf"] < 0.8 and now - slow_told > 15.0:
                        slow_told = now
                        sess.world.event("warn", f"sim cannot keep up: running at {self.perf['rtf']:.2f}x the speed asked "
                                                 f"for ({self.perf['dropped_s']:.0f} s of sim time dropped so far)")
                    win_wall = win_sim = 0.0
            elif self.step_once:
                self.step_once = False
                for _ in range(2):
                    try:
                        sess.step()
                    except Exception as e:
                        import traceback
                        traceback.print_exc()
                        sess.world.event("warn", f"sim step failed: {e}")
                        break
                    self._watch()
            now = time.perf_counter()
            if now >= next_send:
                try:
                    st = sess.state_json(stream=True)
                    st["watchdog"] = self._watch_summary()
                    st["perf"] = self.perf
                    self._emit(dumps(st), True)
                except Exception as e:  # keep the stream alive; report instead of dying
                    import traceback
                    traceback.print_exc()
                    sess.world.event("warn", f"state export failed: {e}")
                next_send = max(next_send + period, now - period)
            time.sleep(max(0.0, min(DT, next_send - time.perf_counter()) * 0.5))


STRESS_LEVELS = ["off", "normal", "rush_hour", "rush_hour_hard", "merge", "extreme", "surprise", "chaos", "rush", "tbone",
                 "mayhem", "crowd"]


@app.get("/api/incidents")
def incidents(limit: int = 60):
    """Incidents from the most recent torture-test run (crashes first), for the replay list."""
    import glob
    runs = sorted(glob.glob(str(ROOT / "runs" / "torture_*" / "incidents.json")), key=os.path.getmtime)
    if not runs:
        return {"run": None, "items": []}
    items = json.loads(Path(runs[-1]).read_text())
    order = {"b": 0, "a": 1, "c": 2, "d": 3, "near_miss": 4}
    items.sort(key=lambda i: (order.get(i.get("category"), 5), -float(i.get("other_v") or 0)))
    out = []
    for i in items[:limit]:
        out.append({"episode": i.get("episode"), "t": i.get("t"), "kind": i.get("kind"),
                    "category": i.get("category"), "other_kind": i.get("other_kind"),
                    "other_v": i.get("other_v"), "gap_m": i.get("gap_m"), "reason": i.get("reason"),
                    "job": i.get("job")})
    return {"run": Path(runs[-1]).parent.name, "items": out}


# ---------------------------------------------------------------- the 2nd brain (brain2/)
_ingest_lock = threading.Lock()


@app.get("/api/brain2/graph")
def brain2_graph(kinds: str = "", limit: int = 2500):
    from brain2.store import store
    return store().graph([k for k in kinds.split(",") if k] or None, limit)


@app.get("/api/brain2/note")
def brain2_note(id: str):
    from brain2.store import store
    n = store().note(id)
    return n or {"error": "not found", "id": id}


@app.get("/api/brain2/recent")
def brain2_recent(n: int = 40):
    from brain2.store import store
    return {"items": store().recent(n)}


@app.post("/api/brain2/ingest")
def brain2_ingest():
    def work():
        if not _ingest_lock.acquire(blocking=False):
            return
        try:
            from brain2.ingest import ingest_all
            ingest_all(verbose=False)
        finally:
            _ingest_lock.release()
    threading.Thread(target=work, daemon=True).start()
    return {"ok": True}


def _states():
    try:
        from laws.state_rules import list_states
        return list_states()
    except Exception:
        return []


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    from sim.scenarios import scenario_list
    await ws.send_text(json.dumps({"type": "hello", "version": 1, "maps": MAPS + _real_maps() + _osm_maps(),
                                   "stress_levels": STRESS_LEVELS,
                                   "live": {"map": DEFAULT_MAP, "stress": DEFAULT_STRESS, "weather": DEFAULT_WEATHER},
                                   "weathers": list(__import__("sim.weather", fromlist=["KINDS"]).KINDS),
                                   "scenarios": scenario_list(), "drivers": ["planner", "naive", "lanekeeper", "oracle"],
                                   "perception": ["cameras", "degraded", "pixels", "truth"], "states": _states()}))
    runner = SimRunner(asyncio.get_running_loop())
    runner.start()

    async def receiver():
        while True:
            raw = await ws.receive_text()
            try:
                runner.cmds.put(json.loads(raw))
            except json.JSONDecodeError:
                continue

    recv_task = asyncio.create_task(receiver())
    try:
        while True:
            get = asyncio.create_task(runner.out.get())
            done, _ = await asyncio.wait({get, recv_task}, return_when=asyncio.FIRST_COMPLETED)
            if recv_task in done:
                get.cancel()
                break
            await ws.send_text(get.result())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        runner.stop_ev.set()
        recv_task.cancel()


def _real_maps():
    """Real roads with real recorded traffic (NGSIM), when the recordings are on disk."""
    try:
        from sim.real_traffic import CACHE, RAW, SITES
        return [f"real:{k}" for k in SITES if RAW.exists() or (CACHE / f"{k}.npz").exists()]
    except Exception:
        return []


def _osm_maps():
    try:
        from sim.maps.osm import LOCATIONS
        return [RANDOM] + [f"osm:{k}" for k in LOCATIONS]
    except Exception:
        return []


if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="viz")
else:
    @app.get("/")
    def index():
        return HTMLResponse("<h3>Visualizer not built yet.</h3><p>Run <code>cd viz && pnpm install && pnpm build</code>, "
                            "then restart the server. The WebSocket is live at <code>/ws</code>.</p>")


def main():
    import os

    import uvicorn
    port = int(os.environ.get("PORT", "8765"))
    uvicorn.run("server.app:app", host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
