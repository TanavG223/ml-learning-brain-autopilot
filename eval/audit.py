"""Independent collision / overlap auditor. Does NOT trust the sim's own collision detection.

Usage as a hook (call after every Session.step()):

    from eval.audit import Auditor
    s = Session("city", "extreme", 7)
    aud = Auditor(s)
    for _ in range(3600):
        aud.step()            # = s.step() + aud.check(), records exceptions as incidents
    print(aud.summary())

Every tick it computes exact oriented-rectangle overlap (SAT, own implementation in eval/geom2d.py)
between the ego and every vehicle / actor / bike / ped, plus the exact min body gap, and flags:

    crash             ego box overlaps another body (penetration > eps)
    missed_collision  ... and the sim did NOT append a matching world.ego_collisions record that tick
    late_collision    ... the sim recorded it only some ticks after the boxes first overlapped
    tunnel            boxes were apart at both tick ends but overlap at an interpolated sub-step
    near_miss         min body gap < 0.3 m without overlap (one incident per approach, at the minimum)
    off_road          ego centre not within any drivable lane (+ margin)
    wrong_way         ego on lanes whose direction all oppose the ego heading
    teleport          ego jumped > v*dt + 1 m (or heading jumped) in one tick, not a known loop-back
    nan               non-finite ego / agent state
    exception         Session.step() raised
    npc_missed        (npc=True) two non-ego bodies overlap and neither is marked crashed
    export_mismatch   (export_every>0) state_json() boxes disagree with world truth
"""
from __future__ import annotations

import copy
import math
import traceback
from collections import deque

import numpy as np

from eval.geom2d import corners_many, gap_many, penetration_many, sat_overlap_many

NEAR_MISS_M = 0.3
PEN_EPS = 0.02  # m of interpenetration below which an overlap is float noise / exact touching
OFFROAD_MARGIN = 0.6  # m beyond the lane half-width the ego centre may stray before "off road"
WRONG_WAY_RAD = math.radians(120)
ALIGNED_RAD = math.radians(70)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _kind(o):
    k = getattr(o, "kind", None)
    if k is None:
        return "child" if getattr(o, "width", 1) < 0.5 else "ped"
    return k


def _cls(o):
    return type(o).__name__


class LaneIndex:
    """Grid hash over densified lane centrelines: point -> (lane, centre dist, lane heading)."""

    def __init__(self, lanes, cell=6.0, step=1.0, kinds=None):
        self.cell = cell
        pts, hs, wid, lid, kind = [], [], [], [], []
        self.lanes = list(lanes.values())
        for i, ln in enumerate(self.lanes):
            if kinds is not None and ln.kind not in kinds:
                continue
            p = ln.poly
            n = max(2, int(math.ceil(p.length / step)) + 1)
            ss = np.linspace(0.0, p.length, n)
            x, y, h = p.at(ss)
            pts.append(np.stack([x, y], axis=1))
            hs.append(h)
            wid.append(np.full(n, ln.width, float))
            lid.append(np.full(n, i))
            kind.append(np.full(n, getattr(ln, "is_bike", False) or ln.kind == "bike", bool))
        self.P = np.concatenate(pts) if pts else np.zeros((0, 2))
        self.H = np.concatenate(hs) if hs else np.zeros(0)
        self.W = np.concatenate(wid) if wid else np.zeros(0)
        self.L = np.concatenate(lid) if lid else np.zeros(0, int)
        self.B = np.concatenate(kind) if kind else np.zeros(0, bool)
        self.grid: dict[tuple, np.ndarray] = {}
        if len(self.P):
            c = np.floor_divide(self.P, cell).astype(int)
            o = np.lexsort((c[:, 1], c[:, 0]))  # (stable: points stay in order within a cell)
            cs = c[o]
            cut = np.flatnonzero(np.any(cs[1:] != cs[:-1], axis=1)) + 1
            for part in np.split(o, cut):
                self.grid[(int(c[part[0], 0]), int(c[part[0], 1]))] = part

    def near(self, x, y, r=None):
        cx, cy = int(x // self.cell), int(y // self.cell)
        idx = [self.grid[k] for k in ((cx + i, cy + j) for i in (-1, 0, 1) for j in (-1, 0, 1)) if k in self.grid]
        if not idx:
            return np.zeros(0, int)
        idx = np.concatenate(idx)
        d = np.hypot(self.P[idx, 0] - x, self.P[idx, 1] - y)
        lim = self.W[idx] / 2 + OFFROAD_MARGIN if r is None else r
        return idx[d <= lim]


_INDEX: dict[str, LaneIndex] = {}  # map cache tag -> its index (one city at a time)


def lane_index(m) -> LaneIndex:
    """The LaneIndex of a map; the same city (same cache tag) is indexed once per process."""
    tag = getattr(m, "cache_tag", None)
    if tag is None:
        return LaneIndex(m.lanes)
    if tag not in _INDEX:
        _INDEX.clear()
        _INDEX[tag] = LaneIndex(m.lanes)
    ix = copy.copy(_INDEX[tag])
    ix.lanes = list(m.lanes.values())  # this session's own lanes
    return ix


class Auditor:
    def __init__(self, session, npc=False, export_every=0, ring_s=3.0, near_miss=NEAR_MISS_M, label=""):
        self.s = session
        self.w = session.world
        self.npc = npc
        self.export_every = export_every
        self.near_miss_m = near_miss
        self.label = label
        from sim.world import DT
        self.dt = DT
        self.lanes = lane_index(self.w.map)
        self.incidents: list[dict] = []
        self.counts: dict[str, int] = {}
        self.ring = deque(maxlen=max(1, int(ring_s / DT)))
        self._ncol = len(self.w.ego_collisions)
        self._nev = 0
        self._prev_ego = None
        self._prev_boxes: dict[int, tuple] = {}
        self._contact: dict[int, dict] = {}  # other id -> open overlap episode
        self._near: dict[int, dict] = {}  # other id -> open near-miss episode
        self._offroad: dict | None = None
        self._wrongway: dict | None = None
        self._first_seen: dict[int, float] = {}
        self._npc_seen: set = set()
        self._npc_pending: set = set()
        self._ids_prev: set = set()
        self.ticks = 0
        self.max_pen = 0.0
        self.min_gap = math.inf

    # ------------------------------------------------------------------ helpers
    def _add(self, kind, **kw):
        w = self.w
        ego = w.ego
        inc = {"kind": kind, "t": round(w.t, 2), "tick": w.tick, "label": self.label,
               "ego": {"x": round(ego.x, 2), "y": round(ego.y, 2), "h": round(ego.h, 3), "v": round(ego.v, 2),
                       "a": round(ego.a, 2), "a_cmd": round(ego.a_cmd, 2), "lane": ego.lane.id, "s": round(ego.s, 1),
                       "d": round(ego.d, 2), "lc": ego.lc_dir},
               "reason": (self.s.plan or {}).get("reason", "")}
        inc.update(kw)
        self.incidents.append(inc)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return inc

    def _new_events(self):
        ev = self.w.events
        if len(ev) < self._nev:
            self._nev = 0
        new = ev[self._nev:]
        self._nev = len(ev)
        return new

    def _snapshot(self, near_ids):
        w = self.w
        ego = w.ego
        return {"t": round(w.t, 2), "ego": [round(ego.x, 2), round(ego.y, 2), round(ego.h, 3), round(ego.v, 2),
                                            round(ego.a, 2), ego.lane.id],
                "near": near_ids, "reason": (self.s.plan or {}).get("reason", "")}

    # ------------------------------------------------------------------ main hook
    def step(self):
        """Session.step() + check(). Exceptions become incidents (and are re-raised as StopIteration-ish)."""
        try:
            self.s.step()
        except Exception as e:  # noqa: BLE001
            self._add("exception", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3000:])
            raise
        return self.check()

    def check(self):
        w = self.w
        s = self.s
        ego = w.ego
        dt = self.dt
        self.ticks += 1
        new_events = self._new_events()
        new_cols = w.ego_collisions[self._ncol:]
        self._ncol = len(w.ego_collisions)
        col_ids = {c["other_id"]: c for c in new_cols}

        # ---- NaN
        ego_state = (ego.x, ego.y, ego.h, ego.v, ego.a)
        if not all(math.isfinite(v) for v in ego_state):
            self._add("nan", what="ego", state=[str(v) for v in ego_state])
            return
        others = [o for o in list(w.vehicles.values()) + list(w.peds.values()) + list(w.actors.values())
                  if o is not ego]
        bad = [o for o in others if not (math.isfinite(o.x) and math.isfinite(o.y) and math.isfinite(o.h)
                                         and math.isfinite(getattr(o, "v", 0.0)))]
        if bad:
            self._add("nan", what="agents", ids=[o.id for o in bad][:10])
            others = [o for o in others if o not in bad]

        # ---- teleport
        if self._prev_ego is not None:
            px, py, ph, pv = self._prev_ego
            jump = math.hypot(ego.x - px, ego.y - py)
            lim = max(pv, ego.v) * dt + 1.0
            dh = abs(_wrap(ego.h - ph))
            looped = any("Looping back" in e.get("text", "") or "Reset" in e.get("text", "")
                         or e.get("text", "").startswith("Lap ") for e in new_events)
            if (jump > lim or (dh > 0.8 and max(pv, ego.v) > 1.0)) and not looped:
                self._add("teleport", jump_m=round(jump, 2), limit_m=round(lim, 2), dh=round(dh, 3),
                          prev=[round(px, 2), round(py, 2), round(ph, 3)])
        self._prev_ego = (ego.x, ego.y, ego.h, ego.v)

        # ---- freeze: stopped in a live lane with nothing legitimately holding us (no queue/obstacle
        # ahead, no red light, not yielding). A car that just stops because it can't decide is a
        # rear-end magnet — that counts as a brain failure even without contact.
        self._check_freeze(others)

        # ---- ego vs every body (not traffic on an overpass / underpass)
        if getattr(w, "_multilevel", False):
            others = [o for o in others if not w.levels_apart(ego, o)]
        ebox = (ego.x, ego.y, ego.h, ego.length, ego.width)
        overlapping = set()
        near_ids = []
        if others:
            X = np.array([[o.x, o.y, o.h, o.length, o.width] for o in others])
            R = np.hypot(X[:, 3], X[:, 4]) / 2 + math.hypot(ego.length, ego.width) / 2
            dist = np.hypot(X[:, 0] - ego.x, X[:, 1] - ego.y)
            cand = np.nonzero(dist < R + 3.0)[0]
            if len(cand):
                C = X[cand]
                gaps = gap_many(ebox, C)
                pens = penetration_many(ebox, C)
                ov = sat_overlap_many(ebox, C)
                for k, i in enumerate(cand):
                    o = others[i]
                    g, pen = float(gaps[k]), float(pens[k])
                    near_ids.append([o.id, _kind(o), round(o.x - ego.x, 2), round(o.y - ego.y, 2),
                                     round(o.h, 3), round(getattr(o, "v", 0.0), 2), round(g, 2)])
                    # sim recorded contact this tick: any geometric overlap (even touching) counts as the crash
                    if ov[k] and (pen > PEN_EPS or o.id in col_ids):
                        overlapping.add(o.id)
                        self.max_pen = max(self.max_pen, pen)
                        self._on_overlap(o, pen, col_ids, w.ego_collisions)
                    else:
                        if g < self.min_gap:
                            self.min_gap = g
                        self._on_gap(o, g)
            # swept test against bodies near enough to have crossed in one tick
            close = np.nonzero(dist < R + 2.0 * (ego.v + 40.0) * dt)[0]
            if self._prev_boxes and self._prev_ego is not None:
                for i in close:
                    o = others[i]
                    if o.id in overlapping or o.id in self._contact:
                        continue
                    pb = self._prev_boxes.get(o.id)
                    pe = self._prev_boxes.get(-1)
                    if pb is None or pe is None:
                        continue
                    for f in (0.25, 0.5, 0.75):
                        eb = tuple(pe[j] + f * (ebox[j] - pe[j]) if j != 2 else pe[2] + f * _wrap(ebox[2] - pe[2])
                                   for j in range(5))
                        ob_now = X[i]
                        obb = tuple(pb[j] + f * (ob_now[j] - pb[j]) if j != 2 else pb[2] + f * _wrap(ob_now[2] - pb[2])
                                    for j in range(5))
                        if penetration_many(eb, np.array([obb]))[0] > 0.05:
                            self._add("tunnel", other_id=o.id, other_kind=_kind(o), other_cls=_cls(o), frac=f,
                                      sim_recorded=o.id in col_ids)
                            break
            self._prev_boxes = {o.id: (o.x, o.y, o.h, o.length, o.width) for o in (others[i] for i in close)}
        else:
            self._prev_boxes = {}
        self._prev_boxes[-1] = ebox
        # close episodes for bodies no longer overlapping / near
        for oid in [k for k in self._contact if k not in overlapping]:
            ep = self._contact.pop(oid)
            ep["inc"]["contact_s"] = round(w.t - ep["t0"], 2)
            ep["inc"]["max_pen_m"] = round(ep["max_pen"], 3)
        # sim records we never matched to an overlap: sim saw a collision the auditor did not
        for oid, c in col_ids.items():
            if oid not in overlapping:
                self._add("phantom_collision", other_id=oid, sim=c,
                          note="sim recorded an ego collision but auditor sees no overlap > eps")

        # ---- perception bookkeeping (when was each body first tracked by the cameras)
        rig = getattr(s, "rig", None)
        if rig is not None and s.perception == "cameras":
            for i in rig.tracked:
                self._first_seen.setdefault(i, w.t)

        # ---- off road / wrong way (ego centre vs lane centrelines)
        idx = self.lanes.near(ego.x, ego.y)
        drive_idx = idx[~self.lanes.B[idx]] if len(idx) else idx
        if len(drive_idx) == 0:
            if self._offroad is None:
                any_idx = self.lanes.near(ego.x, ego.y, r=30.0)
                dmin = float(np.hypot(self.lanes.P[any_idx, 0] - ego.x, self.lanes.P[any_idx, 1] - ego.y).min()) \
                    if len(any_idx) else None
                self._offroad = {"t0": w.t, "inc": self._add("off_road", nearest_lane_pt_m=dmin,
                                                             on_bike_lane=bool(len(idx)))}
        elif self._offroad is not None:
            self._offroad["inc"]["duration_s"] = round(w.t - self._offroad["t0"], 2)
            self._offroad = None
        if len(drive_idx) and ego.v > 0.5:
            dh = np.abs((self.lanes.H[drive_idx] - ego.h + math.pi) % (2 * math.pi) - math.pi)
            wrong = dh.min() > WRONG_WAY_RAD
            if wrong and self._wrongway is None:
                lane_ids = sorted({self.lanes.lanes[j].id for j in self.lanes.L[drive_idx]})
                self._wrongway = {"t0": w.t, "inc": self._add("wrong_way", lanes=lane_ids[:6],
                                                              min_dh_deg=round(math.degrees(dh.min()), 1))}
            elif not wrong and self._wrongway is not None:
                self._wrongway["inc"]["duration_s"] = round(w.t - self._wrongway["t0"], 2)
                self._wrongway = None

        # ---- all-pairs NPC overlap (sim marks both crashed_at on an NPC collision)
        if self.npc and len(others) > 1:
            self._check_npc(others)
        # ---- export consistency
        if self.export_every and w.tick % self.export_every == 0:
            self._check_export()

        self.ring.append(self._snapshot(near_ids))
        self._ids_prev = {o.id for o in others}

    # ------------------------------------------------------------------ episodes
    def _on_overlap(self, o, pen, col_ids, all_cols):
        w = self.w
        ep = self._contact.get(o.id)
        if ep is None:
            recorded = o.id in col_ids
            prior = [c for c in all_cols if c["other_id"] == o.id and c["t"] < w.t - 1e-6]
            continuing = any(w.t - c["t"] <= 1.0 for c in prior) and not recorded
            ego = w.ego
            kind = "crash" if recorded else ("crash" if continuing else "missed_collision")
            fs = self._first_seen.get(o.id)
            inc = self._add(
                kind, other_id=o.id, spawned_this_tick=bool(self._ids_prev) and o.id not in self._ids_prev, other_kind=_kind(o), other_cls=_cls(o),
                other={"x": round(o.x, 2), "y": round(o.y, 2), "h": round(o.h, 3), "v": round(getattr(o, "v", 0.0), 2),
                       "l": o.length, "w": o.width, "flags": sorted(getattr(o, "flags", ())),
                       "lane": getattr(getattr(o, "lane", None), "id", None),
                       "in_lc": bool(getattr(o, "lc_T", 0.0) > 0), "dead": getattr(o, "dead", False),
                       "crashed_at": getattr(o, "crashed_at", None), "scripted": getattr(o, "scripted", None)},
                rel=[round(o.x - ego.x, 2), round(o.y - ego.y, 2)], pen_m=round(pen, 3),
                sim_recorded=recorded, sim=col_ids.get(o.id), continuation_of_prior=continuing,
                tracked_by_cameras=None if fs is None else round(w.t - fs, 2),
                ring=list(self.ring)[-int(3.0 / self.dt):])
            ep = self._contact[o.id] = {"t0": w.t, "inc": inc, "max_pen": pen, "recorded": recorded or continuing}
        else:
            ep["max_pen"] = max(ep["max_pen"], pen)
            if not ep["recorded"] and o.id in col_ids:
                ep["recorded"] = True
                ep["inc"]["kind"] = "late_collision"
                self.counts["missed_collision"] -= 1
                self.counts["late_collision"] = self.counts.get("late_collision", 0) + 1
                ep["inc"]["late_by_s"] = round(w.t - ep["t0"], 2)
                ep["inc"]["sim"] = col_ids[o.id]

    def _on_gap(self, o, g):
        w = self.w
        ep = self._near.get(o.id)
        if g < self.near_miss_m:
            if ep is None:
                fs = self._first_seen.get(o.id)
                inc = self._add("near_miss", other_id=o.id, other_kind=_kind(o), other_cls=_cls(o),
                                gap_m=round(g, 3), other_v=round(getattr(o, "v", 0.0), 2),
                                other_flags=sorted(getattr(o, "flags", ())),
                                rel=[round(o.x - w.ego.x, 2), round(o.y - w.ego.y, 2)],
                                tracked_by_cameras=None if fs is None else round(w.t - fs, 2))
                self._near[o.id] = {"inc": inc, "min": g}
            elif g < ep["min"]:
                ep["min"] = g
                ep["inc"].update(gap_m=round(g, 3), t_min=round(w.t, 2), ego_v_at_min=round(w.ego.v, 2))
        elif ep is not None and g > self.near_miss_m + 0.3:
            self._near.pop(o.id)

    def _check_npc(self, others):
        """NPC pairs overlapping with neither marked crashed. A pair is flagged only if it is still unmarked on
        the next tick (the sim's collision pass runs before spawning, so a spawn overlap is recorded 1 tick late);
        overlaps involving a body that appeared this tick are reported as spawn_overlap."""
        pending = set()
        X = np.array([[o.x, o.y, o.h, o.length, o.width] for o in others])
        R = np.hypot(X[:, 3], X[:, 4]) / 2
        D = np.hypot(X[:, None, 0] - X[None, :, 0], X[:, None, 1] - X[None, :, 1])
        ii, jj = np.nonzero(np.triu(D < R[:, None] + R[None, :], 1))
        for i, j in zip(ii, jj):
            a, b = others[i], others[j]
            if _cls(a) == "Ped" and _cls(b) == "Ped":
                continue
            if getattr(self.w, "_multilevel", False) and self.w.levels_apart(a, b):
                continue
            fa, fb = getattr(a, "flags", ()), getattr(b, "flags", ())
            if "real" in fa and "real" in fb and "reactive" not in fa and "reactive" not in fb:
                continue  # two cars both playing the recording: overlaps there are NGSIM measurement error
            if penetration_many(tuple(X[i]), X[j:j + 1])[0] <= PEN_EPS:
                continue
            if getattr(a, "crashed_at", -1) >= 0 or getattr(b, "crashed_at", -1) >= 0:
                continue
            key = (min(a.id, b.id), max(a.id, b.id))
            if key in self._npc_seen:
                continue
            new = [o.id for o in (a, b) if self._ids_prev and o.id not in self._ids_prev]
            if new:
                self._npc_seen.add(key)
                self._add("spawn_overlap", ids=list(key), new_ids=new, kinds=[_kind(a), _kind(b)],
                          lanes=[getattr(getattr(o, "lane", None), "id", None) for o in (a, b)],
                          s=[round(getattr(o, "s", 0.0), 1) for o in (a, b)],
                          pos=[[round(a.x, 1), round(a.y, 1)], [round(b.x, 1), round(b.y, 1)]])
                continue
            if key not in self._npc_pending:
                pending.add(key)
                continue
            self._npc_seen.add(key)
            self._add("npc_missed", ids=list(key), kinds=[_kind(a), _kind(b)], cls=[_cls(a), _cls(b)],
                      lanes=[getattr(getattr(o, "lane", None), "id", None) for o in (a, b)],
                      pos=[[round(a.x, 1), round(a.y, 1)], [round(b.x, 1), round(b.y, 1)]])
        self._npc_pending = pending

    def _check_export(self):
        w = self.w
        ev = w.events
        try:
            st = self.s.state_json()
        except Exception as e:  # noqa: BLE001
            self._add("exception", where="state_json", error=f"{type(e).__name__}: {e}",
                      tb=traceback.format_exc()[-2000:])
            return
        finally:
            w.events = ev
        ego = w.ego
        e = st["ego"]
        if (abs(e["x"] - ego.x) > 0.01 or abs(e["y"] - ego.y) > 0.01 or abs(_wrap(e["h"] - ego.h)) > 0.01
                or e["l"] != ego.length or e["w"] != ego.width):
            self._add("export_mismatch", what="ego", exported=e)
        truth = {o.id: o for o in list(w.vehicles.values()) + list(w.peds.values()) + list(w.actors.values())
                 if o is not ego}
        seen = set()
        for a in st["agents"]:
            oid = a[0]
            seen.add(oid)
            o = truth.get(oid)
            if o is None:
                self._add("export_mismatch", what="ghost_agent", agent=a)
                continue
            if (abs(a[2] - o.x) > 0.01 or abs(a[3] - o.y) > 0.01 or abs(_wrap(a[4] - o.h)) > 0.01
                    or abs(a[6] - o.length) > 1e-6 or abs(a[7] - o.width) > 1e-6):
                self._add("export_mismatch", what="agent_box", agent=a,
                          truth=[o.x, o.y, o.h, o.length, o.width])
        missing = [i for i in truth if i not in seen]
        if missing:
            self._add("export_mismatch", what="agent_missing_from_export", ids=missing[:10])

    # ------------------------------------------------------------------ results
    FREEZE_S = 8.0
    LEGIT_WAIT = ("Stopping for red light", "Stopped at", "Yielding to", "Waiting", "Lane ends", "The road ends", "Yellow light",
                  "Collision", "Following", "Stopped behind", "Arrived", "Destination", "Slowing: must yield", "Slowing: would run",
                  "Slowing: would block", "Slowing: would enter on yellow")

    def _check_freeze(self, others):
        w, ego = self.w, self.w.ego
        reason = (getattr(self.s, "plan", None) or {}).get("reason", "") or ""
        moving = ego.v > 0.3
        lane_ok = getattr(ego.lane, "kind", "drive") in ("drive", "ramp", "connector")
        if moving or not lane_ok or getattr(self.s, "manual", False) or (
                self.s.scenario is not None and self.s.scenario.status != "running"):
            self._close_freeze()
            return
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        blocked = False
        # something on the road we're about to drive (follows a turn's curve, not just straight ahead)
        try:
            px, py, _, _ = w.path_ahead(ego, 14.0 + ego.length / 2, step=1.0)
        except Exception:
            px = py = None
        for o in others:
            dx, dy = o.x - ego.x, o.y - ego.y
            if abs(dx) > 20 or abs(dy) > 20:
                continue
            fwd, lat = dx * ch + dy * sh, -dx * sh + dy * ch
            if 0.0 < fwd < 14.0 + ego.length / 2 and abs(lat) < 2.4:
                blocked = True
                break
            if px is not None and len(px) and fwd > 0.0 and float(((px - o.x) ** 2 + (py - o.y) ** 2).min()) < 2.4 ** 2:
                blocked = True
                break
        # yielding to something that is actually moving (cross traffic, a pedestrian walking across)
        # is driving; waiting on something standing still — or on nothing — is the freeze we hunt
        focus = (getattr(self.s, "plan", None) or {}).get("focus") or []
        movers = any(getattr(o, "v", 0.0) > 0.5 for o in others if o.id in focus)
        legit = blocked or movers or reason.startswith(self.LEGIT_WAIT)
        fz = getattr(self, "_freeze", None)
        if legit:
            if fz is not None:
                fz["legit_ticks"] = fz.get("legit_ticks", 0) + 1
            return
        if fz is None:
            self._freeze = fz = {"t0": w.t, "reasons": {}, "reported": False, "bad_s": 0.0}
        fz["bad_s"] += self.dt  # only time stopped with NO legitimate reason counts
        key = reason[:70]
        fz["reasons"][key] = fz["reasons"].get(key, 0) + 1
        if not fz["reported"] and fz["bad_s"] >= self.FREEZE_S:
            fz["reported"] = True
            fz["inc"] = self._add("freeze", stopped_s=round(fz["bad_s"], 1),
                                  reasons=dict(sorted(fz["reasons"].items(), key=lambda kv: -kv[1])[:4]),
                                  lane=ego.lane.id)

    def _close_freeze(self):
        fz = getattr(self, "_freeze", None)
        if fz is not None and fz.get("inc") is not None:
            fz["inc"]["stopped_s"] = round(fz["bad_s"], 1)
            fz["inc"]["reasons"] = dict(sorted(fz["reasons"].items(), key=lambda kv: -kv[1])[:4])
        self._freeze = None

    def summary(self):
        return {"ticks": self.ticks, "sim_s": round(self.ticks * self.dt, 1), "counts": dict(self.counts),
                "max_pen_m": round(self.max_pen, 3), "min_gap_m": None if self.min_gap == math.inf else round(self.min_gap, 3),
                "sim_ego_collisions": len(self.w.ego_collisions)}
