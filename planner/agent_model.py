"""Online behaviour model: what the brain learns about each road user *while watching it*.

No scenario knows about this, and nothing here reads the simulator's scripts: the only inputs are the
observations the camera stack produces each plan (position, heading, speed, the lane a car is
physically in, its lateral offset/drift, brake lights). From the history of those observations we
estimate, per tracked agent:

    hard_brakes   hard decelerations (< -3 m/s²) with open road in front of it, decaying (~60 s)
    weave         RMS of its lateral velocity w.r.t. its lane over the last ~5 s (drunk, distracted)
    excursions    times it drifted > 0.8 m off centre and came back without changing lanes (decaying)
    jerky         RMS of its longitudinal acceleration changes (stop-and-go, aggressive)
    speed_dev     how far its speed is from the surrounding flow (dawdling / racing)
    lurch         pedestrians/bikes: sudden starts / direction changes

…and combine them into one number, `risk` in [0, 1] ("how unpredictable has this agent shown itself
to be"), plus `lat_sigma` (how much extra lateral wander to expect) and `brake_prone`.

The planner uses these generically — wider prediction spread and harder treatment of a risky agent's
hypotheses, a longer following gap and a bigger passing berth, and an incentive to get away from it —
instead of one hand-written rule per hazard. A careful agent stays at risk ~0 and is treated normally.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from dataclasses import dataclass, field

from brain2 import beliefs as _bel

HIST_S = 6.0


@dataclass
class Track:
    id: int
    kind: str
    hist: deque = field(default_factory=lambda: deque(maxlen=64))  # (t, v, d, d_dot, heading)
    hard_brakes: float = 0.0
    excursions: float = 0.0
    lurches: float = 0.0
    last_t: float = 0.0
    last_brake_t: float = -99.0
    off_centre: bool = False
    off_lane: str = ""
    risk: float = 0.0
    lat_sigma: float = 0.0
    brake_prone: float = 0.0
    weave: float = 0.0
    speed_dev: float = 0.0
    lane_mis: float = 0.0
    against: bool = False
    surprise: float = 0.0  # learned P(my 2 s prediction of it will miss), see learn/surprise.py
    learned_risk: float = 0.0
    blink_for: float = 0.0  # how long its blinker has been on without it moving over
    last_blink_t: float = -99.0
    prev_lane: str = ""
    unsignalled: float = 0.0  # lane changes without signalling (decaying)
    notes: list = field(default_factory=list)
    # open questions the 2nd brain is waiting to see answered (brain2/beliefs.py)
    blink_on_t: float = -1.0
    blink_lane: str = ""
    prev_blink: str | None = None
    hb_first_t: float = -1.0
    hb_answered: bool = False  # one observation per agent per episode goes into the stored belief
    lurch_first_t: float = -1.0
    max_weave: float = 0.0
    # plain timers from what we watched (never the simulator's own bookkeeping)
    first_t: float = -1.0       # when we first saw it
    still_since: float = -1.0   # since when it has been standing still (-1 = moving)
    moved_t: float = -99.0      # last time we saw it move
    brake_on_since: float = -1.0  # brake lights continuously on since
    hb_pending: tuple | None = None  # (t, speed before) of a hard brake whose reason we could not see
    x: float = 0.0
    y: float = 0.0


def brake_light(o):
    """Brake lights as the cameras report them: True / False, or None when the observation has no such field."""
    fl = getattr(o, "flags", None)
    if fl is not None:
        return "brake" in fl
    for name in ("brake_light", "brake_lights", "braking"):
        b = getattr(o, name, None)
        if b is not None:
            return bool(b)
    return None


def hazard_light(o) -> bool:
    fl = getattr(o, "flags", None) or ()
    return bool(getattr(o, "hazard", False) or getattr(o, "hazards", False) or "hazard" in fl)


def road_beyond(world, ego, o, reach=30.0):
    """What is in front of a vehicle, as far as we can tell — three answers, not two:
        "reason"  something we can see explains slowing / standing there (a vehicle close ahead of it,
                  the end of its lane / a junction);
        "open"    its lane beyond it is in view and empty for `reach` m;
        "hidden"  its own body (or another) hides the lane beyond it: unknown. A queue we cannot see is
                  the usual case — never read 'hidden' as 'empty'."""
    lane = getattr(o, "lane", None)
    s = getattr(o, "s", None)
    if lane is None or s is None:
        return "hidden"
    try:
        ld = world.lane_leader(lane.id, s, o, max_dist=reach + 10.0)
    except Exception:  # noqa: BLE001
        ld = None
    if ld is not None and ld[0] - s < reach:
        return "reason"
    if lane.length - s < reach + 10.0:
        return "reason"  # approaching the end of its lane / an intersection
    from brain.sight import points_visible
    ss = s + o.length / 2 + np.array([4.0, 10.0, 16.0, 22.0, min(28.0, reach)])
    x, y, _ = lane.poly.at(ss)
    vis = points_visible(world, ego, np.stack([x, y], 1))
    return "open" if bool(vis.all()) else "hidden"


class AgentModel:
    def __init__(self):
        self.tracks: dict[int, Track] = {}
        from learn.surprise import SurpriseModel
        self.learned = SurpriseModel.load()  # trained on the brain's own past prediction misses

    # ------------------------------------------------------------------ update
    def update(self, world, ego):
        """Call once per plan, *inside* the perceived view (only observations are visible)."""
        t = world.t
        seen = set()
        flow = []
        for v in world.vehicles.values():
            if v is not ego and v.v > 1.0:
                flow.append(v.v)
        flow_v = sorted(flow)[len(flow) // 2] if flow else None
        for o in list(world.vehicles.values()) + list(world.actors.values()) + list(world.peds.values()):
            if o is ego:
                continue
            seen.add(o.id)
            tr = self.tracks.get(o.id)
            if tr is None:
                tr = self.tracks[o.id] = Track(o.id, getattr(o, "kind", "ped"))
            self._observe(tr, o, t, world, flow_v, ego)
        if self.learned.ok:
            self._learned_update(world, ego)
        # forget agents not seen for a while
        for k in [k for k, tr in self.tracks.items() if k not in seen and t - tr.last_t > 20.0]:
            tr = self.tracks.pop(k)
            if tr.hb_first_t >= 0.0 and not tr.hb_answered:
                # we lost sight of it without seeing a second hard brake: that is a "no" (censored tracks
                # counted as nothing made the stored belief one-sided)
                _bel.observe("hardbrake_repeat", False)

    def _observe(self, tr: Track, o, t, world, flow_v, ego=None):
        dt = t - tr.last_t if tr.hist else 0.0
        v = float(getattr(o, "v", 0.0))
        if tr.first_t < 0.0:
            tr.first_t = t
        tr.x, tr.y = float(o.x), float(o.y)
        if v < 0.3:
            if tr.still_since < 0.0:
                tr.still_since = t
        else:
            tr.still_since = -1.0
            tr.moved_t = t
        bl_on = brake_light(o)
        if bl_on:
            if tr.brake_on_since < 0.0:
                tr.brake_on_since = t
        else:
            tr.brake_on_since = -1.0
        vx, vy = getattr(o, "vx", None), getattr(o, "vy", None)
        if vx is None:
            vx, vy = v * math.cos(o.h), v * math.sin(o.h)
        hd = math.atan2(vy, vx) if vx * vx + vy * vy > 0.04 else o.h
        # lane-relative motion, computed the same way for every road user from the map + what we see
        # (no agent type is special: a scripted agent and a normal car look alike unless they *act* differently)
        lane, d, d_dot, tr.lane_mis, tr.against = self._lane_rel(world, o, v, hd, tr.kind)
        # decay (half-life ~45 s)
        if dt > 0:
            k = 0.5 ** (dt / 45.0)
            tr.hard_brakes *= k
            tr.excursions *= k
            tr.lurches *= k
        if tr.hist and 0.0 < dt < 1.0:
            t1, v1, d1, dd1, h1 = tr.hist[-1]
            acc = (v - v1) / dt
            hb = self._hard_brake(tr, t, v, bl_on) if tr.kind not in ("ped", "child") else None
            if hb is not None and t - tr.last_brake_t > 2.5:
                tr.last_brake_t = t
                beyond = road_beyond(world, ego, o) if ego is not None else "hidden"
                if beyond == "open":
                    self._count_hard_brake(tr, t)
                elif beyond == "hidden":
                    tr.hb_pending = (t, hb)  # reason not visible: decided by what it does next
            if tr.hb_pending is not None:
                # braked hard for something we could not see. A queue / a light keeps it slow or stopped;
                # one that is back up to speed within a few seconds had nothing in front of it.
                t0, v0 = tr.hb_pending
                if t - t0 > 6.0 or v < 0.5:
                    tr.hb_pending = None
                elif t - t0 > 1.0 and v > 0.85 * v0 and acc >= -0.5:
                    tr.hb_pending = None
                    self._count_hard_brake(tr, t)
            if tr.kind in ("ped", "child", "bike"):
                # normal walking includes starting off and turning corners; what's unusual is
                # bursting into a run or cutting back sharply at speed
                turn = abs((hd - h1 + math.pi) % (2 * math.pi) - math.pi) / max(dt, 0.05)
                run = 2.2 if tr.kind != "bike" else 7.0
                if (acc > 2.5 and v > run) or (turn > 2.5 and v > run * 0.8):
                    tr.lurches += 1.0
                    if tr.lurch_first_t >= 0.0 and 0.5 < t - tr.lurch_first_t <= 20.0:
                        _bel.observe("ped_lurch_repeat", True)
                        tr.lurch_first_t = t
                    elif tr.lurch_first_t < 0.0:
                        tr.lurch_first_t = t
        # lane excursions: drifted well off centre, then back into the *same* lane
        if tr.kind in ("car", "truck", "bus", "moto", "bike") and lane:
            if abs(d) > 0.8 and not tr.off_centre:
                tr.off_centre, tr.off_lane = True, lane
            elif abs(d) < 0.3 and tr.off_centre:
                if lane == tr.off_lane:
                    tr.excursions += 1.0
                    tr.notes.append((round(t, 1), "drifted out of lane and back"))
                tr.off_centre = False
        # turn signals: how long it has been on, and lane changes made without one
        bl = getattr(o, "blinker", None)
        if bl:
            tr.blink_for += dt if tr.hist else 0.0
            tr.last_blink_t = t
        else:
            tr.blink_for = 0.0
        self._learn_from(tr, o, t, lane, bl, world)
        if lane and tr.prev_lane and lane != tr.prev_lane and tr.kind in ("car", "truck", "bus", "moto"):
            pl = world.map.lanes.get(tr.prev_lane)
            if pl is not None and lane in (pl.left, pl.right):
                tr.blink_for = 0.0
                _bel.observe("lc_signalled", t - tr.last_blink_t <= 3.0)
                if tr.max_weave > 0.6:
                    _bel.observe("weaver_lc_unsignalled", t - tr.last_blink_t > 3.0)
                if t - tr.last_blink_t > 3.0:
                    tr.unsignalled += 1.0
                    tr.notes.append((round(t, 1), "changed lanes without signalling"))
        if dt > 0:
            tr.unsignalled *= 0.5 ** (dt / 45.0)
        tr.prev_lane = lane
        tr.hist.append((t, v, d, d_dot, hd))
        while tr.hist and t - tr.hist[0][0] > HIST_S:
            tr.hist.popleft()
        tr.last_t = t
        # ---- summary statistics
        n = len(tr.hist)
        tr.weave = 0.0
        if n >= 4 and tr.kind in ("car", "truck", "bus", "moto", "bike"):
            # weaving = repeatedly changing lateral direction; one smooth lane change has no reversal
            last_sign, rev, peak = 0, 0, 0.0
            for h in tr.hist:
                dd_ = h[3]
                peak = max(peak, abs(dd_))
                if abs(dd_) > 0.35:
                    sg = 1 if dd_ > 0 else -1
                    if last_sign and sg != last_sign:
                        rev += 1
                    last_sign = sg
            tr.weave = 0.5 * rev * min(peak, 1.5)
            tr.max_weave = max(tr.max_weave, tr.weave)
        tr.speed_dev = 0.0
        if flow_v is not None and tr.kind in ("car", "truck", "bus", "moto") and v > 1.0:
            tr.speed_dev = abs(v - flow_v) / max(flow_v, 5.0)
        # combine (each term ~1 at "clearly abnormal")
        if tr.kind in ("ped", "child"):
            z = 0.8 * tr.lurches  # what it did, not what it is: no bonus for looking like a child
        else:
            z = (0.9 * tr.hard_brakes + 0.9 * tr.excursions + max(0.0, tr.weave - 0.3) / 0.4 + 0.6 * tr.lurches
                 + 0.35 * tr.unsignalled)
        tr.risk = 1.0 - math.exp(-z)
        tr.lat_sigma = min(2.0, 1.2 * max(0.0, tr.weave - 0.2) + 0.5 * tr.excursions)
        tr.brake_prone = 1.0 - math.exp(-tr.hard_brakes)
        if len(tr.notes) > 6:
            tr.notes = tr.notes[-6:]

    @staticmethod
    def _learn_from(tr: Track, o, t, lane, bl, world):
        """Answer the open questions the 2nd brain keeps about this agent, from what is visible:
        a blinker came on -> did it move over? it braked hard for nothing -> did it do it again?"""
        if tr.kind in ("car", "truck", "bus", "moto") and lane:
            if bl and not tr.prev_blink:
                ln = world.map.lanes.get(lane)
                near_end = ln is not None and ln.length - float(getattr(o, "s", 0.0)) < 45.0
                tr.blink_on_t, tr.blink_lane = (-1.0, "") if near_end else (t, lane)
            if tr.blink_on_t >= 0.0:
                if lane != tr.blink_lane:
                    pl = world.map.lanes.get(tr.blink_lane)
                    if pl is not None and lane in (pl.left, pl.right):
                        _bel.observe("blinker_then_lc", True, sample=t - tr.blink_on_t)
                    tr.blink_on_t = -1.0  # moved over, or turned off onto another road (not a lane change)
                elif t - tr.blink_on_t > 5.0:
                    _bel.observe("blinker_then_lc", False)
                    tr.blink_on_t = -1.0
            tr.prev_blink = bl
        if tr.hb_first_t >= 0.0 and not tr.hb_answered and t - tr.hb_first_t > 30.0:
            _bel.observe("hardbrake_repeat", False)
            tr.hb_answered = True
        if tr.lurch_first_t >= 0.0 and t - tr.lurch_first_t > 20.0:
            _bel.observe("ped_lurch_repeat", False)
            tr.lurch_first_t = -1.0

    def _learned_update(self, world, ego):
        """Learned part: P(my own 2 s prediction of this agent will miss), from what I have seen it do.
        Agents the model expects to surprise us (well above the ordinary level for their kind) get the
        same extra caution as hand-detected risky behaviour."""
        from learn.surprise import KINDS, features
        rows, trs = [], []
        for o in list(world.vehicles.values()) + list(world.actors.values()) + list(world.peds.values()):
            if o is ego or o.id not in self.tracks:
                continue
            if (o.x - ego.x) ** 2 + (o.y - ego.y) ** 2 > 60.0 ** 2:
                continue
            tr = self.tracks[o.id]
            rows.append(features(tr, o, ego))
            trs.append(tr)
        if not rows:
            return
        p = self.learned.prob(np.stack(rows))
        for tr, pi in zip(trs, p):
            tr.surprise = 0.7 * tr.surprise + 0.3 * float(pi) if tr.surprise else float(pi)
            ki = KINDS.index(tr.kind) if tr.kind in KINDS else len(KINDS)
            tr.learned_risk = self.learned.calibrated(tr.surprise, ki)
            if tr.learned_risk > 0.0:
                tr.risk = 1.0 - (1.0 - tr.risk) * (1.0 - tr.learned_risk)
                if tr.learned_risk > 0.3 and (not tr.notes or tr.notes[-1][1] != "hard to predict (learned)"):
                    tr.notes.append((round(world.t, 1), "hard to predict (learned)"))

    def _lane_rel(self, world, o, v, hd, kind):
        """(lane id, lateral offset +right, lateral speed +right, heading misalignment, moving against
        the lane) w.r.t. the nearest drivable lane centre. Pedestrians: not lane-bound."""
        if kind in ("ped", "child", "animal", "debris") and getattr(o, "lane", None) is None:
            return "", 0.0, 0.0, 0.0, False
        ln0 = getattr(o, "lane", None)
        if ln0 is not None:
            # vehicles: the perceived proxy is already map-matched to the lane it physically occupies
            s_, _ = ln0.poly.project(o.x, o.y)
            _, _, hl = (float(u) for u in ln0.poly.at(min(max(s_, 0.0), ln0.length)))
            rel = (hd - hl + math.pi) % (2 * math.pi) - math.pi
            against = v > 1.0 and abs(rel) > 2.3
            mis = abs(rel) if abs(rel) <= math.pi / 2 else math.pi - abs(rel)
            return ln0.id, float(getattr(o, "d", 0.0)), float(getattr(o, "d_dot", 0.0)), mis, bool(against)
        m = world.map
        ent = getattr(m, "_drivable_idx", None)  # cached on the map itself (never stale across maps)
        if ent is None:
            kinds = ("drive", "ramp", "connector")
            ok = np.array([m.lanes[m._lane_ids[i]].kind in kinds for i in m._idx_owner], bool)
            ent = m._drivable_idx = (m._idx_pts[ok], m._idx_owner[ok], m._idx_s[ok])
        pts, own, ss = ent
        if not len(pts):
            return "", 0.0, 0.0, 0.0, False
        d2 = (pts[:, 0] - o.x) ** 2 + (pts[:, 1] - o.y) ** 2
        near = np.argpartition(d2, min(8, len(d2) - 1))[:8]
        best = None
        for k in near:  # nearest lane, preferring one roughly aligned with how it moves (intersections)
            ln = m.lanes[m._lane_ids[own[k]]]
            s_, _ = ln.poly.project(o.x, o.y)
            cx, cy, hl = (float(u) for u in ln.poly.at(min(max(s_, 0.0), ln.length)))
            rel = (hd - hl + math.pi) % (2 * math.pi) - math.pi
            mis = abs(rel) if abs(rel) <= math.pi / 2 else math.pi - abs(rel)
            sc = math.sqrt(float(d2[k])) + 3.0 * mis
            if best is None or sc < best[0]:
                best = (sc, ln, cx, cy, hl, rel, mis)
        _, ln, cx, cy, hl, rel, mis = best
        d = (o.x - cx) * math.sin(hl) - (o.y - cy) * math.cos(hl)  # +right of the lane direction
        d_dot = -v * math.sin(rel)  # +right
        against = v > 1.0 and abs(rel) > 2.3
        return ln.id, float(d), float(d_dot), mis, bool(against)

    @staticmethod
    def _hard_brake(tr: Track, t, v, light):
        """A hard brake seen on the *track*, not on one frame: speed now against speed ~0.6 s ago, with a
        threshold that rises with how much this track's speed measurement jitters (rain, fog, range), and —
        when the cameras report brake lights — the lights on for the whole time. Returns the speed it had
        before braking, or None."""
        hist = tr.hist
        ref = None
        for h in reversed(hist):
            age = t - h[0]
            if age >= 0.45:
                ref = h if age <= 1.0 else None
                break
        if ref is None or ref[1] < 2.0:
            return None
        dec = (v - ref[1]) / (t - ref[0])
        vs = [h[1] for h in hist][-20:] + [v]
        jit = 0.0
        if len(vs) >= 5:
            d2 = np.abs(np.diff(vs, 2))
            jit = float(np.median(d2)) / 0.95  # ~ std of the frame-to-frame speed noise
        if dec > -(3.0 + 7.0 * jit):
            return None
        if light is not None and not (tr.brake_on_since >= 0.0 and t - tr.brake_on_since >= 0.3):
            return None
        return float(ref[1])

    @staticmethod
    def _count_hard_brake(tr: Track, t):
        tr.hard_brakes += 1.0
        if tr.hb_first_t >= 0.0 and not tr.hb_answered and t - tr.hb_first_t <= 30.0:
            _bel.observe("hardbrake_repeat", True)
            tr.hb_answered = True
        if tr.hb_first_t < 0.0:
            tr.hb_first_t = t
        tr.notes.append((round(t, 1), "hard brake, nothing ahead"))

    # ------------------------------------------------------------------ queries
    def get(self, oid) -> Track | None:
        return self.tracks.get(oid)

    def risk(self, oid) -> float:
        tr = self.tracks.get(oid)
        return tr.risk if tr else 0.0

    def trust(self, oid) -> float:
        """How far the data-trained motion modes may be believed for this agent (1 = as usual, 0 = not at
        all): the more the brain expects its own prediction of it to miss, the less the learned modes count."""
        tr = self.tracks.get(oid)
        return 1.0 if tr is None else max(0.0, 1.0 - tr.learned_risk)

    def still_for(self, oid, t) -> float:
        """Seconds we have watched it stand still (0 if moving or unknown)."""
        tr = self.tracks.get(oid)
        return (t - tr.still_since) if tr is not None and tr.still_since >= 0.0 else 0.0

    def seen_for(self, oid, t) -> float:
        tr = self.tracks.get(oid)
        return (t - tr.first_t) if tr is not None and tr.first_t >= 0.0 else 0.0

    def summary(self, top=6):
        rows = sorted((tr for tr in self.tracks.values() if tr.risk > 0.15), key=lambda tr: -tr.risk)[:top]
        return [{"id": tr.id, "kind": tr.kind, "risk": round(tr.risk, 2), "weave": round(tr.weave, 2),
                 "hard_brakes": round(tr.hard_brakes, 1), "excursions": round(tr.excursions, 1),
                 "surprise": round(tr.surprise, 2), "learned": round(tr.learned_risk, 2),
                 "why": tr.notes[-1][1] if tr.notes else ("weaving" if tr.weave > 0.4 else "")} for tr in rows]
