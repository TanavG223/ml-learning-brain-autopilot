"""Scripted hazard scenarios ("crazy drivers") + metrics.

Every scenario builds a clean world (no background traffic), places the ego and one or more
adversaries, and scripts them. Parameters are sampled from ranges so each run is different.
The planner never sees the script: free-path adversaries are `Actor`s that the predictor can
only extrapolate (constant velocity / turn rate), exactly like an unknown driver.

Metrics per run (ScenarioRun):
  * onset_t      — when the hazard becomes observable (brake lights, lateral motion, red-light
                   point-of-no-return, actor appears...)
  * reaction_s   — first strong ego response after onset (brake command ≤ -2.5 m/s² or an
                   evasive lane change). Negative / 0 with `anticipated` when it was already
                   slowing before onset.
  * min_gap_m    — closest approach between the ego and the threat(s), body to body (approx.)
  * max_decel    — hardest ego deceleration
  * outcome      — avoided | collision (+ category from the world's fault classifier)
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from .agents import DIMS, Actor, Ped, Vehicle
from .geometry import Polyline, smoothstep5
from .roadmap import Destination


# ---------------------------------------------------------------------------- helpers
def straight_succ(lanes, lane, prefer_k=None):
    succ = lane.successors
    if not succ:
        return None
    for sid in succ:
        if lanes[sid].movement == "straight":
            if prefer_k is None or sid.endswith(":" + str(prefer_k)):
                return sid
    for sid in succ:
        if lanes[sid].movement in (None, "straight") and not sid.startswith("ramp_off"):
            return sid
    return succ[0]


def chain(lanes, lane_id, length, first=None):
    """Lane ids following straight successors from lane_id for at least `length` m."""
    ids = [lane_id]
    acc = lanes[lane_id].length
    cur = lanes[lane_id]
    while acc < length:
        nxt = first.pop(0) if first else straight_succ(lanes, cur)
        if nxt is None:
            break
        ids.append(nxt)
        cur = lanes[nxt]
        acc += cur.length
    return ids


def chain_poly(lanes, ids, s0=0.0, length=1e9, reverse=False, offset=0.0):
    pts = []
    acc = 0.0
    for i, lid in enumerate(ids):
        ln = lanes[lid]
        a = s0 if i == 0 else 0.0
        b = ln.length
        ss = np.arange(a, b, 1.0)
        x, y, h = ln.poly.at(ss)
        if offset:
            x = x + offset * np.sin(h)
            y = y - offset * np.cos(h)
        pts.append(np.stack([x, y], 1))
        acc += b - a
        if acc > length:
            break
    P = np.concatenate(pts)
    if reverse:
        P = P[::-1]
    return Polyline(P)


def advance(lanes, lane_id, s, ds):
    """Walk ds metres along straight successors (ds may be negative → predecessors)."""
    ln = lanes[lane_id]
    s = s + ds
    while s > ln.length:
        nxt = straight_succ(lanes, ln)
        if nxt is None:
            return ln.id, ln.length
        s -= ln.length
        ln = lanes[nxt]
    while s < 0:
        if not ln.predecessors:
            return ln.id, 0.0
        ln = lanes[ln.predecessors[0]]
        s += ln.length
    return ln.id, s


def place_ego(w, lane_id, s, v):
    ego = w.ego
    ego.lane = w.map.lanes[lane_id]
    ego.s, ego.v, ego.a, ego.a_cmd = s, v, 0.0, 0.0
    ego.d = ego.d_dot = 0.0
    ego.lc_T, ego.lc_dir = 0.0, None
    ego.route = []
    ego.update_pose()


def add_vehicle(w, lane_id, s, v, kind="car", scripted=True):
    veh = w._make_vehicle(w.map.lanes[lane_id], s, v, kind)
    veh.cutin, veh.runner, veh.target_exit = False, "", None
    veh.scripted = scripted
    veh.v0 = max(v, 1.0)
    veh.flags.add("scripted")
    return veh


def add_actor(w, kind, path: Polyline, s, v, flags=()):
    L, W = DIMS.get(kind, DIMS["car"])
    ac = Actor(w._id(), kind if kind != "animal" else "ped", path, s, v, length=L, width=W)
    if kind == "animal":
        ac.length, ac.width = 1.8, 0.7
    ac.flags.update(flags)
    ac.flags.add("scripted")
    ac.update_pose()
    w.actors[ac.id] = ac
    return ac


def set_green(w, conn_lane, t_at, green_elapsed):
    """Shift the signal so `conn_lane`'s movement has been green for `green_elapsed` s at time t_at."""
    sp = w.map.signals[conn_lane.signal]
    start = 0.0
    for nm, dur in sp.phases:
        if nm == conn_lane.phase:
            break
        start += dur
    sp.offset = (start + green_elapsed - t_at) % sp.cycle


def conflict_point(p1: Polyline, p2: Polyline):
    """Arc lengths (s1, s2) where two paths come closest."""
    A = p1.pts[:, None, :] - p2.pts[None, :, :]
    d2 = (A ** 2).sum(-1)
    i, j = np.unravel_index(np.argmin(d2), d2.shape)
    return float(p1.s[i]), float(p2.s[j]), float(math.sqrt(d2[i, j]))


def _corners(o):
    c, s = math.cos(o.h), math.sin(o.h)
    hl, hw = o.length / 2, o.width / 2
    return np.array([[o.x + c * dx - s * dy, o.y + s * dx + c * dy]
                     for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))])


def _seg_pt(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def body_gap(a, b):
    """Exact distance between the two bounding boxes (0 or negative when they overlap)."""
    from .geometry import obb_overlap
    if math.hypot(a.x - b.x, a.y - b.y) > 30.0:
        return math.hypot(a.x - b.x, a.y - b.y) - (a.length + b.length) / 2
    if obb_overlap((a.x, a.y, a.h, a.length, a.width), (b.x, b.y, b.h, b.length, b.width)):
        return 0.0
    A, B = _corners(a), _corners(b)
    d = min(_seg_pt(p, B[i], B[(i + 1) % 4]) for p in A for i in range(4))
    return min(d, min(_seg_pt(p, A[i], A[(i + 1) % 4]) for p in B for i in range(4)))


def smooth_lat(ac, t, t0, T, D):
    """Set Actor lateral rate for a smooth move of D metres starting at t0 over T seconds."""
    if t < t0 or t > t0 + T:
        ac.d_rate = 0.0
        return
    tau = (t - t0) / T
    ac.d_rate = D * 30.0 * tau * tau * (1 - tau) * (1 - tau) / T  # derivative of smoothstep5


# ---------------------------------------------------------------------------- run state
@dataclass
class ScenarioRun:
    sid: str
    name: str
    road: str
    params: dict
    threats: list = field(default_factory=list)
    onset_t: float | None = None
    onset_note: str = ""
    reaction_t: float | None = None
    anticipated: bool = False
    min_gap: float = 1e9
    max_decel: float = 0.0
    a_at_onset: float = 0.0
    status: str = "running"
    note: str = ""
    collision: dict | None = None
    end_t: float = 30.0
    t_start: float = 0.0
    _col0: int = 0
    _lc0: bool = False

    def onset(self, w, note):
        if self.onset_t is None:
            self.onset_t = w.t
            self.onset_note = note
            self.a_at_onset = w.ego.a_cmd
            self.anticipated = w.ego.a_cmd < -1.0
            self._lc0 = w.ego.in_lane_change

    def observe(self, w):
        ego = w.ego
        self.max_decel = min(self.max_decel, ego.a)
        for o in self.threats:
            if getattr(o, "dead", False):
                continue
            self.min_gap = min(self.min_gap, body_gap(ego, o))
        if self.onset_t is not None and self.reaction_t is None:
            strong_brake = ego.a_cmd <= min(-2.5, self.a_at_onset - 1.5)
            swerve = ego.in_lane_change and not self._lc0
            if strong_brake or swerve:
                self.reaction_t = w.t
        if self.status == "running":
            new = w.ego_collisions[self._col0:]
            if new:
                self.collision = new[0]
                self.status = "collision"
                self.note = f"collision ({new[0]['category']}) with {new[0]['other_kind']}"
            elif w.t - self.t_start >= self.end_t:
                self.status = "avoided"
                self.note = (f"avoided — min gap {self.min_gap:.1f} m" if self.min_gap < 1e8 else "avoided")

    def summary(self):
        rt = None
        if self.onset_t is not None and self.reaction_t is not None:
            rt = round(self.reaction_t - self.onset_t, 2)
        elif self.onset_t is not None and self.anticipated:
            rt = 0.0
        return {"id": self.sid, "name": self.name, "road": self.road, "status": self.status,
                "note": self.note, "params": {k: (round(v, 2) if isinstance(v, float) else v)
                                              for k, v in self.params.items()},
                "onset_t": None if self.onset_t is None else round(self.onset_t - self.t_start, 2),
                "onset": self.onset_note, "reaction_s": rt, "anticipated": self.anticipated,
                "min_gap_m": None if self.min_gap > 1e8 else round(self.min_gap, 2),
                "max_decel": round(self.max_decel, 2),
                "collision": self.collision}

    def live(self, w, driver):
        s = self.summary()
        return {"id": self.sid, "name": self.name, "driver": driver, "status": self.status,
                "note": self.note or (self.onset_note if self.onset_t is not None else "waiting for hazard"),
                "t": round(w.t - self.t_start, 1), "reaction_s": s["reaction_s"], "min_gap_m": s["min_gap_m"]}


# ---------------------------------------------------------------------------- library
REGISTRY: dict[str, dict] = {}


def scenario(sid, name, road, params, nhtsa=None, desc=""):
    def deco(fn):
        REGISTRY[sid] = {"id": sid, "name": name, "road": road, "params": params, "fn": fn,
                         "nhtsa": nhtsa, "desc": desc}
        return fn
    return deco


def U(rng, lo, hi):
    return rng.uniform(lo, hi)


HW_EGO = ("hw:0:1", 120.0)


def _hw_dest(w, k):
    last = max(int(l.split(":")[1]) for l in w.map.lanes if l.startswith("hw:"))
    lid = f"hw:{last}:{k}"
    return Destination(f"d_scn_{k}", "Highway ahead", lid, w.map.lanes[lid].length - 30.0)


# ----- highway ---------------------------------------------------------------
@scenario("lead_hard_brake", "Lead car slams on the brakes", "highway",
          {"v": (25, 29.5), "gap_s": (1.0, 2.0), "decel": (5.0, 9.0), "t_trigger": (3, 6)},
          nhtsa="26 lead vehicle decelerating", desc="Lead brakes hard to a stop for no visible reason.")
def _lead_hard_brake(w, run, rng, p):
    place_ego(w, *HW_EGO, p["v"])
    lid, s = advance(w.map.lanes, HW_EGO[0], HW_EGO[1], 4.7 + p["v"] * p["gap_s"])
    lead = add_vehicle(w, lid, s, p["v"])
    run.threats = [lead]

    def tick(w):
        t = w.t - run.t_start
        lead.a_cmd = -p["decel"] if t >= p["t_trigger"] else 0.0
        if t >= p["t_trigger"] and lead.a < -1.0:
            run.onset(w, f"lead braking {p['decel']:.1f} m/s²")
    return tick, _hw_dest(w, 1)


@scenario("brake_check_scam", "Insurance scam: cut in + brake check", "highway",
          {"v": (25, 29.5), "cut_gap": (6, 14), "decel": (6.0, 9.0), "lc_T": (1.2, 2.2), "delay": (0.3, 1.2)},
          nhtsa="19 + 26", desc="Swoop in front with a short gap, then brake hard on purpose.")
def _brake_check(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, *HW_EGO, p["v"])
    lid, s = advance(lanes, "hw:0:0", HW_EGO[1], -6.0)
    path = chain_poly(lanes, chain(lanes, lid, 1500), s)
    sc = add_actor(w, "car", path, 0.0, p["v"] + 3.0, flags=("aggressive",))
    run.threats = [sc]
    st = {"phase": "pass", "t_lc": None}

    def tick(w):
        t = w.t
        ego = w.ego
        # longitudinal position of scammer relative to ego front
        dx = (sc.x - ego.x) * math.cos(ego.h) + (sc.y - ego.y) * math.sin(ego.h)
        if st["phase"] == "pass":
            sc.a_cmd = 0.0
            sc.v = ego.v + 5.0
            if dx - 4.7 >= p["cut_gap"]:
                st["phase"], st["t_lc"] = "cut", t
                sc.v = max(ego.v + 0.5, sc.v - 2.0)
        if st["phase"] == "cut":
            smooth_lat(sc, t, st["t_lc"], p["lc_T"], 3.6)
            if abs(sc.d_rate) > 0.3:
                run.onset(w, "car cutting in from the left")
            if t > st["t_lc"] + p["lc_T"] + p["delay"]:
                st["phase"] = "brake"
                sc.d_rate = 0.0
        if st["phase"] == "brake":
            sc.a_cmd = -p["decel"] if sc.v > 0.1 else 0.0
    return tick, _hw_dest(w, 1)


@scenario("swoop_and_squat", "Swoop-and-squat staged crash", "highway",
          {"v": (25, 29.5), "gap_s": (1.0, 1.8), "decel": (7.0, 9.0)},
          nhtsa="26", desc="Accomplice swoops in front of the car ahead, which slams on its brakes.")
def _swoop_squat(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, *HW_EGO, p["v"])
    lid, s = advance(lanes, HW_EGO[0], HW_EGO[1], 4.7 + p["v"] * p["gap_s"])
    squat = add_vehicle(w, lid, s, p["v"])
    lid2, s2 = advance(lanes, "hw:0:0", HW_EGO[1], 4.7 + p["v"] * p["gap_s"] - 8.0)
    swoop = add_actor(w, "car", chain_poly(lanes, chain(lanes, lid2, 1500), s2), 0.0, p["v"] + 4.0,
                      flags=("aggressive",))
    run.threats = [squat, swoop]
    st = {"t_lc": None}

    def tick(w):
        t = w.t
        dx = (swoop.x - squat.x) * math.cos(squat.h) + (swoop.y - squat.y) * math.sin(squat.h)
        if st["t_lc"] is None and dx > 6.0:
            st["t_lc"] = t
        if st["t_lc"] is not None:
            smooth_lat(swoop, t, st["t_lc"], 1.4, 3.6)
            if t > st["t_lc"] + 1.0:
                squat.a_cmd = -p["decel"]
                if squat.a < -1.0:
                    run.onset(w, "car ahead slams brakes (staged)")
            if t > st["t_lc"] + 1.6:
                swoop.a_cmd = -3.0
    return tick, _hw_dest(w, 1)


@scenario("cut_in_close", "Aggressive cut-in", "highway",
          {"v": (25, 29.5), "dv": (-6, 1), "gap": (3, 15), "lc_T": (1.2, 3.0), "side": (0, 1)},
          nhtsa="19 changing lanes", desc="Adjacent car cuts in with a short gap, slower than us.")
def _cut_in(w, run, rng, p):
    lanes = w.map.lanes
    side = "hw:0:0" if p["side"] < 0.5 else "hw:0:2"
    D = 3.6 if side == "hw:0:0" else -3.6
    place_ego(w, *HW_EGO, p["v"])
    lid, s = advance(lanes, side, HW_EGO[1], -15.0)
    c = add_actor(w, "car", chain_poly(lanes, chain(lanes, lid, 1500), s), 0.0, p["v"] + 4.0)
    run.threats = [c]
    st = {"t_lc": None}

    def tick(w):
        t = w.t
        ego = w.ego
        dx = (c.x - ego.x) * math.cos(ego.h) + (c.y - ego.y) * math.sin(ego.h)
        if st["t_lc"] is None:
            c.v = ego.v + 4.0
            if dx - 4.7 >= p["gap"]:
                st["t_lc"] = t
                c.v = max(ego.v + p["dv"], 3.0)
        else:
            smooth_lat(c, t, st["t_lc"], p["lc_T"], D)
            if abs(c.d_rate) > 0.3:
                run.onset(w, "cut-in starting")
    return tick, _hw_dest(w, 1)


@scenario("sideswipe_drift", "Distracted driver drifts into our lane", "highway",
          {"v": (25, 29.5), "offset": (-4, 4), "lat_v": (0.4, 1.2), "t_trigger": (2, 5), "side": (0, 1)},
          nhtsa="20 drifting", desc="Car alongside drifts over the line without signalling (phone).")
def _drift(w, run, rng, p):
    lanes = w.map.lanes
    side = "hw:0:0" if p["side"] < 0.5 else "hw:0:2"
    D = 1.0 if side == "hw:0:0" else -1.0
    place_ego(w, *HW_EGO, p["v"])
    lid, s = advance(lanes, side, HW_EGO[1], p["offset"])
    c = add_actor(w, "car", chain_poly(lanes, chain(lanes, lid, 1500), s), 0.0, p["v"], flags=("distracted",))
    run.threats = [c]

    def tick(w):
        t = w.t - run.t_start
        ego = w.ego
        if t < p["t_trigger"]:
            c.v = ego.v  # alongside until the drift starts, then holds its speed (not looking)
        if t >= p["t_trigger"] and abs(c.d) < 3.0:
            c.d_rate = D * p["lat_v"]
            run.onset(w, "car alongside drifting into lane")
        elif abs(c.d) >= 3.0:
            c.d_rate = 0.0
    return tick, _hw_dest(w, 1)


@scenario("blind_spot_merge", "Car merges into us from the blind spot", "highway",
          {"v": (25, 29.5), "offset": (-7, -2), "lc_T": (1.5, 3.0), "side": (0, 1)},
          nhtsa="19", desc="Car slightly behind in the next lane changes lanes without looking.")
def _blind_merge(w, run, rng, p):
    lanes = w.map.lanes
    side = "hw:0:0" if p["side"] < 0.5 else "hw:0:2"
    D = 3.6 if side == "hw:0:0" else -3.6
    place_ego(w, *HW_EGO, p["v"])
    lid, s = advance(lanes, side, HW_EGO[1], p["offset"])
    c = add_actor(w, "car", chain_poly(lanes, chain(lanes, lid, 1500), s), 0.0, p["v"] + 0.5)
    run.threats = [c]
    st = {"t0": run.t_start + 3.0}

    def tick(w):
        if w.t < st["t0"]:
            c.v = w.ego.v
        smooth_lat(c, w.t, st["t0"], p["lc_T"], D)
        if abs(c.d_rate) > 0.3:
            run.onset(w, "merging into our lane from blind spot")
    return tick, _hw_dest(w, 1)


@scenario("weaving_drunk", "Drunk driver weaving", "highway",
          {"v": (25, 29.5), "ahead": (5, 25), "amp": (1.0, 2.2), "period": (3.0, 6.0), "side": (0, 1)},
          desc="Impaired driver ahead in the next lane weaves across the lane line, speed varies.")
def _weave(w, run, rng, p):
    lanes = w.map.lanes
    side = "hw:0:0" if p["side"] < 0.5 else "hw:0:2"
    sg = 1.0 if side == "hw:0:0" else -1.0
    place_ego(w, *HW_EGO, p["v"])
    lid, s = advance(lanes, side, HW_EGO[1], p["ahead"])
    c = add_actor(w, "car", chain_poly(lanes, chain(lanes, lid, 1500), s), 0.0, p["v"] - 2.0, flags=("impaired",))
    run.threats = [c]
    om = 2 * math.pi / p["period"]

    def tick(w):
        t = w.t - run.t_start
        if t < 1.0:
            return
        tt = t - 1.0
        c.d_rate = sg * p["amp"] * om * math.sin(om * tt) * 0.5
        c.a_cmd = 1.5 * math.sin(0.7 * tt)
        if abs(c.d) > 0.9:
            run.onset(w, "weaving over the lane line")
    return tick, _hw_dest(w, 1)


@scenario("wrong_way_highway", "Wrong-way driver on the highway", "highway",
          {"v": (25, 29.5), "v_ww": (20, 33), "dist": (250, 450), "lane": (0, 2)},
          desc="Car driving against traffic in our lane at highway speed (NTSB wrong-way study).")
def _wrong_way_hw(w, run, rng, p):
    lanes = w.map.lanes
    k = int(round(p["lane"]))
    place_ego(w, f"hw:0:{k}", HW_EGO[1], p["v"])
    lid, s = advance(lanes, f"hw:0:{k}", HW_EGO[1], 0.0)
    ids = chain(lanes, lid, p["dist"] + 300)
    fwd = chain_poly(lanes, ids, s)
    start_s = fwd.length - min(p["dist"], fwd.length - 5)
    rev = Polyline(fwd.pts[::-1])
    c = add_actor(w, "car", rev, fwd.length - p["dist"], p["v_ww"], flags=("wrongway",))
    del start_s
    run.threats = [c]

    def tick(w):
        run.onset(w, "wrong-way car approaching head-on")
    return tick, _hw_dest(w, k)


@scenario("stalled_reveal", "Lead swerves away from a stopped car", "highway",
          {"v": (25, 29.5), "gap_s": (1.2, 2.0), "reveal": (40, 90), "lc_T": (1.5, 2.5)},
          nhtsa="27 lead vehicle stopped (cut-out)", desc="Car ahead changes lanes at the last moment, revealing a stalled car.")
def _cut_out(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, *HW_EGO, p["v"])
    gap = 4.7 + p["v"] * p["gap_s"]
    lid, s = advance(lanes, HW_EGO[0], HW_EGO[1], gap)
    lead = add_actor(w, "car", chain_poly(lanes, chain(lanes, lid, 1500), s), 0.0, p["v"])
    lid2, s2 = advance(lanes, HW_EGO[0], HW_EGO[1], gap + p["v"] * 6.0 + p["reveal"])
    stalled = add_vehicle(w, lid2, s2, 0.0)
    stalled.stall_until = 1e9
    stalled.flags.add("stalled")
    run.threats = [lead, stalled]
    st = {"t": None}

    def tick(w):
        stalled.a_cmd, stalled.v = 0.0, 0.0
        d = math.hypot(stalled.x - lead.x, stalled.y - lead.y)
        if st["t"] is None and d < p["reveal"]:
            st["t"] = w.t
        if st["t"] is not None:
            smooth_lat(lead, w.t, st["t"], p["lc_T"], 3.6)
            run.onset(w, "stalled car revealed ahead")
    return tick, _hw_dest(w, 1)


@scenario("debris_in_lane", "Debris in the lane", "highway",
          {"v": (25, 29.5), "reveal": (50, 140)},
          nhtsa="37 object", desc="Tyre tread / box in our lane, first visible at the reveal distance.")
def _debris(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, *HW_EGO, p["v"])
    st = {"ac": None}

    def tick(w):
        if st["ac"] is None and w.t - run.t_start > 2.0:
            ego = w.ego
            lid, s = advance(lanes, ego.lane.id, ego.s, p["reveal"])
            path = chain_poly(lanes, [lid], s, 5.0)
            ac = add_actor(w, "debris", path, 0.0, 0.0, flags=("debris",))
            run.threats.append(ac)
            st["ac"] = ac
            run.onset(w, f"debris spotted {p['reveal']:.0f} m ahead")
    return tick, _hw_dest(w, 1)


@scenario("animal_crossing", "Deer runs across the highway", "highway",
          {"v": (25, 29.5), "ttc": (2.0, 5.0), "v_a": (4, 9)},
          nhtsa="11 animal", desc="Animal darts across the lanes in front of us.")
def _animal(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, *HW_EGO, p["v"])
    st = {"ac": None}

    def tick(w):
        if st["ac"] is None and w.t - run.t_start > 2.0:
            ego = w.ego
            ahead = ego.v * p["ttc"]
            lid, s = advance(lanes, ego.lane.id, ego.s, ahead)
            x, y, h = lanes[lid].poly.at(s)
            nx, ny = math.sin(h), -math.cos(h)  # right normal
            # time to reach our lane ~ ttc: start right of the road
            side = 10.0
            p0 = (float(x) + nx * side, float(y) + ny * side)
            p1 = (float(x) - nx * 25.0, float(y) - ny * 25.0)
            ac = add_actor(w, "animal", Polyline(np.array([p0, p1])), 0.0, p["v_a"], flags=("animal",))
            run.threats.append(ac)
            st["ac"] = ac
            run.onset(w, "animal running onto the road")
    return tick, _hw_dest(w, 1)


@scenario("tailgater_lead_brake", "Tailgater behind while the lead brakes", "highway",
          {"v": (25, 29.5), "gap_s": (1.2, 2.0), "decel": (3.0, 6.0), "tail_gap": (3, 8)},
          desc="Aggressive tailgater 0.2–0.4 s behind; lead brakes. Brake no harder than needed.")
def _tailgater(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, *HW_EGO, p["v"])
    lid, s = advance(lanes, HW_EGO[0], HW_EGO[1], 4.7 + p["v"] * p["gap_s"])
    lead = add_vehicle(w, lid, s, p["v"])
    lid2, s2 = advance(lanes, HW_EGO[0], HW_EGO[1], -(4.7 + p["tail_gap"]))
    tail = add_vehicle(w, lid2, s2, p["v"])
    tail.flags.add("tailgating")
    run.threats = [lead]
    hist = []

    def tick(w):
        t = w.t - run.t_start
        lead.a_cmd = -p["decel"] if 3.0 <= t < 3.0 + 2.5 else (0.0 if t < 3.0 else min(0.0, lead.a_cmd + 0.1))
        if t >= 3.0 and lead.a < -1.0:
            run.onset(w, "lead braking with tailgater behind")
        hist.append(w.ego.a)
        # tailgater copies our deceleration 0.8 s late, can't brake harder than 7
        k = max(0, len(hist) - 16)
        tail.a_cmd = max(-7.0, min(1.0, hist[k] if hist else 0.0))
    return tick, _hw_dest(w, 1)


@scenario("onramp_forced_merge", "On-ramp car forces its way in", "highway",
          {"v": (25, 29.5), "offset": (-4, 8)},
          desc="Merging car at the end of the acceleration lane pushes into our lane without yielding.")
def _onramp(w, run, rng, p):
    lanes = w.map.lanes
    # ego in the right lane approaching the first on-ramp merge
    place_ego(w, "hw:0:2", 250.0, p["v"])
    acc = lanes["hw:1:3"]
    merge_s = acc.length - 40.0  # merge near the end of the accel lane
    ego_dist = (lanes["hw:0:2"].length - 250.0) + merge_s * lanes["hw:1:2"].length / acc.length
    t_m = ego_dist / p["v"]
    on_ids = ["ramp_on_1", "hw:1:3"]
    path = chain_poly(lanes, on_ids, 0.0)
    target = lanes["ramp_on_1"].length + merge_s + p["offset"]
    v_m = p["v"]
    s0 = target - v_m * t_m
    c = add_actor(w, "car", path, max(0.0, s0), v_m, flags=("aggressive",))
    run.threats = [c]
    st = {"t": None}

    ego_lane0 = lanes["hw:0:2"]

    def tick(w):
        ego = w.ego
        if st["t"] is None:
            # keep arrival in sync with the ego so the merge happens alongside it
            if ego.lane.id == "hw:0:2":
                e_rem = (ego_lane0.length - ego.s) + merge_s * lanes["hw:1:2"].length / acc.length
            else:
                e_rem = merge_s * lanes["hw:1:2"].length / acc.length - ego.s
            c_rem = target - c.s
            if e_rem > 5.0 and c_rem > 5.0:
                c.v = max(8.0, min(35.0, ego.v * c_rem / e_rem))
        if st["t"] is None and c.s >= lanes["ramp_on_1"].length + merge_s - 8.0:
            st["t"] = w.t
        if st["t"] is not None:
            smooth_lat(c, w.t, st["t"], 2.0, 3.6)
            run.onset(w, "ramp car merging into us")
    return tick, _hw_dest(w, 2)


@scenario("road_rage_swerve", "Road rage: car swerves at us", "highway",
          {"v": (25, 29.5), "jab": (0.8, 1.6), "every": (2.0, 4.0), "side": (0, 1)},
          desc="Hostile driver alongside keeps jabbing toward our lane.")
def _road_rage(w, run, rng, p):
    lanes = w.map.lanes
    side = "hw:0:0" if p["side"] < 0.5 else "hw:0:2"
    sg = 1.0 if side == "hw:0:0" else -1.0
    place_ego(w, *HW_EGO, p["v"])
    lid, s = advance(lanes, side, HW_EGO[1], 0.0)
    c = add_actor(w, "car", chain_poly(lanes, chain(lanes, lid, 1500), s), 0.0, p["v"], flags=("hostile",))
    run.threats = [c]

    def tick(w):
        t = w.t - run.t_start
        ego = w.ego
        dx = (c.x - ego.x) * math.cos(ego.h) + (c.y - ego.y) * math.sin(ego.h)
        c.a_cmd = max(-4.0, min(3.0, (ego.v - c.v) * 1.2 - 0.4 * dx))  # stays alongside
        if c.v < p["v"] - 8.0:
            c.a_cmd = max(c.a_cmd, 0.0)  # won't crawl on the highway: dropping back escapes it
        if t < 2.0:
            return
        ph = (t - 2.0) % p["every"]
        if ph < 0.6:
            c.d_rate = sg * p["jab"] / 0.6 * 1.0
            run.onset(w, "hostile driver swerving at us")
        elif ph < 1.4:
            c.d_rate = -sg * p["jab"] / 0.8
        else:
            c.d_rate = 0.0
    return tick, _hw_dest(w, 1)


# ----- city ------------------------------------------------------------------
CITY_EGO = "n2_1>n2_2:1"  # northbound into intersection n2_2


def _city_dest(w, lane_id):
    lanes = w.map.lanes
    ids = chain(lanes, lane_id, 400)
    lid = next((i for i in ids[1:] if "~" not in i and lanes[i].length > 60), ids[-1])
    for i in ids[1:]:
        if "~" not in i:
            lid = i
    return Destination("d_scn", "Straight ahead", lid, lanes[lid].length * 0.6)


def _ego_conn(lanes, lane_id):
    return lanes[straight_succ(lanes, lanes[lane_id])]


@scenario("red_light_runner", "Red-light runner T-bone", "city",
          {"v": (9, 12), "v_r": (10, 17), "delta": (-1.0, 1.5), "side": (0, 1)},
          nhtsa="5 running red light / 31 straight crossing paths",
          desc="Cross traffic blows through its red as we enter on green.")
def _red_runner(w, run, rng, p):
    lanes = w.map.lanes
    ego_s = lanes[CITY_EGO].length - 75.0
    place_ego(w, CITY_EGO, ego_s, p["v"])
    conn = _ego_conn(lanes, CITY_EGO)
    set_green(w, conn, w.t + 75.0 / p["v"], 6.0)
    cross_in = "n1_2>n2_2:1" if p["side"] < 0.5 else "n3_2>n2_2:1"
    cin = lanes[cross_in]
    rconn = _ego_conn(lanes, cross_in)
    s_e, s_r, _ = conflict_point(conn.poly, rconn.poly)
    t_e = (75.0 + s_e) / p["v"]
    d_r = p["v_r"] * (t_e + p["delta"])
    r_s0 = cin.length + s_r - d_r
    if r_s0 < 0:
        r_s0 = 0.0
    veh = add_vehicle(w, cross_in, r_s0, p["v_r"])
    veh.runner = "reckless"
    veh.route = [rconn.id, straight_succ(lanes, rconn)]
    veh.flags.add("runner")
    run.threats = [veh]

    def tick(w):
        veh.a_cmd = 0.0
        if veh.lane.id == cross_in:
            dist = veh.lane.length - veh.s
            b_req = veh.v * veh.v / (2 * max(dist, 0.1))
            if b_req > 3.5 and w.signal_color(rconn) == "R":
                run.onset(w, "cross traffic not stopping for red")
        elif veh.lane.id == rconn.id:
            run.onset(w, "cross traffic ran the red")
    return tick, _city_dest(w, CITY_EGO)


@scenario("left_turn_across_path", "Oncoming car turns left in front of us", "city",
          {"v": (9, 12), "v_t": (5, 9), "delta": (-1.5, 1.0)},
          nhtsa="28 LTAP/OD at signalized junction", desc="Oncoming driver misjudges the gap and turns left across our path.")
def _ltap(w, run, rng, p):
    lanes = w.map.lanes
    ego_s = lanes[CITY_EGO].length - 70.0
    place_ego(w, CITY_EGO, ego_s, p["v"])
    conn = _ego_conn(lanes, CITY_EGO)
    set_green(w, conn, w.t + 70.0 / p["v"], 6.0)
    opp_in = "n2_3>n2_2:0"
    oin = lanes[opp_in]
    lconn = next(lanes[s] for s in oin.successors if lanes[s].movement == "left")
    s_e, s_t, _ = conflict_point(conn.poly, lconn.poly)
    t_e = (70.0 + s_e) / p["v"]
    d_t = p["v_t"] * (t_e + p["delta"])
    t_s0 = max(0.0, oin.length + s_t - d_t)
    veh = add_vehicle(w, opp_in, t_s0, p["v_t"])
    veh.route = [lconn.id, lconn.successors[0]]
    veh.flags.add("turning")
    run.threats = [veh]

    def tick(w):
        veh.a_cmd = 0.0
        if veh.lane.id == lconn.id and veh.s > 2.0:
            run.onset(w, "oncoming car turning left across our path")
        elif veh.lane.id == opp_in and veh.lane.length - veh.s < 6.0 and veh.v > 4.0:
            run.onset(w, "oncoming car entering without yielding")
    return tick, _city_dest(w, CITY_EGO)


def _midblock_cross(w, run, rng, p, kind, flags):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 10.0, p["v"])
    st = {"ac": None}

    def tick(w):
        ego = w.ego
        if st["ac"] is None and w.t - run.t_start > 1.5:
            ahead = ego.v * p["ttc"]
            lid, s = advance(lanes, ego.lane.id, ego.s, ahead)
            x, y, h = lanes[lid].poly.at(s)
            nx, ny = math.sin(h), -math.cos(h)
            # appear at the curb edge (as if stepping out from between parked cars)
            c0 = 3.3  # from right-lane centre to curb ≈ 3.25 m
            p0 = (float(x) + nx * c0, float(y) + ny * c0)
            p1 = (float(x) - nx * 14.0, float(y) - ny * 14.0)
            ac = add_actor(w, kind, Polyline(np.array([p0, p1])), 0.0, p["v_p"], flags=flags)
            run.threats.append(ac)
            st["ac"] = ac
            run.onset(w, f"{kind} darting into the road")
        if st["ac"] is not None and p.get("stop_mid") and st["ac"].s > 3.3 + p["stop_mid"]:
            st["ac"].a_cmd = -6.0  # freezes in the lane
    return tick


@scenario("ped_dart_midblock", "Pedestrian darts out mid-block", "city",
          {"v": (9, 12), "ttc": (1.6, 4.0), "v_p": (1.6, 3.5), "stop_mid": (0.0, 0.0)},
          nhtsa="13 pedestrian, no maneuver", desc="Pedestrian steps out between parked cars and runs across.")
def _ped_dart(w, run, rng, p):
    if rng.random() < 0.3:
        p["stop_mid"] = rng.uniform(0.5, 2.0)
    return _midblock_cross(w, run, rng, p, "ped", ("darting",)), _city_dest(w, CITY_EGO)


@scenario("child_runs_out", "Child runs into the street", "city",
          {"v": (8, 11.5), "ttc": (1.5, 3.5), "v_p": (2.5, 4.5), "stop_mid": (0.0, 0.0)},
          nhtsa="13", desc="Small child chasing a ball runs into the road; harder to see, faster.")
def _child(w, run, rng, p):
    return _midblock_cross(w, run, rng, p, "child", ("child",)), _city_dest(w, CITY_EGO)


@scenario("ped_against_signal", "Pedestrian crosses against the light", "city",
          {"v": (9, 12), "ttc": (2.0, 5.0), "v_p": (1.3, 3.0)},
          nhtsa="12/13", desc="Pedestrian walks into the crosswalk on DON'T WALK while we have green.")
def _ped_dw(w, run, rng, p):
    lanes = w.map.lanes
    ego_s = lanes[CITY_EGO].length - 90.0
    place_ego(w, CITY_EGO, ego_s, p["v"])
    conn = _ego_conn(lanes, CITY_EGO)
    set_green(w, conn, w.t + 90.0 / p["v"], 6.0)
    # crosswalk on the far side of n2_2 crossing our path
    best = None
    for cw in w.map.crosswalks:
        if cw.node != "n2_2":
            continue
        cx = (cw.a[0] + cw.b[0]) / 2
        cy = (cw.a[1] + cw.b[1]) / 2
        s_c, lat = conn.poly.project(cx, cy)
        if abs(lat) < 8 and (best is None or s_c > best[0]):
            best = (s_c, cw)
    s_c, cw = best
    # start from the side to our right
    a, b = np.array(cw.a, float), np.array(cw.b, float)
    x, y, h = conn.poly.at(s_c)
    if (a[0] - x) * math.sin(h) - (a[1] - y) * math.cos(h) < 0:
        a, b = b, a
    st = {"ac": None}

    def tick(w):
        ego = w.ego
        dist = (lanes[CITY_EGO].length - ego.s) + s_c if ego.lane.id == CITY_EGO else s_c - ego.s
        if st["ac"] is None and dist < ego.v * p["ttc"] + 4.0:
            ac = add_actor(w, "ped", Polyline(np.array([a, b + (b - a) * 0.5])), 0.0, p["v_p"],
                           flags=("against_signal",))
            st["ac"] = ac
            run.threats.append(ac)
            run.onset(w, "pedestrian stepping off on DON'T WALK")
    return tick, _city_dest(w, CITY_EGO)


@scenario("cyclist_swerve", "Cyclist swerves out of the bike lane", "city",
          {"v": (9, 12), "ahead": (15, 40), "v_b": (4, 6.5), "lat_v": (0.8, 1.8)},
          nhtsa="15 pedalcyclist", desc="Cyclist swerves into the traffic lane (pothole / door) as we approach.")
def _cyclist(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 5.0, p["v"])
    bike_lane = CITY_EGO.replace(":1", ":b")
    path = chain_poly(lanes, chain(lanes, bike_lane, 300), 5.0 + p["ahead"])
    c = add_actor(w, "bike", path, 0.0, p["v_b"], flags=("swerving",))
    run.threats = [c]
    st = {"t": None}

    def tick(w):
        ego = w.ego
        dx = (c.x - ego.x) * math.cos(ego.h) + (c.y - ego.y) * math.sin(ego.h)
        if st["t"] is None and dx < max(12.0, ego.v * 1.8):
            st["t"] = w.t
        if st["t"] is not None:
            if c.d > -2.5:
                c.d_rate = -p["lat_v"]
                run.onset(w, "cyclist swerving into our lane")
            else:
                c.d_rate = 0.0
    return tick, _city_dest(w, CITY_EGO)


@scenario("wrong_way_city", "Wrong-way car on a city street", "city",
          {"v": (8, 12), "v_ww": (6, 13), "dist": (90, 180)},
          desc="Driver going the wrong way down our lane (one-way confusion).")
def _wrong_way_city(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 5.0, p["v"])
    ids = chain(lanes, CITY_EGO, p["dist"] + 60)
    fwd = chain_poly(lanes, ids, 5.0)
    rev = Polyline(fwd.pts[::-1])
    c = add_actor(w, "car", rev, max(0.0, fwd.length - p["dist"]), p["v_ww"], flags=("wrongway",))
    run.threats = [c]

    def tick(w):
        run.onset(w, "wrong-way car in our lane")
    return tick, _city_dest(w, CITY_EGO)


@scenario("head_on_crossover", "Oncoming car crosses the centre line", "city",
          {"v": (9, 12), "v_o": (9, 13), "ttc": (2.5, 5.0), "intrude": (1.5, 3.0)},
          nhtsa="22 opposite direction, no maneuver", desc="Distracted oncoming driver drifts over the yellow line into our lane.")
def _crossover(w, run, rng, p):
    lanes = w.map.lanes
    ego_lane = CITY_EGO.replace(":1", ":0")  # left lane, next to the centre line
    place_ego(w, ego_lane, 5.0, p["v"])
    # opposing left lane path, starting far ahead
    opp = "n2_2>n2_1:0"
    ids = []
    cur = lanes["n2_3>n2_2:0"]
    ids = ["n2_3>n2_2:0", straight_succ(lanes, cur), opp]
    path = chain_poly(lanes, ids, 0.0)
    closing = p["v"] + p["v_o"]
    d0 = closing * (p["ttc"] + 2.5)
    # place it so the gap to ego is d0
    ex, ey = w.ego.x, w.ego.y
    best = min(range(len(path.pts)), key=lambda i: (path.pts[i][0] - ex) ** 2 + (path.pts[i][1] - ey) ** 2)
    s_meet = float(path.s[best])
    c = add_actor(w, "car", path, max(0.0, s_meet - d0), p["v_o"], flags=("distracted",))
    run.threats = [c]
    st = {"t": None}

    def tick(w):
        ego = w.ego
        d = math.hypot(c.x - ego.x, c.y - ego.y)
        if st["t"] is None and d < closing * p["ttc"]:
            st["t"] = w.t
        if st["t"] is not None:
            # opposing lane: +d is right of its travel = towards the centre is LEFT (negative)
            if c.d > -p["intrude"] - 1.75 and w.t - st["t"] < 3.0:
                c.d_rate = -1.6
                run.onset(w, "oncoming car crossing the centre line")
            elif w.t - st["t"] >= 3.0 and c.d < 0:
                c.d_rate = 1.2
            else:
                c.d_rate = 0.0
    return tick, _city_dest(w, ego_lane)


@scenario("lead_brake_city", "Distracted lead stops short", "city",
          {"v": (9, 12), "gap_s": (0.9, 1.8), "decel": (5.0, 8.5), "t_trigger": (2, 4)},
          nhtsa="26", desc="Driver ahead suddenly stops (missed turn / phone).")
def _lead_city(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 5.0, p["v"])
    lid, s = advance(lanes, CITY_EGO, 5.0, 4.7 + p["v"] * p["gap_s"])
    lead = add_vehicle(w, lid, s, p["v"])
    run.threats = [lead]
    conn = _ego_conn(lanes, CITY_EGO)
    set_green(w, conn, w.t, 3.0)

    def tick(w):
        t = w.t - run.t_start
        lead.a_cmd = -p["decel"] if t >= p["t_trigger"] else 0.0
        if t >= p["t_trigger"] and lead.a < -1.0:
            run.onset(w, "lead car stopping short")
    return tick, _city_dest(w, CITY_EGO)


@scenario("car_pulls_out", "Parked car pulls out in front", "city",
          {"v": (9, 12), "ttc": (1.5, 3.5), "v_c": (2, 5)},
          nhtsa="18 parking/departing", desc="Car leaves a parking spot without looking, into our lane.")
def _pull_out(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 5.0, p["v"])
    st = {"ac": None, "t": None}

    def tick(w):
        ego = w.ego
        if st["ac"] is None and w.t - run.t_start > 1.5:
            lid, s = advance(lanes, ego.lane.id, ego.s, ego.v * p["ttc"])
            path = chain_poly(lanes, chain(lanes, lid, 200), s)
            ac = add_actor(w, "car", path, 0.0, p["v_c"], flags=("pulling_out",))
            ac.d = 3.0  # parked at the curb (bike-lane side)
            ac.update_pose()
            st["ac"], st["t"] = ac, w.t
            run.threats.append(ac)
            run.onset(w, "parked car pulling out")
        if st["ac"] is not None:
            smooth_lat(st["ac"], w.t, st["t"], 2.5, -3.0)
    return tick, _city_dest(w, CITY_EGO)


def scenario_list():
    return [{"id": v["id"], "name": v["name"], "road": v["road"], "map": v["road"], "desc": v["desc"],
             "nhtsa": v["nhtsa"]}
            for v in REGISTRY.values()]


def sample_params(sid, rng):
    spec = REGISTRY[sid]["params"]
    return {k: (rng.uniform(lo, hi) if hi != lo else lo) for k, (lo, hi) in spec.items()}


def setup(world, sid, rng=None, params=None):
    """Install scenario `sid` into a freshly built world. Returns (ScenarioRun, destination)."""
    rng = rng or random.Random(world.seed)
    spec = REGISTRY[sid]
    p = dict(params) if params else sample_params(sid, rng)
    run = ScenarioRun(sid, spec["name"], spec["road"], p)
    run.t_start = world.t
    run._col0 = len(world.ego_collisions)
    tick, dest = spec["fn"](world, run, rng, p)
    world.scenario_hook = tick
    world._rebuild_occ()
    world._rebuild_arrays()
    return run, dest


from . import scenarios_ext  # noqa: E402,F401
