"""Extended hazard scenarios: coverage of eval/scenario_catalog.json beyond the core 24.

Registered into the same REGISTRY via the @scenario decorator (imported at the bottom of
sim/scenarios.py). Mapping catalogue id -> scenario id lives in eval/catalog_coverage.md.

Conventions (same as sim/scenarios.py):
  * Actors are free-path agents: the planner only extrapolates them (CV / CTRV / road-aligned).
  * Vehicles added with add_vehicle are lane-bound and `scripted` (no IDM; the tick sets a_cmd).
  * Lateral offsets `d` are +right of the path direction.
  * run.onset() marks when the hazard first becomes observable; run.threats are the agents the
    min-gap metric is measured against.
  * Parameter ranges follow the catalogue, intersected with what the maps allow (city speed limit
    11.2 m/s, highway 29.1 m/s, ramps 17.9 m/s).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .agents import DIMS
from .geometry import Polyline
from .roadmap import Destination
from .scenarios import (CITY_EGO, HW_EGO, _city_dest, _ego_conn, _hw_dest, add_actor, add_vehicle,
                        advance, chain, chain_poly, conflict_point, place_ego, set_green, smooth_lat)
from .scenarios import scenario as _register


def _prune(w, run):
    """The world silently deletes crashed / finished NPCs; mark them dead so the run's min-gap
    metric does not keep measuring against a frozen ghost."""
    for o in run.threats:
        if not getattr(o, "dead", False) and w.vehicles.get(o.id) is not o and w.actors.get(o.id) is not o:
            o.dead = True


def scenario(sid, name, road, params, nhtsa=None, desc=""):
    """Same as sim.scenarios.scenario, but every tick also prunes threats the world removed."""
    def deco(fn):
        def wrapped(w, run, rng, p):
            tick, dest = fn(w, run, rng, p)

            def tick2(w):
                tick(w)
                _prune(w, run)
            return tick2, dest
        wrapped.__module__ = fn.__module__
        wrapped.__name__ = fn.__name__
        _register(sid, name, road, params, nhtsa, desc)(wrapped)
        return fn
    return deco

# ---------------------------------------------------------------------------- geometry helpers
CITY_L0 = CITY_EGO.replace(":1", ":0")  # northbound left lane (next to the centre line)
CITY_BIKE = CITY_EGO.replace(":1", ":b")  # northbound bike lane
OPP_L0 = "n2_3>n2_2:0"  # southbound, left lane (the oncoming lane next to the centre line)
OPP_L1 = "n2_3>n2_2:1"
OPP_BIKE = "n2_3>n2_2:b"
SEMI = (16.5, 2.55)  # tractor-trailer
MOTO = (2.2, 0.8)
WHEELCHAIR = (1.1, 0.7)
SCOOTER = (1.2, 0.6)


def _t(w, run):
    return w.t - run.t_start


def _sib(lanes, lid, s, k):
    """Same position in sibling lane k ("hw:3:1" -> "hw:3:k")."""
    nid = lid.rsplit(":", 1)[0] + ":" + str(k)
    if nid not in lanes or nid == lid:
        return lid, s
    return nid, s * lanes[nid].length / lanes[lid].length


def _at(w, lid, s, ds, k=None):
    lanes = w.map.lanes
    lid2, s2 = advance(lanes, lid, s, ds)
    if k is not None:
        lid2, s2 = _sib(lanes, lid2, s2, k)
    return lid2, s2


def _ahead(w, gap, L=4.6, k=None):
    """(lane, s) for an object of length L whose rear is `gap` m ahead of the ego front."""
    ego = w.ego
    return _at(w, ego.lane.id, ego.s, ego.length / 2 + gap + L / 2, k)


def _pt(lanes, lid, s):
    x, y, h = lanes[lid].poly.at(s)
    return float(x), float(y), float(h)


def _off(x, y, h, d, a=0.0):
    """Point d metres right (+) / left (-) and a metres along heading h."""
    return (x + a * math.cos(h) + d * math.sin(h), y + a * math.sin(h) - d * math.cos(h))


def _rel(ref, o):
    """(along, lateral +left) of o in ref's frame, centre to centre."""
    c, s = math.cos(ref.h), math.sin(ref.h)
    dx, dy = o.x - ref.x, o.y - ref.y
    return dx * c + dy * s, -dx * s + dy * c


def _gap(ego, o):
    """Bumper gap from the ego front to o's rear (o ahead, roughly aligned)."""
    return _rel(ego, o)[0] - (ego.length + o.length) / 2


def _lane_path(w, lid, s, length=1500.0, offset=0.0, ids=None):
    lanes = w.map.lanes
    return chain_poly(lanes, ids or chain(lanes, lid, length + s), s, offset=offset)


def _veh(w, lid, s, v, kind="car", dims=None, flags=()):
    veh = add_vehicle(w, lid, s, v, kind if kind in DIMS else "car")
    if dims:
        veh.length, veh.width = dims
    veh.flags.update(flags)
    veh.route = chain(w.map.lanes, lid, 900)[1:]
    veh.update_pose()
    return veh


def _actor(w, kind, path, s, v, d=0.0, flags=(), dims=None):
    ac = add_actor(w, kind, path, s, v, flags=flags)
    if dims:
        ac.length, ac.width = dims
    ac.d = d
    ac.update_pose()
    return ac


def _lane_actor(w, kind, lid, s, v, d=0.0, flags=(), dims=None, length=1500.0):
    return _actor(w, kind, _lane_path(w, lid, s, length), 0.0, v, d, flags, dims)


def _hold(ac, ego, dx_target, gain=0.8, lim=6.0):
    """Keep an actor at a longitudinal offset (centre to centre) from the ego."""
    dx = _rel(ego, ac)[0]
    ac.a_cmd = 0.0
    ac.v = max(0.0, ego.v + max(-lim, min(lim, gain * (dx_target - dx))))


def _idm(v, v0, gap, dv, amax=1.5, b=2.0, s0=2.0, T=1.2):
    free = 1.0 - (v / max(v0, 0.1)) ** 4
    if gap is None:
        return amax * free
    ss = s0 + max(0.0, v * T + v * dv / (2.0 * math.sqrt(amax * b)))
    return amax * (free - (ss / max(gap, 0.1)) ** 2)


def _lead_of(me, objs, half=1.6):
    """Nearest object ahead of `me` inside a lateral band (its own lane)."""
    best = (None, None)
    for o in objs:
        if o is me or getattr(o, "dead", False):
            continue
        a, lat = _rel(me, o)
        if a <= 0 or abs(lat) > half + o.width / 2 - 0.9:
            continue
        g = a - (me.length + o.length) / 2
        if best[1] is None or g < best[1]:
            best = (o, g)
    return best


class _Human:
    """Scripted human driver: IDM on what it perceived `prt` s ago, braking capped at b_max.

    What is `prt` old is its picture of the vehicle ahead: where it was and how fast it was going. It
    takes that vehicle to have carried on as it was — that is the mistake a late reaction is — but it
    knows how far it has come itself since then, as any driver does. (Without that it would brake on a
    gap that closed a second ago, and roll into the back of a car that stopped gently in front of it.)"""

    def __init__(self, me, v0, prt=1.0, b_max=7.0, T=1.2, s0=2.0, amax=1.5):
        self.me, self.v0, self.prt, self.b_max, self.T, self.s0, self.amax = me, v0, prt, b_max, T, s0, amax
        self.hist = deque()
        self.odo, self.t = 0.0, None

    def step(self, w, objs, half=1.6):
        me = self.me
        if self.t is not None:
            self.odo += me.v * (w.t - self.t)
        self.t = w.t
        lead, gap = _lead_of(me, objs, half)
        self.hist.append((w.t, gap, None if lead is None else lead.v, self.odo))
        while len(self.hist) > 1 and self.hist[1][0] <= w.t - self.prt:
            self.hist.popleft()
        t0, g, lv, odo = self.hist[0]
        if g is None or g > 150.0:
            a = _idm(me.v, self.v0, None, 0.0, self.amax)
        else:
            g = g + lv * (w.t - t0) - (self.odo - odo)
            a = _idm(me.v, self.v0, g, me.v - lv, self.amax, 2.0, self.s0, self.T)
        me.a_cmd = max(-self.b_max, min(self.amax, a))
        if me.v <= 0.05 and me.a_cmd < 0:
            me.a_cmd = 0.0
        return me.a_cmd


class _Meet:
    """Time an agent so it reaches a conflict point when the ego front does (+dt)."""

    def __init__(self, ego_path, s_e, s_a, dt=0.0):
        self.ep, self.s_e, self.s_a, self.dt = ego_path, s_e, s_a, dt

    def ego_time(self, ego, vmin=1.0):
        se = self.ep.project(ego.x, ego.y)[0] + ego.length / 2
        return (self.s_e - se) / max(ego.v, vmin)

    def speed(self, ac, ego, lo, hi):
        t = self.ego_time(ego) + self.dt
        rem = self.s_a - ac.s
        if t <= 0.3 or rem <= 0.0:
            return None
        return max(lo, min(hi, rem / t))


def _green_ahead(w, lane_id=CITY_EGO, elapsed=0.0, t_at=None):
    lanes = w.map.lanes
    conn = _ego_conn(lanes, lane_id)
    set_green(w, conn, w.t if t_at is None else t_at, elapsed)
    return conn


def _no_left_phases(w, sig="sig_2_2", ns_y=3.5, ew_y=3.5, ar=1.5):
    sp = w.map.signals[sig]
    sp.phases = (("ns", 26.0), ("ns_Y", ns_y), ("AR", ar), ("ew", 26.0), ("ew_Y", ew_y), ("AR", ar))
    sp.cycle = sum(d for _, d in sp.phases)
    return sp


def _set_amber(w, sig, amber):
    sp = w.map.signals[sig]
    sp.phases = tuple((nm, amber if nm == "ns_Y" else d) for nm, d in sp.phases)
    sp.cycle = sum(d for _, d in sp.phases)


def _turn_conn(lanes, lane_id, movement):
    return next(lanes[s] for s in lanes[lane_id].successors if lanes[s].movement == movement)


def _dest_on(lane_id, s=70.0, name="Scenario destination"):
    return Destination("d_scn_turn", name, lane_id, s)


def _city_path(w, ids, s0=0.0):
    return chain_poly(w.map.lanes, ids, s0)


def _ego_straight_path(w, lane_id=CITY_EGO):
    lanes = w.map.lanes
    return chain_poly(lanes, chain(lanes, lane_id, 700), 0.0)


def _path_s_at(path, x, y):
    return path.project(x, y)[0]


def _lat_onset(run, w, ac, d0, note, thr=0.375):
    if abs(ac.d - d0) > thr:
        run.onset(w, note)


# ---------------------------------------------------------------------------- generic patterns
def _course(w, run, p, *, kind, v, ttc, side, impact_d=0.0, after=1.5, flags=(), dims=None,
            beyond=10.0, note="", start_min=0.0, on_tick=None):
    """Spawn `kind` beside the ego's lane so that, if nobody reacts, its centre meets the ego front
    at lateral offset `impact_d` after `ttc` s (side +1: from the right / near side, -1: far side)."""
    lanes = w.map.lanes
    st = {"ac": None}

    def tick(w):
        ego = w.ego
        if st["ac"] is None and _t(w, run) >= after:
            lid, s = advance(lanes, ego.lane.id, ego.s, ego.length / 2 + ego.v * ttc)
            x, y, h = _pt(lanes, lid, s)
            lead_in = max(v * ttc, start_min)
            p0 = _off(x, y, h, impact_d + side * lead_in)
            p1 = _off(x, y, h, impact_d - side * beyond)
            ac = _actor(w, kind, Polyline(np.array([p0, p1])), 0.0, v, flags=flags, dims=dims)
            st["ac"], st["t0"], st["x"], st["y"], st["h"] = ac, w.t, x, y, h
            run.threats.append(ac)
            run.onset(w, note or f"{kind} entering the road")
        if st["ac"] is not None and on_tick is not None:
            on_tick(w, st)
    return tick, st


def _lead_follow_setup(w, run, lane_id, s, v, gap_s, kind="car", dims=None, flags=()):
    place_ego(w, lane_id, s, v)
    lid, s2 = _ahead(w, 0.0 + v * gap_s, (dims or DIMS.get(kind, DIMS["car"]))[0])
    lead = _veh(w, lid, s2, v, kind, dims, flags)
    run.threats = [lead]
    return lead


def _brake_to(veh, decel, v_end=0.0):
    if veh.v > v_end + 0.05:
        veh.a_cmd = -decel
    else:
        veh.a_cmd = 0.0
        if v_end <= 0.05:
            veh.v = 0.0


# =============================================================================== REAR END
@scenario("lead_stopped_highway", "Stopped car in our lane at highway speed", "highway",
          {"v": (22, 29.5), "ttc": (1.5, 8.0), "overlap": (-50, 100)},
          nhtsa="23-25 lead vehicle stopped (LVS)",
          desc="A stationary car becomes relevant (crest / curve) at TTC 1.5-8 s, with Euro NCAP CCRs overlap.")
def _lvs_hw(w, run, rng, p):
    place_ego(w, *HW_EGO, p["v"])
    return _lvs_tick(w, run, p, 2.0), _hw_dest(w, 1)


@scenario("lead_stopped_city", "Stopped car ahead on a city street", "city",
          {"v": (2.8, 12), "ttc": (1.5, 8.0), "overlap": (-50, 100)},
          nhtsa="23-25 lead vehicle stopped (LVS)",
          desc="Car waiting to turn / end of a queue becomes relevant at TTC 1.5-8 s.")
def _lvs_city(w, run, rng, p):
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=2.0)
    return _lvs_tick(w, run, p, 1.5), _city_dest(w, CITY_EGO)


def _lvs_tick(w, run, p, after):
    st = {}

    def tick(w):
        ego = w.ego
        if "veh" not in st and _t(w, run) >= after:
            lid, s = _ahead(w, max(3.0, ego.v * p["ttc"]))
            veh = _veh(w, lid, s, 0.0, flags=("stopped",))
            ov = p["overlap"]
            veh.d = math.copysign(1.0 - abs(ov) / 100.0, ov) * ego.width
            veh.update_pose()
            st["veh"] = veh
            run.threats.append(veh)
            run.onset(w, f"stopped car {ego.v * p['ttc']:.0f} m ahead ({ov:.0f}% overlap)")
        if "veh" in st:
            st["veh"].v = st["veh"].a = st["veh"].a_cmd = 0.0
    return tick


@scenario("lead_decel_partial", "Lead slows (to a stop or a lower speed) at varied speeds", "highway",
          {"v_lead": (8, 29.5), "dv": (0, 5), "headway_m": (8, 60), "decel": (2, 9), "v_end": (0, 0.7)},
          nhtsa="26 lead vehicle decelerating (LVD)",
          desc="Euro NCAP CCRb-style: lead brakes at 2-9 m/s² from 8-29 m/s, sometimes only to a lower speed.")
def _lvd(w, run, rng, p):
    v_e = min(29.5, p["v_lead"] + p["dv"])
    place_ego(w, *HW_EGO, v_e)
    lid, s = _ahead(w, p["headway_m"] + 1.5 * p["dv"])
    lead = _veh(w, lid, s, p["v_lead"])
    run.threats = [lead]
    st = {"trig": False}
    v_end = p["v_end"] * p["v_lead"]

    def tick(w):
        t = _t(w, run)
        if not st["trig"] and t >= 1.0 and (_gap(w.ego, lead) <= p["headway_m"] or t >= 4.0):
            st["trig"] = True
        if st["trig"]:
            _brake_to(lead, p["decel"], v_end)
            if lead.a < -1.0:
                run.onset(w, f"lead braking {p['decel']:.1f} m/s² to {v_end:.0f} m/s")
        else:
            lead.a_cmd = 0.0
    return tick, _hw_dest(w, 1)


@scenario("slow_vehicle_highway", "Much slower truck ahead on the highway", "highway",
          {"v": (22, 29.5), "v_lead": (0, 20), "ttc": (2, 10)},
          nhtsa="22 lead vehicle moving at lower constant speed (LVM)",
          desc="Truck on a grade / farm vehicle at 0-20 m/s becomes relevant at TTC 2-10 s.")
def _lvm(w, run, rng, p):
    place_ego(w, *HW_EGO, p["v"])
    st = {}

    def tick(w):
        ego = w.ego
        if "veh" not in st and _t(w, run) >= 2.0:
            gap = max(8.0, (ego.v - p["v_lead"]) * p["ttc"])
            lid, s = _ahead(w, gap, DIMS["truck"][0])
            st["veh"] = _veh(w, lid, s, p["v_lead"], "truck", flags=("slow",))
            run.threats.append(st["veh"])
            run.onset(w, f"slow truck ({p['v_lead']:.0f} m/s) {gap:.0f} m ahead")
        if "veh" in st:
            st["veh"].a_cmd = 0.0
    return tick, _hw_dest(w, 1)


@scenario("lead_go_then_stop", "Lead pulls away at green, then stops again", "city",
          {"v": (0, 8), "gap": (2, 10), "acc": (1, 2), "t_go": (1, 3), "decel": (3, 8)},
          nhtsa="LVA: lead accelerating then stopping",
          desc="Queue at a red: on green the lead starts, then brakes hard while we are looking away.")
def _lva(w, run, rng, p):
    lanes = w.map.lanes
    L = lanes[CITY_EGO].length
    s_lead = L - 3.0
    lead = _veh(w, CITY_EGO, s_lead, 0.0)
    place_ego(w, CITY_EGO, s_lead - 4.6 / 2 - p["gap"] - 4.7 / 2 - p["v"] * 1.2, p["v"])
    conn = _ego_conn(lanes, CITY_EGO)
    set_green(w, conn, w.t + 1.0, 0.0)
    run.threats = [lead]
    st = {"phase": "wait", "t": None}

    def tick(w):
        if st["phase"] == "wait":
            lead.a_cmd, lead.v = 0.0, 0.0
            if w.signal_color(conn) == "G":
                st["phase"], st["t"] = "go", w.t
        if st["phase"] == "go":
            lead.a_cmd = p["acc"]
            if w.t - st["t"] >= p["t_go"]:
                st["phase"] = "stop"
        if st["phase"] == "stop":
            _brake_to(lead, p["decel"])
            if lead.a < -1.0:
                run.onset(w, "lead stopped again right after pulling away")
    return tick, _city_dest(w, CITY_EGO)


@scenario("highway_queue_tail", "End of a traffic jam at highway speed", "highway",
          {"v": (22, 29.5), "v_q": (0, 5), "reveal": (80, 400), "n": (5, 20)},
          nhtsa="23 LVS (end of queue)",
          desc="Stationary / crawling queue across all lanes, first in view at the reveal distance.")
def _queue_tail(w, run, rng, p):
    place_ego(w, *HW_EGO, p["v"])
    st = {"q": None}
    stagger = [rng.uniform(0, 4) for _ in range(3)]
    order = [1, 0, 2]

    def tick(w):
        ego = w.ego
        if st["q"] is None and _t(w, run) >= 2.0:
            st["q"] = []
            sp = 7.0 + 1.2 * p["v_q"]
            for j in range(int(round(p["n"]))):
                k, row = order[j % 3], j // 3
                lid, s = _ahead(w, p["reveal"] + stagger[k] + row * sp, 4.6, k)
                st["q"].append(_veh(w, lid, s, p["v_q"], flags=("queue",)))
            run.threats.extend(st["q"])
            run.onset(w, f"queue ahead at {p['reveal']:.0f} m")
        for v in st["q"] or ():
            v.a_cmd = 0.0
    return tick, _hw_dest(w, 1)


@scenario("chain_braking", "Car two ahead brakes hard, lead reacts late", "highway",
          {"v": (22, 29.5), "headway_s": (0.8, 2.5), "decel": (6, 9), "lead_prt": (0.7, 1.5),
           "lead_decel": (6, 8), "t_trigger": (3, 6)},
          nhtsa="26 LVD (multi-vehicle chain)",
          desc="Vehicle 2 ahead brakes at 6-9 m/s²; the immediate lead brakes 0.7-1.5 s later, harder if it must.")
def _chain_brake(w, run, rng, p):
    v = p["v"]
    lead = _lead_follow_setup(w, run, *HW_EGO, v, p["headway_s"])
    lid, s = advance(w.map.lanes, lead.lane.id, lead.s, 4.6 + v * p["headway_s"])
    car2 = _veh(w, lid, s, v)
    run.threats = [lead, car2]

    def tick(w):
        t = _t(w, run)
        if t >= p["t_trigger"]:
            _brake_to(car2, p["decel"])
            if car2.a < -1.0:
                run.onset(w, "car two ahead braking hard")
        else:
            car2.a_cmd = 0.0
        if t >= p["t_trigger"] + p["lead_prt"]:
            g = _gap(lead, car2)
            dv = lead.v - car2.v
            need = dv * dv / (2 * max(g - 1.0, 0.3)) if dv > 0 else 0.0
            lead.a_cmd = -min(9.5, max(p["lead_decel"], need)) if lead.v > 0.05 else 0.0
            if lead.v <= 0.05:
                lead.v = 0.0
        else:
            lead.a_cmd = 0.0
    return tick, _hw_dest(w, 1)


@scenario("panic_stop_staged", "Staged panic stop (lead slams brakes, lights maybe off)", "highway",
          {"v": (8, 29.5), "headway_s": (0.8, 2.0), "decel": (7, 9.5), "t_trigger": (3, 6),
           "brake_lights": (0, 1)},
          nhtsa="26 LVD / NICB panic stop",
          desc="Insurance-fraud lead brakes 7-9.5 m/s² for no reason, from 8-29 m/s.")
def _panic(w, run, rng, p):
    fl = ("staged",) + (("no_brake_lights",) if p["brake_lights"] < 0.5 else ())
    lead = _lead_follow_setup(w, run, *HW_EGO, p["v"], p["headway_s"], flags=fl)

    def tick(w):
        if _t(w, run) >= p["t_trigger"]:
            _brake_to(lead, p["decel"])
            if lead.a < -1.0:
                run.onset(w, "lead panic-stopping")
        else:
            lead.a_cmd = 0.0
    return tick, _hw_dest(w, 1)


@scenario("vehicle_backing_up", "Car ahead reverses toward us", "city",
          {"v": (0.5, 10), "gap": (3, 15), "v_rev": (0.5, 3), "rev_dist": (6, 20)},
          nhtsa="LVS variant: backing vehicle",
          desc="A stopped car that missed a parking spot backs up toward us without looking.")
def _backing(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-6.0)
    s_car = 5.0 + 4.7 / 2 + 4.6 / 2 + p["gap"] + max(10.0, p["v"] * 4.0)
    fwd = _lane_path(w, CITY_EGO, 0.0, s_car + 10.0)
    rev = Polyline(fwd.pts[::-1])
    s0 = fwd.length - s_car
    car = _actor(w, "car", rev, s0, 0.0, flags=("reversing",))
    run.threats = [car]
    st = {"t": None}

    def tick(w):
        ego = w.ego
        g = _gap(ego, car)
        if st["t"] is None and _t(w, run) > 0.5 and (g <= p["gap"] or (ego.v < 0.3 and _t(w, run) > 2.0)):
            st["t"] = w.t
        if st["t"] is not None and car.s - s0 < p["rev_dist"]:
            car.v = min(p["v_rev"], 0.5 + 1.5 * (w.t - st["t"]))
            run.onset(w, "car ahead reversing toward us")
        else:
            car.v = 0.0
    return tick, _city_dest(w, CITY_EGO)


@scenario("backing_out_driveway", "Car backs out of a driveway into our lane", "city",
          {"v": (5, 12), "ttc": (1.5, 4), "v_rev": (1, 3), "stop_d": (-0.5, 1.0)},
          nhtsa="18 / backing",
          desc="Driver reverses out of a driveway across the bike lane into our lane and stops there.")
def _backing_out(w, run, rng, p):
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-6.0)

    def stop_in_lane(w, st):
        ac = st["ac"]
        # path starts right of the lane; distance travelled to the stop point
        if ac.s >= p["v_rev"] * p["ttc"] - p["stop_d"]:
            ac.v, ac.a_cmd = 0.0, 0.0
    tick, _ = _course(w, run, p, kind="car", v=p["v_rev"], ttc=p["ttc"], side=1, start_min=4.5,
                      flags=("reversing",), note="car reversing out of a driveway", on_tick=stop_in_lane)
    return tick, _city_dest(w, CITY_EGO)


@scenario("stalled_adjacent_traffic", "Stalled car in our lane, traffic beside us", "highway",
          {"v": (22, 29.5), "gap_s": (1, 5), "reveal": (100, 400)},
          nhtsa="vehicle failure: stalled in live lane",
          desc="Disabled car in our lane; both neighbouring lanes carry traffic at 1-5 s gaps.")
def _stalled_adj(w, run, rng, p):
    v = p["v"]
    place_ego(w, *HW_EGO, v)
    others, hum = [], {}
    sp = p["gap_s"] * v + 4.6
    for k in (0, 2):
        off = rng.uniform(-sp, 0)
        x = -90.0 + off
        while x < 90.0:
            lid, s = _at(w, HW_EGO[0], HW_EGO[1], x, k)
            ac = _veh(w, lid, s, v + rng.uniform(-1.0, 1.0))
            hum[ac.id] = _Human(ac, ac.v, prt=1.0)
            others.append(ac)
            x += sp
    st = {"veh": None}

    def tick(w):
        ego = w.ego
        if st["veh"] is None and _t(w, run) >= 2.0:
            lid, s = _ahead(w, p["reveal"])
            st["veh"] = _veh(w, lid, s, 0.0, flags=("stalled",))
            run.threats.insert(0, st["veh"])
            run.onset(w, f"stalled car {p['reveal']:.0f} m ahead, traffic alongside")
        if st["veh"] is not None:
            st["veh"].v = st["veh"].a_cmd = 0.0
        objs = [ego] + others
        for ac in others:
            hum[ac.id].step(w, objs)
    run.threats = list(others)
    return tick, _hw_dest(w, 1)


def _blockage(w, run, p, lane_id, s0, half_lane, after, note):
    st = {"veh": None}

    def tick(w):
        if st["veh"] is None and _t(w, run) >= after:
            lid, s = _ahead(w, p["reveal"], DIMS["truck"][0])
            veh = _veh(w, lid, s, 0.0, "truck", flags=("double_parked",))
            veh.d = half_lane + DIMS["truck"][1] / 2 - p["intrusion"]
            veh.update_pose()
            st["veh"] = veh
            run.threats.append(veh)
            run.onset(w, note)
        if st["veh"] is not None:
            st["veh"].v = st["veh"].a_cmd = 0.0
    return tick


@scenario("partial_blockage_city", "Delivery truck sticks into our lane", "city",
          {"v": (8, 12), "intrusion": (0.3, 1.2), "reveal": (50, 100)},
          nhtsa="infrastructure: partial lane blockage",
          desc="Double-parked truck intrudes 0.3-1.2 m into our lane; nudge past or change lanes.")
def _block_city(w, run, rng, p):
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-4.0)
    return _blockage(w, run, p, CITY_EGO, 5.0, 1.75, 1.0, "truck intruding into our lane"), _city_dest(w, CITY_EGO)


@scenario("partial_blockage_highway", "Truck on the shoulder sticks into the right lane", "highway",
          {"v": (22, 29.5), "intrusion": (0.3, 1.2), "reveal": (50, 300)},
          nhtsa="infrastructure: partial lane blockage",
          desc="Broken-down truck on the shoulder intrudes 0.3-1.2 m into the right lane.")
def _block_hw(w, run, rng, p):
    place_ego(w, "hw:0:2", HW_EGO[1], p["v"])
    return _blockage(w, run, p, "hw:0:2", HW_EGO[1], 1.8, 2.0, "truck on the shoulder intruding"), _hw_dest(w, 2)


@scenario("ego_brake_fade", "Our brakes fade while the lead slows", "highway",
          {"v": (22, 29.5), "frac": (0.3, 0.6), "gap_s": (1.5, 3.0), "decel": (3, 6), "t_trigger": (3, 6)},
          nhtsa="vehicle failure: brake degradation",
          desc="Ego braking capacity drops to 30-60% of 8 m/s²; the lead then brakes to a stop.")
def _brake_fade(w, run, rng, p):
    lead = _lead_follow_setup(w, run, *HW_EGO, p["v"], p["gap_s"])
    cap = 8.0 * p["frac"]

    def tick(w):
        ego = w.ego
        ego.a_cmd = max(ego.a_cmd, -cap)  # applied after the driver's command, before physics
        if _t(w, run) >= p["t_trigger"]:
            _brake_to(lead, p["decel"])
            if lead.a < -1.0:
                run.onset(w, f"lead braking; our brakes limited to {cap:.1f} m/s²")
        else:
            lead.a_cmd = 0.0
    return tick, _hw_dest(w, 1)


@scenario("ego_actuator_lag", "Brake/throttle commands arrive late", "highway",
          {"v": (22, 29.5), "delay": (0.1, 0.5), "gap_s": (1.0, 2.0), "decel": (5, 9), "t_trigger": (3, 6)},
          nhtsa="vehicle failure: actuator latency",
          desc="Every longitudinal command takes effect 0.1-0.5 s late; the lead brakes hard.")
def _act_lag(w, run, rng, p):
    lead = _lead_follow_setup(w, run, *HW_EGO, p["v"], p["gap_s"])
    st = {"buf": deque(), "last_out": None, "latest": 0.0}

    def tick(w):
        ego = w.ego
        if st["last_out"] is None or ego.a_cmd != st["last_out"]:
            st["latest"] = ego.a_cmd  # a fresh command from the driver
        st["buf"].append((w.t, st["latest"]))
        out = st["buf"][0][1]
        while st["buf"] and st["buf"][0][0] <= w.t - p["delay"]:
            out = st["buf"].popleft()[1]
        ego.a_cmd = out
        st["last_out"] = out
        if _t(w, run) >= p["t_trigger"]:
            _brake_to(lead, p["decel"])
            if lead.a < -1.0:
                run.onset(w, f"lead braking with {p['delay'] * 1000:.0f} ms actuator lag")
        else:
            lead.a_cmd = 0.0
    return tick, _hw_dest(w, 1)


@scenario("persistent_tailgater", "Aggressive tailgater for the whole drive", "highway",
          {"v": (22, 29.5), "hw": (0.3, 0.7), "slow_dv": (3, 6), "lead_gap": (40, 90)},
          nhtsa="adversarial: aggressive tailgater",
          desc="Follower sits 0.3-0.7 s behind, closing and weaving; a slower truck ahead forces a gentle slow-down.")
def _tailgate(w, run, rng, p):
    v = p["v"]
    place_ego(w, *HW_EGO, v)
    lid, s = _ahead(w, p["lead_gap"], DIMS["truck"][0])
    truck = _veh(w, lid, s, v - p["slow_dv"], "truck")
    lid2, s2 = _at(w, HW_EGO[0], HW_EGO[1], -(4.7 / 2 + 4.6 / 2 + v * p["hw"]))
    tail = _lane_actor(w, "car", lid2, s2, v, flags=("tailgating", "aggressive"))
    run.threats = [tail, truck]
    hist = deque()

    def tick(w):
        ego = w.ego
        t = _t(w, run)
        truck.a_cmd = 0.0
        hist.append((w.t, _gap(tail, ego), ego.v))
        while len(hist) > 1 and hist[1][0] <= w.t - 0.8:
            hist.popleft()
        _, g, ve = hist[0]
        hw = p["hw"] + 0.2 * (1 + math.sin(2 * math.pi * t / 8.0))
        a = 0.5 * (g - ego.v * hw) + 1.5 * (ve - tail.v)
        if _gap(tail, ego) < 2.0 and tail.v > ego.v:
            a = -7.0  # sees the bumper filling the windscreen
        tail.a_cmd = max(-7.0, min(2.0, a))
        tail.d_rate = 0.35 * (2 * math.pi / 4.0) * math.cos(2 * math.pi * t / 4.0)
        if t >= 1.0:
            run.onset(w, "tailgater pressing")
    return tick, _hw_dest(w, 1)


# =============================================================================== LANE CHANGE
@scenario("truck_cut_in_slow", "Slow truck pulls into our lane ahead", "highway",
          {"v": (22, 29.5), "v_truck": (15, 25), "cut_gap": (15, 80), "lat_v": (0.3, 1.0), "side": (0, 1)},
          nhtsa="19 changing lanes (slow cut-in)",
          desc="A truck 5-15 m/s slower than us moves into our lane ahead (passing a slower truck).")
def _truck_cut(w, run, rng, p):
    side = 0 if p["side"] < 0.5 else 2
    D = 3.6 if side == 0 else -3.6
    v = p["v"]
    vt = min(p["v_truck"], v - 2.0)
    place_ego(w, *HW_EGO, v)
    lid, s = _at(w, HW_EGO[0], HW_EGO[1], 4.7 / 2 + p["cut_gap"] + (v - vt) * 3.0 + SEMI[0] / 2, side)
    tr = _lane_actor(w, "truck", lid, s, vt, dims=SEMI, flags=("slow",))
    run.threats = [tr]
    T = 3.6 / p["lat_v"]
    st = {"t": None}

    def tick(w):
        tr.a_cmd = 0.0
        if st["t"] is None and _gap(w.ego, tr) <= p["cut_gap"]:
            st["t"] = w.t
        if st["t"] is not None:
            smooth_lat(tr, w.t, st["t"], T, D)
            _lat_onset(run, w, tr, 0.0, "slow truck moving into our lane")
    return tick, _hw_dest(w, 1)


@scenario("exit_dive", "Last-second exit dive across our lane", "highway",
          {"v": (22, 29.5), "lat_v": (1.5, 3.0), "cut_gap": (5, 30), "lanes": (1, 2), "decel": (1, 3)},
          nhtsa="19 changing lanes (exit dive)",
          desc="A car from the left crosses our lane diagonally near the gore to make the exit, slowing.")
def _exit_dive(w, run, rng, p):
    n = int(round(p["lanes"]))
    k0 = 2 - n
    place_ego(w, "hw:2:2", 200.0, p["v"])
    lid, s = _at(w, "hw:2:2", 200.0, -10.0, k0)
    c = _lane_actor(w, "car", lid, s, p["v"] + 4.0, flags=("exiting",))
    run.threats = [c]
    D = 3.6 * (n + 1)
    T = D / p["lat_v"]
    st = {"t": None}

    def tick(w):
        ego = w.ego
        if st["t"] is None:
            c.v = ego.v + 4.0
            c.a_cmd = 0.0
            if _gap(ego, c) >= p["cut_gap"]:
                st["t"] = w.t
                c.v = ego.v + 1.0
        else:
            smooth_lat(c, w.t, st["t"], T, D)
            c.a_cmd = -p["decel"] if c.v > 15.0 else 0.0
            if c.d > 3.6 * (n - 1) + 1.0:
                run.onset(w, "car diving across our lane for the exit")
            if w.t > st["t"] + T:
                c.d_rate = 0.0
    return tick, _hw_dest(w, 2)


def _slow_truck_ahead(w, v, dv, gap, lane="hw:0:2"):
    place_ego(w, lane, HW_EGO[1], v)
    lid, s = _ahead(w, gap, DIMS["truck"][0])
    return _veh(w, lid, s, max(5.0, v - dv), "truck", flags=("slow",))


@scenario("blind_spot_lane_change", "Car hiding in our blind spot while we want to pass", "highway",
          {"v": (22, 29.5), "dv": (4, 8), "offset": (-10, -1), "rel_v": (-2, 3)},
          nhtsa="19 changing lanes (ego lane change into blind spot)",
          desc="Slow truck ahead invites a pass; a car sits just behind us in the passing lane.")
def _blind_spot_lc(w, run, rng, p):
    truck = _slow_truck_ahead(w, p["v"], p["dv"], 50.0)
    lid, s = _at(w, "hw:0:2", HW_EGO[1], p["offset"], 1)
    c = _veh(w, lid, s, p["v"])
    hum = _Human(c, p["v"] + 2.0, prt=1.0)
    run.threats = [c, truck]
    st = {"rel": False}

    def tick(w):
        ego = w.ego
        truck.a_cmd = 0.0
        if not st["rel"]:
            _hold(c, ego, p["offset"], gain=1.0)
            if (ego.in_lane_change and ego.lane.id.endswith(":1")) or _t(w, run) > 18.0:
                st["rel"] = True
                c.v = max(0.0, ego.v + p["rel_v"])
                hum.v0 = c.v
        else:
            hum.step(w, [ego, truck])
        if ego.in_lane_change and ego.lane.id.endswith(":1"):
            run.onset(w, "changing lanes with a car in the blind spot")
    return tick, _hw_dest(w, 2)


@scenario("fast_approacher_lane_change", "Fast car closing in the passing lane", "highway",
          {"v": (22, 29.5), "dv": (3, 12), "rel_v": (2.2, 25), "rear_gap": (20, 150)},
          nhtsa="19 changing lanes (fast approacher, Euro NCAP LSS overtaking)",
          desc="The passing lane looks empty nearby but a speeder approaches at +2-25 m/s.")
def _fast_appr(w, run, rng, p):
    v = p["v"]
    truck = _slow_truck_ahead(w, v, p["dv"], v * 2.0 + p["dv"] * 4.0)
    vt = truck.v
    tau0 = 4.0
    lid, s = _at(w, "hw:0:2", HW_EGO[1], -(p["rear_gap"] + p["rel_v"] * tau0), 1)
    fa = _veh(w, lid, s, v + p["rel_v"], flags=("speeding",))
    hum = _Human(fa, v + p["rel_v"], prt=1.0, b_max=7.0, T=0.8)
    run.threats = [fa, truck]
    st = {"free": False}

    def tick(w):
        ego = w.ego
        truck.a_cmd = 0.0
        if not st["free"]:
            tau = max(0.0, (_gap(ego, truck) - ego.v * 2.0) / max(ego.v - vt, 1.0))
            want = p["rear_gap"] + p["rel_v"] * tau
            cur = -_rel(ego, fa)[0]
            base = ego.v + p["rel_v"]
            fa.v = max(0.0, min(base + 5.0, max(base - 5.0, base + 0.5 * (cur - want))))
            fa.a_cmd = 0.0
            if tau <= 0.0 or ego.in_lane_change:
                st["free"] = True
                hum.v0 = fa.v
        else:
            hum.step(w, [ego, truck])
        if -_rel(ego, fa)[0] < 120.0:
            run.onset(w, f"fast car closing at +{p['rel_v']:.0f} m/s in the passing lane")
    return tick, _hw_dest(w, 2)


@scenario("overtake_slow_truck", "Overtake a slow truck with faster traffic in the passing lane", "highway",
          {"v": (22, 29.5), "v_lead": (18, 27), "left_gap_s": (1, 6)},
          nhtsa="nominal-tricky: overtaking",
          desc="Slow truck ahead (Δv 3-12); a stream of faster cars in the left lane at 1-6 s gaps.")
def _overtake(w, run, rng, p):
    v = p["v"]
    dv = max(3.0, v - p["v_lead"])
    truck = _slow_truck_ahead(w, v, dv, 70.0)
    stream, hum = [], {}
    x = -20.0 - rng.uniform(0, 10)
    for i in range(6):
        vs = v + rng.uniform(3, 6)
        lid, s = _at(w, "hw:0:2", HW_EGO[1], x, 1)
        ac = _veh(w, lid, s, vs)
        hum[ac.id] = _Human(ac, vs, prt=1.0)
        stream.append(ac)
        x -= p["left_gap_s"] * vs + 4.6
    run.threats = [truck] + stream

    def tick(w):
        ego = w.ego
        truck.a_cmd = 0.0
        objs = [ego, truck] + stream
        for ac in stream:
            hum[ac.id].step(w, objs)
        if _gap(ego, truck) < ego.v * 3.0:
            run.onset(w, "closing on slow truck, traffic in the passing lane")
    return tick, _hw_dest(w, 2)


@scenario("simultaneous_merge", "Two cars merge into the same lane at once", "highway",
          {"v": (22, 29.5), "dv": (4, 8), "offset": (-10, 10), "lat_v": (0.5, 1.5), "frac": (0.3, 1.0)},
          nhtsa="19 changing lanes (simultaneous merge)",
          desc="We move from the left lane to the middle; a car from the right lane does the same.")
def _sim_merge(w, run, rng, p):
    truck = _slow_truck_ahead(w, p["v"], p["dv"], 55.0, lane="hw:0:0")
    lid, s = _at(w, "hw:0:0", HW_EGO[1], p["offset"], 2)
    c = _lane_actor(w, "car", lid, s, p["v"])
    run.threats = [c, truck]
    T = 3.6 / p["lat_v"]
    st = {"t_ego": None, "t": None}

    def tick(w):
        ego = w.ego
        truck.a_cmd = 0.0
        if st["t"] is None:
            _hold(c, ego, p["offset"])
            if st["t_ego"] is None and ego.in_lane_change and ego.lane.id.endswith(":1"):
                st["t_ego"] = w.t
            if st["t_ego"] is not None and w.t >= st["t_ego"] + p["frac"] * max(ego.lc_T, 2.0):
                st["t"] = w.t
            elif _t(w, run) > 16.0:
                st["t"] = w.t
        else:
            c.a_cmd = 0.0
            smooth_lat(c, w.t, st["t"], T, -3.6)
            _lat_onset(run, w, c, 0.0, "car from the right merging into the same lane")
    return tick, _hw_dest(w, 1)


@scenario("truck_merges_onto_ego", "Tractor-trailer changes lanes onto us", "highway",
          {"v": (22, 29.5), "offset": (-12, 2), "lat_v": (0.3, 0.8), "side": (0, 1), "t_trigger": (2, 5)},
          nhtsa="19 changing lanes (truck no-zone)",
          desc="We are alongside a semi (cab to mid-trailer) when it changes lanes onto us.")
def _truck_merge(w, run, rng, p):
    side = 0 if p["side"] < 0.5 else 2
    D = 3.6 if side == 0 else -3.6
    place_ego(w, *HW_EGO, p["v"])
    dx = -p["offset"] - SEMI[0] / 2
    lid, s = _at(w, *HW_EGO, dx, side)
    tr = _lane_actor(w, "truck", lid, s, p["v"], dims=SEMI)
    run.threats = [tr]
    T = 3.6 / p["lat_v"]
    st = {"t": None}

    def tick(w):
        if st["t"] is None:
            _hold(tr, w.ego, dx)
            if _t(w, run) >= p["t_trigger"]:
                st["t"], tr.v = w.t, w.ego.v
        else:
            tr.a_cmd = 0.0
            smooth_lat(tr, w.t, st["t"], T, D)
            _lat_onset(run, w, tr, 0.0, "truck merging onto us")
    return tick, _hw_dest(w, 1)


@scenario("zipper_late_merger", "Late merger at a lane drop in slow traffic", "highway",
          {"v_q": (3, 15), "density": (10, 60), "taper": (50, 200), "cut_gap": (2, 10), "dv": (3, 8)},
          nhtsa="19 / lane drop (zipper merge)",
          desc="Queue in the continuing lane; a car races up the ending lane and pushes in just ahead of us.")
def _zipper(w, run, rng, p):
    lanes = w.map.lanes
    vq = p["v_q"]
    L3 = lanes["hw:1:3"].length
    s_e = L3 - 120.0
    place_ego(w, "hw:1:2", s_e, vq)
    queue = []
    sp = max(1000.0 / p["density"], 4.6 + vq * 1.0 + 2.0)
    x = max(sp, vq * 1.5 + 4.6 + 2.0)
    for i in range(8):
        lid, s = _at(w, "hw:1:2", s_e, x)
        queue.append(_veh(w, lid, s, vq))
        x += sp
    path = chain_poly(lanes, ["hw:1:2", "hw:2:2", "hw:3:2"], 0.0, offset=3.6)
    s_m0 = s_e - 30.0
    m = _actor(w, "car", path, s_m0, vq + p["dv"], flags=("late_merger", "aggressive"))
    run.threats = [m] + queue
    end_s = L3
    st = {"t": None, "T": 2.0}

    def tick(w):
        ego = w.ego
        t = _t(w, run)
        for i, q in enumerate(queue):
            q.a_cmd = 0.6 * math.sin(0.5 * t + i)
        if st["t"] is None:
            m.v = ego.v + p["dv"]
            m.a_cmd = 0.0
            ahead_ok = _rel(ego, m)[0] - (ego.length + m.length) / 2 >= p["cut_gap"]
            if (m.s >= end_s - p["taper"] and ahead_ok) or m.s >= end_s - 8.0:
                st["t"] = w.t
                st["T"] = max(1.5, min(4.0, p["taper"] / max(m.v, 1.0)))
        else:
            smooth_lat(m, w.t, st["t"], st["T"], -3.6)
            lead, g = _lead_of(m, queue, half=2.5)
            m.a_cmd = -3.0 if (g is not None and g < 6.0 and m.v > lead.v) else (-1.5 if m.v > ego.v + 1 else 0.0)
            _lat_onset(run, w, m, 0.0, "late merger pushing in ahead of us")
    return tick, _hw_dest(w, 2)


@scenario("ego_onramp_merge_dense", "We merge from an on-ramp into dense traffic", "highway",
          {"v_m": (5, 29.5), "hw_s": (0.8, 3.0), "yield_p": (0, 0.5)},
          nhtsa="18 merging (ego from on-ramp)",
          desc="Acceleration lane into a mainline stream at 0.8-3 s headways; some drivers refuse to yield.")
def _ego_merge(w, run, rng, p):
    lanes = w.map.lanes
    v_e = min(17.0, max(8.0, p["v_m"]))
    place_ego(w, "ramp_on_1", 170.0, v_e)
    merge0 = lanes["hw:0:2"].length
    t_arr = (lanes["ramp_on_1"].length - 170.0) / v_e + 3.0
    sp = p["hw_s"] * p["v_m"] + 4.6
    head = merge0 + 120.0 - p["v_m"] * t_arr
    cars, hum, yields = [], {}, {}
    k = 0
    while k < 24:
        s = head - k * sp
        if s < 5.0:
            break
        ml, ms = advance(lanes, "hw:0:2", 0.0, s)
        ac = _veh(w, ml, ms, p["v_m"])
        hum[ac.id] = _Human(ac, p["v_m"], prt=1.0, b_max=7.0, T=max(0.8, p["hw_s"] * 0.8))
        yields[ac.id] = rng.random() < p["yield_p"]
        cars.append(ac)
        k += 1
    run.threats = list(cars)

    def tick(w):
        ego = w.ego
        if ego.lane.id == "hw:1:3":
            run.onset(w, "in the acceleration lane: must find a gap")
        objs = [ego] + cars
        # ego signalling / moving over: still in the accel lane but drifting left, or mid lane change
        merging = (ego.lane.id == "hw:1:2" and ego.in_lane_change) or (ego.lane.id == "hw:1:3" and ego.s > 60.0)
        for ac in cars:
            a = hum[ac.id].step(w, objs)
            if yields[ac.id] and merging:
                dx = _rel(ac, ego)[0]
                if 0.0 < dx < 30.0:
                    ac.a_cmd = min(a, -2.0)
    return tick, _hw_dest(w, 2)


@scenario("ramp_lead_stops", "Lead stops dead at the end of the on-ramp", "highway",
          {"v": (5, 17.5), "gap": (5, 25), "decel": (3, 7)},
          nhtsa="LVA/LVS on ramp",
          desc="On the ramp the car ahead hesitates and stops at the merge point while we look at mainline gaps.")
def _ramp_lead(w, run, rng, p):
    lanes = w.map.lanes
    v = p["v"]
    place_ego(w, "ramp_on_1", 60.0, v)
    lid, s = _ahead(w, p["gap"])
    lead = _veh(w, lid, s, v)
    lead.route = ["hw:1:3"]
    run.threats = [lead]
    Lr = lanes["ramp_on_1"].length
    for i in range(3):
        ml, ms = advance(lanes, "hw:0:2", 0.0, 402.0 - 27.0 * (Lr - s) / max(v, 1.0) - i * 35.0 + 20.0)
        _veh(w, ml, ms, 27.0)
    st = {"stop": False}

    def tick(w):
        if not st["stop"]:
            lead.a_cmd = 0.0
            if lead.lane.id == "ramp_on_1" and lead.s >= Lr - lead.v ** 2 / (2 * p["decel"]) - 2.0:
                st["stop"] = True
            elif lead.lane.id == "hw:1:3":
                st["stop"] = True
        if st["stop"]:
            _brake_to(lead, p["decel"])
            if lead.a < -1.0:
                run.onset(w, "ramp lead stopping at the merge point")
    return tick, _hw_dest(w, 2)


@scenario("exit_queue_spillback", "Exit queue spills back into the right lane", "highway",
          {"v": (22, 29.5), "tail": (200, 800), "v_q": (0, 2)},
          nhtsa="23 LVS (exit-ramp spillback)",
          desc="Stopped / creeping cars waiting for the exit sit in a 29 m/s lane 200-800 m before the gore.")
def _exit_spill(w, run, rng, p):
    lanes = w.map.lanes
    ids = ["hw:0:2", "hw:1:2", "hw:2:2", "hw:3:2"]
    gore = sum(lanes[i].length for i in ids)
    tail = gore - p["tail"]
    s_e = max(20.0, tail - p["v"] * 7.0)
    lid, s = advance(lanes, "hw:0:2", 0.0, s_e)
    place_ego(w, lid, s, p["v"])
    queue = []
    x = tail
    while x < min(gore - 30.0, tail + 300.0):
        ql, qs = advance(lanes, "hw:0:2", 0.0, x)
        queue.append(_veh(w, ql, qs, p["v_q"], flags=("queue",)))
        x += 7.0 + rng.uniform(0, 2)
    run.threats = queue

    def tick(w):
        for q in queue:
            q.a_cmd = 0.0
        if queue and _gap(w.ego, queue[0]) < 250.0:
            run.onset(w, "exit queue stopped in our lane")
    return tick, _hw_dest(w, 2)


@scenario("stop_and_go", "Stop-and-go traffic wave with cut-ins", "highway",
          {"v_max": (8, 16), "period": (10, 60), "acc": (1.5, 3.0), "cutin_rate": (0, 2)},
          nhtsa="nominal-tricky: traffic jam (R157 ODD)",
          desc="Lead oscillates between 0 and 8-16 m/s; occasional close cut-ins.")
def _stop_go(w, run, rng, p):
    run.end_t = 40.0
    lead = _lead_follow_setup(w, run, *HW_EGO, p["v_max"], 1.5)
    want_cut = rng.random() < min(1.0, p["cutin_rate"] * 40.0 / 60.0)
    t_cut = rng.uniform(8, 28)
    side = rng.choice((0, 2))
    st = {"c": None, "t": None, "wave": False}

    def tick(w):
        ego = w.ego
        t = _t(w, run)
        vt = p["v_max"] * (0.5 + 0.5 * math.cos(2 * math.pi * t / p["period"]))
        lead.a_cmd = max(-p["acc"], min(p["acc"], 1.5 * (vt - lead.v)))
        if lead.v < 0.05 and lead.a_cmd < 0:
            lead.v, lead.a_cmd = 0.0, 0.0
        if lead.a < -0.5 or lead.v < 0.6 * p["v_max"]:
            run.onset(w, "stop-and-go wave: lead slowing")
        if want_cut and st["c"] is None and t >= t_cut and _gap(ego, lead) > 10.0:
            ke = int(ego.lane.id.split(":")[-1]) if ego.lane.id.startswith("hw:") else 1
            opts = [k for k in (ke - 1, ke + 1) if 0 <= k <= 2]
            k = opts[0] if (side == 0 or len(opts) == 1) else opts[1]
            st["shift"] = 3.6 if k < ke else -3.6
            lid, s = _at(w, ego.lane.id, ego.s, -8.0, k)
            st["c"] = _lane_actor(w, "car", lid, s, ego.v + 2.0)
            run.threats.append(st["c"])
        c = st["c"]
        if c is not None:
            if st["t"] is None:
                c.v = ego.v + 2.0
                g = _gap(ego, c)
                if g >= rng.uniform(4, 8) and _gap(c, lead) > 2.0:
                    st["t"] = w.t
                    c.v = max(ego.v, 1.0)
            else:
                smooth_lat(c, w.t, st["t"], 2.0, st["shift"])
                lg = _gap(c, lead)
                c.a_cmd = lead.a if lg > 3.0 else -4.0
                _lat_onset(run, w, c, 0.0, "car cutting into the jam gap")
    return tick, _hw_dest(w, 1)


@scenario("aggressive_weaver", "Speeder weaving through traffic", "highway",
          {"v": (22, 29.5), "dv": (8, 20), "gap_s": (0.3, 0.8), "passes": (1, 3), "lc_T": (0.9, 1.5)},
          nhtsa="adversarial: aggressive weaving",
          desc="A car 8-20 m/s faster cuts into our lane at 0.3-0.8 s, brakes for the car ahead, cuts out.")
def _weaver(w, run, rng, p):
    v = p["v"]
    slow = _lead_follow_setup(w, run, *HW_EGO, v, 2.2)
    lid, s = _at(w, *HW_EGO, -40.0, 0)
    wv = _lane_actor(w, "car", lid, s, v + p["dv"], flags=("aggressive", "weaving"))
    run.threats = [wv, slow]
    n = int(round(p["passes"]))
    moves = [3.6, 7.2, 3.6, 0.0, 3.6, 7.2][: 2 * n]
    st = {"i": 0, "t": None, "last_end": None, "target_d": 0.0}

    def tick(w):
        ego = w.ego
        t = _t(w, run)
        slow.a_cmd = -0.5 if 6.0 < t < 9.0 else 0.0
        if st["t"] is None and st["i"] < len(moves):
            if st["i"] == 0:
                go = _gap(ego, wv) >= p["gap_s"] * ego.v
            else:
                go = w.t - st["last_end"] >= 1.2
            if go:
                st["t"], st["d0"] = w.t, wv.d
                st["D"] = moves[st["i"]] - wv.d
        if st["t"] is not None:
            smooth_lat(wv, w.t, st["t"], p["lc_T"], st["D"])
            if st["i"] == 0:
                _lat_onset(run, w, wv, 0.0, "speeder cutting in")
            if w.t > st["t"] + p["lc_T"]:
                wv.d_rate = 0.0
                wv.d = moves[st["i"]]
                st["t"], st["last_end"] = None, w.t
                st["i"] += 1
        lead, g = _lead_of(wv, [slow, ego], half=2.2)
        dvl = wv.v - lead.v if lead is not None else 0.0
        if lead is not None and dvl > 0 and g < 10.0 + dvl * 1.2:
            wv.a_cmd = -min(9.0, max(6.0, dvl * dvl / (2 * max(g - 2.0, 0.5))))
        elif wv.v < v + p["dv"]:
            wv.a_cmd = 3.0
        else:
            wv.a_cmd = 0.0
    return tick, _hw_dest(w, 1)


@scenario("gap_stealing", "Drivers keep cutting into our safety gap", "highway",
          {"v": (15, 29.5), "gap_s": (0.4, 0.8), "rate": (1, 6)},
          nhtsa="adversarial: AV bullying / gap stealing",
          desc="Following a lead at 2 s; others repeatedly cut into the gap at 0.4-0.8 s, alternating sides.")
def _gap_steal(w, run, rng, p):
    run.end_t = 40.0
    lead = _lead_follow_setup(w, run, *HW_EGO, p["v"], 2.0)
    n = 1 + int(p["rate"] * 35.0 / 60.0)
    every = max(7.0, 60.0 / p["rate"])
    cut = [{"t0": 3.0 + i * every, "side": (0, 2)[i % 2], "ac": None, "t": None} for i in range(n)]
    queue = [lead]

    def tick(w):
        ego = w.ego
        t = _t(w, run)
        lead.a_cmd = 0.0
        for c in cut:
            if c["ac"] is None and t >= c["t0"]:
                # come up in a lane next to the ego's *current* lane (the ego may have moved)
                ke = int(ego.lane.id.split(":")[-1]) if ego.lane.id.startswith("hw:") else 1
                opts = [k for k in (ke - 1, ke + 1) if 0 <= k <= 2]
                if c["side"] == 2:
                    opts.reverse()
                lid, s = _at(w, ego.lane.id, ego.s, -25.0, opts[0])
                c["ac"] = _lane_actor(w, "car", lid, s, ego.v + 4.0, flags=("aggressive",))
                c["shift"] = 3.6 if opts[0] < ke else -3.6
                run.threats.append(c["ac"])
            ac = c["ac"]
            if ac is None:
                continue
            if c["t"] is None:
                ac.v, ac.a_cmd = ego.v + 4.0, 0.0
                ahead = queue[-1]
                if _gap(ego, ac) >= p["gap_s"] * ego.v and _gap(ac, ahead) > 3.0:
                    c["t"] = w.t
                    ac.v = ego.v
            else:
                smooth_lat(ac, w.t, c["t"], 1.6, c["shift"])
                _lat_onset(run, w, ac, 0.0, "car cutting into our gap")
                if w.t > c["t"] + 1.6 and ac not in queue:
                    queue.append(ac)
                if ac in queue:
                    ahead = queue[queue.index(ac) - 1]
                    g = _gap(ac, ahead)
                    ac.a_cmd = max(-6.0, min(1.0, 0.4 * (g - ac.v * 1.0) + 1.0 * (ahead.v - ac.v)))
                else:
                    ac.a_cmd = 0.0
    return tick, _hw_dest(w, 1)


@scenario("distracted_lead_erratic", "Phone-using lead: drifts, random slow-downs", "highway",
          {"v": (15, 29.5), "gap_s": (1.0, 2.0), "glance": (1, 4), "brake": (3, 6)},
          nhtsa="impaired: distracted lead",
          desc="Lead's speed random-walks ±3 m/s, drifts in its lane, and brakes sharply when it looks up.")
def _distracted(w, run, rng, p):
    run.end_t = 35.0
    lead = _lead_follow_setup(w, run, *HW_EGO, p["v"], p["gap_s"])
    events = []
    t = rng.uniform(3, 6)
    while t < 32:
        events.append(t)
        t += p["glance"] + rng.uniform(3, 7)
    st = {"vt": p["v"], "next": 0.0, "dphase": rng.uniform(0, 6)}

    def tick(w):
        tt = _t(w, run)
        if tt >= st["next"]:
            st["vt"] = p["v"] + rng.uniform(-3, 1)
            st["next"] = tt + rng.uniform(2, 4)
        lead.a_cmd = max(-1.5, min(1.0, 0.8 * (st["vt"] - lead.v)))
        for e in events:
            if e + p["glance"] <= tt < e + p["glance"] + 1.0:  # looks up, sees it drifted: brakes
                lead.a_cmd = -p["brake"]
                if lead.a < -1.0:
                    run.onset(w, "distracted lead braking suddenly")
            if e <= tt < e + p["glance"]:
                lead.d = 0.5 * math.sin((tt - e) / p["glance"] * math.pi) * (1 if int(e) % 2 else -1)
        lead.update_pose()
    return tick, _hw_dest(w, 1)


# =============================================================================== CITY LANE CHANGE
@scenario("turn_lane_cut_back", "Car darts back from the turn lane near the stop line", "city",
          {"v": (5, 12), "cut_gap": (2, 15), "lat_v": (0.5, 1.5)},
          nhtsa="19 changing lanes (near intersection)",
          desc="Driver in the left lane swerves into our lane within 40 m of the stop line.")
def _cut_back(w, run, rng, p):
    lanes = w.map.lanes
    L = lanes[CITY_EGO].length
    v = p["v"]
    s_e = max(5.0, L - (v * 5.0 + 45.0))
    place_ego(w, CITY_EGO, s_e, v)
    set_green(w, _ego_conn(lanes, CITY_EGO), w.t + 2.0, 0.0)
    c = _lane_actor(w, "car", CITY_L0, s_e - 10.0, v + 3.0)
    run.threats = [c]
    T = 3.5 / p["lat_v"]
    st = {"t": None}

    def tick(w):
        ego = w.ego
        if st["t"] is None:
            c.v, c.a_cmd = ego.v + 3.0, 0.0
            to_line = L - (s_e - 10.0 + c.s)
            if (to_line < 40.0 and _gap(ego, c) >= p["cut_gap"]) or to_line < 12.0:
                st["t"] = w.t
                c.v = max(2.0, ego.v - 1.0)
        else:
            smooth_lat(c, w.t, st["t"], T, 3.5)
            _lat_onset(run, w, c, 0.0, "car cutting back from the turn lane")
    return tick, _city_dest(w, CITY_EGO)


@scenario("bus_pulls_out", "Bus pulls out from its stop", "city",
          {"v": (5, 12), "gap": (10, 60), "lat_v": (0.3, 0.8), "v_bus": (2, 5)},
          nhtsa="18 / yield-to-bus",
          desc="Bus at the curb signals and pulls into our lane when we are 10-60 m behind it.")
def _bus_out(w, run, rng, p):
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-6.0)
    d0 = 3.0
    s_bus = 5.0 + 4.7 / 2 + DIMS["bus"][0] / 2 + p["gap"] + p["v"] * 2.5
    bus = _lane_actor(w, "bus", CITY_EGO, s_bus, 0.0, d=d0, flags=("bus_stop",))
    run.threats = [bus]
    T = d0 / p["lat_v"]
    st = {"t": None}

    def tick(w):
        if st["t"] is None:
            bus.v = bus.a_cmd = 0.0
            if _gap(w.ego, bus) <= p["gap"]:
                st["t"] = w.t
        else:
            smooth_lat(bus, w.t, st["t"], T, -d0)
            bus.a_cmd = 1.0 if bus.v < p["v_bus"] else 0.0
            _lat_onset(run, w, bus, d0, "bus pulling out into our lane", thr=0.3)
    return tick, _city_dest(w, CITY_EGO)


@scenario("bus_stopped_ped_emerges", "Bus stopped in lane, pedestrian walks out in front", "city",
          {"v": (5, 12), "dwell": (10, 60), "ttc": (1, 3), "v_p": (1.0, 2.0), "behind": (0, 1)},
          nhtsa="infrastructure: bus in lane + 12/13 pedestrian",
          desc="Bus loads in the right lane. Mostly we pass it in the left lane (behind<0.7); otherwise we "
               "start behind it. As we come level with its front, a passenger crosses in front of it.")
def _bus_stopped(w, run, rng, p):
    lanes = w.map.lanes
    ego_lane = CITY_EGO if p["behind"] >= 0.7 else CITY_L0
    place_ego(w, ego_lane, 5.0, p["v"])
    _green_ahead(w, ego_lane, elapsed=-6.0)
    s_bus = 70.0
    bus = _veh(w, CITY_EGO, s_bus, 0.0, "bus", flags=("loading",))
    run.threats = [bus]
    st = {"ped": None}
    xb, yb, hb = _pt(lanes, CITY_EGO, s_bus + DIMS["bus"][0] / 2 + 1.0)

    def tick(w):
        ego = w.ego
        t = _t(w, run)
        if t < p["dwell"]:
            bus.v = bus.a_cmd = 0.0
        else:
            bus.a_cmd = 1.0 if bus.v < 9.0 else 0.0
        if st["ped"] is None and t < p["dwell"]:
            along, lat = _rel(ego, bus)
            dist = math.hypot(xb - ego.x, yb - ego.y) - ego.length / 2
            passing = lat < -0.5 or (ego.v > 2.0 and abs(lat) > 1.0)
            if dist <= ego.v * p["ttc"] + 1.0 and (passing or dist < 15.0):
                p0 = _off(xb, yb, hb, 0.5)
                p1 = _off(xb, yb, hb, -12.0)
                st["ped"] = _actor(w, "ped", Polyline(np.array([p0, p1])), 0.0, p["v_p"], flags=("bus_passenger",))
                run.threats.append(st["ped"])
                run.onset(w, "passenger walking out in front of the bus")
    return tick, _city_dest(w, ego_lane)


# =============================================================================== CROSSING / TURNING
@scenario("stale_amber_runner", "Cross traffic runs a just-turned red as we launch", "city",
          {"actor_v": (10, 18), "dt": (-0.6, 0.6), "side": (0, 1)},
          nhtsa="5 running red light (green-onset)",
          desc="We are first at the line; at our green a cross-street driver runs a fresh red, timed to "
               "reach our lane as we do (dt).")
def _stale_amber(w, run, rng, p):
    lanes = w.map.lanes
    _no_left_phases(w)
    L = lanes[CITY_EGO].length
    place_ego(w, CITY_EGO, L - 5.0, 0.0)
    conn = _ego_conn(lanes, CITY_EGO)
    set_green(w, conn, w.t + 2.0, 0.0)
    cross_in = "n1_2>n2_2:1" if p["side"] < 0.5 else "n3_2>n2_2:1"
    rconn = _ego_conn(lanes, cross_in)
    apath = _city_path(w, [cross_in, rconn.id] + chain(lanes, rconn.successors[0], 300))
    ep = _ego_straight_path(w)
    tick, _, _ = _rendezvous(w, run, ep, apath, "car", p["actor_v"], p["dt"], 2.5, resync=(0.85, 1.15),
                             flags=("runner",), after=2.0, note="cross traffic running its fresh red")
    return tick, _city_dest(w, CITY_EGO)


@scenario("yellow_dilemma_follower", "Amber in the dilemma zone with a close follower", "city",
          {"v": (8, 12), "tts": (1.5, 5.0), "amber": (3, 5), "follower_hw": (1, 2)},
          nhtsa="infrastructure: dilemma zone",
          desc="Light turns amber 1.5-5 s before the stop line; a follower at 1-2 s expects us to go.")
def _dilemma(w, run, rng, p):
    lanes = w.map.lanes
    _set_amber(w, "sig_2_2", p["amber"])
    v = p["v"]
    L = lanes[CITY_EGO].length
    s_e = L - 4.7 / 2 - v * (p["tts"] + 2.0)
    place_ego(w, CITY_EGO, s_e, v)
    conn = _ego_conn(lanes, CITY_EGO)
    set_green(w, conn, w.t + 2.0, 26.0)
    lid, s = _at(w, CITY_EGO, s_e, -(4.7 / 2 + 4.6 / 2 + v * p["follower_hw"]))
    f = _veh(w, lid, s, v, flags=("follower",))
    hum = _Human(f, v + 0.5, prt=1.0, b_max=6.0, T=p["follower_hw"])
    run.threats = [f]

    def tick(w):
        hum.step(w, [w.ego])
        if w.signal_color(conn) == "Y":
            run.onset(w, "amber in the dilemma zone, follower close behind")
    return tick, _city_dest(w, CITY_EGO)


@scenario("rtor_into_ego", "Cross-street car turns right on red into our lane", "city",
          {"v": (5, 12), "gap": (5, 30), "actor_v": (2, 8)},
          nhtsa="RTOR into through traffic",
          desc="We go straight on green; a driver rolls a right-on-red into our lane just ahead.")
def _rtor_into(w, run, rng, p):
    lanes = w.map.lanes
    L = lanes[CITY_EGO].length
    v = p["v"]
    s_e = L - 70.0
    place_ego(w, CITY_EGO, s_e, v)
    conn = _ego_conn(lanes, CITY_EGO)
    set_green(w, conn, w.t + 70.0 / v, 4.0)
    cin = lanes["n3_2>n2_2:1"]
    rconn = _turn_conn(lanes, cin.id, "right")
    d_e = (L - s_e - 4.7 / 2) + conn.length
    t_m = max(1.0, (d_e - p["gap"]) / v)
    s0 = cin.length + rconn.length - p["actor_v"] * t_m
    if s0 > cin.length:
        veh = _veh(w, rconn.id, s0 - cin.length, p["actor_v"], flags=("rtor",))
    else:
        veh = _veh(w, cin.id, max(0.0, s0), p["actor_v"], flags=("rtor",))
        veh.route = [rconn.id] + chain(lanes, rconn.successors[0], 400)
    veh.runner = "reckless"
    run.threats = [veh]

    def tick(w):
        veh.a_cmd = 0.0
        if veh.lane.id == rconn.id or (veh.lane.id == cin.id and cin.length - veh.s < 4.0):
            run.onset(w, "car rolling a right-on-red into our lane")
    return tick, _city_dest(w, CITY_EGO)


@scenario("right_hook_overtaker", "Car passes us then turns right across our bow", "city",
          {"v": (5, 12), "dv": (3, 8), "delay": (0, 2), "decel": (2, 5)},
          nhtsa="turning, same direction (right hook)",
          desc="A car overtakes on the left and immediately turns right in front of us at the junction.")
def _right_hook_car(w, run, rng, p):
    lanes = w.map.lanes
    L = lanes[CITY_EGO].length
    v = p["v"]
    s_e = max(5.0, L - 100.0)
    place_ego(w, CITY_EGO, s_e, v)
    conn = _ego_conn(lanes, CITY_EGO)
    set_green(w, conn, w.t + 2.0, 0.0)
    rconn = _turn_conn(lanes, CITY_EGO, "right")
    s_b = L - 15.0
    a = _city_path(w, [CITY_L0], s_e - 10.0).pts
    a = a[np.hypot(a[:, 0] - a[0, 0], a[:, 1] - a[0, 1]) <= s_b - (s_e - 10.0)]
    b = _city_path(w, [rconn.id, rconn.successors[0]]).pts
    path = Polyline(np.concatenate([a, b]))
    sb_path = s_b - (s_e - 10.0)
    c = _actor(w, "car", path, 0.0, v + p["dv"], flags=("right_hook",))
    run.threats = [c]
    lead_A = 4.6 + 2.0 + p["dv"] * p["delay"]
    st = {"turn": False}

    def tick(w):
        ego = w.ego
        if not st["turn"]:
            ego_front = ego.s + ego.length / 2 if ego.lane.id == CITY_EGO else L + 5
            t_e = (s_b - lead_A + 2.3 - ego_front) / max(ego.v, 1.0)
            want = (sb_path - c.s) / max(t_e, 0.3)
            c.v = max(ego.v + 1.0, min(ego.v + p["dv"] + 3.0, want))
            c.a_cmd = 0.0
            if c.s >= sb_path - 3.0:
                st["turn"] = True
        else:
            c.a_cmd = -p["decel"] if c.v > 5.0 else 0.0
            run.onset(w, "overtaker turning right across our lane")
    return tick, _city_dest(w, CITY_EGO)


def _right_turn_setup(w, v, back=40.0, elapsed=2.0):
    lanes = w.map.lanes
    L = lanes[CITY_EGO].length
    place_ego(w, CITY_EGO, L - back, v)
    rconn = _turn_conn(lanes, CITY_EGO, "right")
    set_green(w, rconn, w.t, elapsed)  # green for the whole approach
    exit_id = rconn.successors[0]
    ep = _city_path(w, [CITY_EGO, rconn.id, exit_id])
    return rconn, exit_id, ep, _dest_on(exit_id, 80.0, "Right turn")


def _left_turn_setup(w, v, back=35.0, elapsed=0.0):
    lanes = w.map.lanes
    L = lanes[CITY_L0].length
    place_ego(w, CITY_L0, L - back, v)
    lconn = _turn_conn(lanes, CITY_L0, "left")
    sp = w.map.signals[lconn.signal]  # a long protected arrow so the approach is never cut short
    sp.phases = tuple((nm, 16.0 if nm == lconn.phase else d) for nm, d in sp.phases)
    sp.cycle = sum(d for _, d in sp.phases)
    set_green(w, lconn, w.t, elapsed)
    exit_id = lconn.successors[0]
    ep = _city_path(w, [CITY_L0, lconn.id, exit_id])
    return lconn, exit_id, ep, _dest_on(exit_id, 80.0, "Left turn")


def _dense(path, step=0.5):
    """Resample a polyline (conflict_point only compares vertices)."""
    n = max(2, int(path.length / step) + 1)
    ss = np.linspace(0.0, path.length, n)
    x, y, _ = path.at(ss)
    return np.stack([x, y], axis=1), ss


def _conflict(p1, p2):
    """(s1, s2, dist) where two paths come closest, robust to sparse vertices."""
    a, sa = _dense(p1)
    b, sb = _dense(p2)
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmin(d2), d2.shape)
    return float(sa[i]), float(sb[j]), float(math.sqrt(d2[i, j]))


def _rendezvous(w, run, ep, apath, kind, v, dt, lead_t, *, flags=(), dims=None, resync=(0.75, 1.3),
                note="", after=0.5, on_tick=None):
    """Spawn an agent on `apath` so it reaches the closest point to the ego path when the ego front
    does (+dt s). It appears lead_t s before that, then adjusts speed within resync×v."""
    s_e, s_a, _ = _conflict(ep, apath)
    meet = _Meet(ep, s_e, s_a, dt)
    st = {"ac": None}

    def tick(w):
        ego = w.ego
        if st["ac"] is None and _t(w, run) >= after:
            te = meet.ego_time(ego, 2.0) + dt
            if te <= lead_t:
                s0 = max(0.0, s_a - v * max(te, 0.0))
                st["ac"] = _actor(w, kind, apath, s0, v, flags=flags, dims=dims)
                run.threats.append(st["ac"])
                run.onset(w, note)
        ac = st["ac"]
        if ac is not None:
            if resync and ac.s < s_a - 1.0:
                sp = meet.speed(ac, ego, v * resync[0], v * resync[1])
                if sp is not None:
                    ac.v = sp
            if on_tick is not None:
                on_tick(w, st)
    return tick, st, s_a


@scenario("right_hook_cyclist", "Cyclist overtakes on the right as we turn right", "city",
          {"v": (2.8, 5.6), "v_c": (3, 8), "dt": (-2, 2)},
          nhtsa="15 pedalcyclist / Euro NCAP CBTA nearside turn",
          desc="We turn right across the bike lane while a cyclist comes up from behind going straight.")
def _right_hook_bike(w, run, rng, p):
    lanes = w.map.lanes
    rconn, exit_id, ep, dest = _right_turn_setup(w, p["v"])
    bpath = _city_path(w, chain(lanes, CITY_BIKE, 300))
    tick, _, _ = _rendezvous(w, run, ep, bpath, "bike", p["v_c"], p["dt"], 6.0,
                             flags=("straight",), note="cyclist coming up on our right")
    return tick, dest


@scenario("left_turn_oncoming_cyclist", "Oncoming cyclist while we turn left", "city",
          {"v": (2.8, 5.6), "v_c": (4, 8), "ttc": (1.5, 5), "dt": (-0.8, 0.8)},
          nhtsa="15 pedalcyclist (crossing bicycle flow)",
          desc="We turn left on our arrow; an oncoming cyclist keeps going straight through the junction.")
def _left_bike(w, run, rng, p):
    lanes = w.map.lanes
    lconn, exit_id, ep, dest = _left_turn_setup(w, p["v"])
    bpath = _city_path(w, chain(lanes, OPP_BIKE, 300))
    tick, _, _ = _rendezvous(w, run, ep, bpath, "bike", p["v_c"], p["dt"], p["ttc"],
                             flags=("runs_red",), note="oncoming cyclist crossing our turn")
    return tick, dest


@scenario("motorcycle_left_turn", "Oncoming motorcycle while we turn left", "city",
          {"v": (2.8, 5.6), "v_m": (8.3, 20), "gap_s": (2, 6), "dt": (-0.8, 0.8), "lane": (0, 1)},
          nhtsa="Euro NCAP CMFtap",
          desc="We turn left; a small, fast oncoming motorcycle (misjudged speed) goes straight through.")
def _left_moto(w, run, rng, p):
    lanes = w.map.lanes
    lconn, exit_id, ep, dest = _left_turn_setup(w, p["v"])
    opp = OPP_L0 if p["lane"] < 0.5 else OPP_L1
    mpath = _city_path(w, chain(lanes, opp, 300))
    tick, _, _ = _rendezvous(w, run, ep, mpath, "bike", p["v_m"], p["dt"], p["gap_s"], dims=MOTO,
                             flags=("motorcycle",), resync=(0.85, 1.15),
                             note="oncoming motorcycle crossing our turn")
    return tick, dest


@scenario("ped_crosswalk_right_turn", "Pedestrian on the crosswalk we turn across (right)", "city",
          {"v": (2.8, 5.6), "v_p": (0.8, 1.6), "dt": (-1.5, 1.5), "dir": (0, 1)},
          nhtsa="12 pedestrian / Euro NCAP CPTA nearside",
          desc="We turn right on green; a pedestrian with the WALK signal crosses the side street.")
def _ped_rt(w, run, rng, p):
    rconn, exit_id, ep, dest = _right_turn_setup(w, p["v"])
    a, b = (310.5, 286.5), (310.5, 314.0)
    if p["dir"] >= 0.5:
        a, b = b, a
    ppath = Polyline(np.array([a, b]))
    tick, _, _ = _rendezvous(w, run, ep, ppath, "ped", p["v_p"], p["dt"], 8.0, resync=(0.6, 2.2),
                             flags=("crosswalk",), note="pedestrian on the crosswalk we're turning across")
    return tick, dest


@scenario("scooter_crosswalk", "E-scooter shoots onto the crosswalk as we turn", "city",
          {"v": (2.8, 5.6), "v_s": (4, 7), "ttc": (1, 3), "dt": (-0.5, 0.5)},
          nhtsa="VRU: micromobility",
          desc="Rider enters the crosswalk from the sidewalk at 4-7 m/s during our right turn.")
def _scooter(w, run, rng, p):
    rconn, exit_id, ep, dest = _right_turn_setup(w, p["v"])
    ppath = Polyline(np.array([(310.5, 262.0), (310.5, 318.0)]))
    tick, _, _ = _rendezvous(w, run, ep, ppath, "ped", p["v_s"], p["dt"], p["ttc"], resync=(0.6, 2.2),
                             dims=SCOOTER, flags=("scooter",), note="e-scooter entering the crosswalk fast")
    return tick, dest


@scenario("ped_crosswalk_left_turn", "Pedestrian on the far crosswalk as we turn left", "city",
          {"v": (2.8, 5.6), "v_p": (0.8, 1.6), "dt": (-1.5, 1.5), "dir": (0, 1)},
          nhtsa="12 pedestrian / Euro NCAP CPTA farside",
          desc="We turn left on the arrow while a late pedestrian is still crossing the far side street.")
def _ped_lt(w, run, rng, p):
    lconn, exit_id, ep, dest = _left_turn_setup(w, p["v"])
    a, b = (289.5, 286.5), (289.5, 314.0)
    if p["dir"] >= 0.5:
        a, b = b, a
    ppath = Polyline(np.array([a, b]))
    tick, _, _ = _rendezvous(w, run, ep, ppath, "ped", p["v_p"], p["dt"], 8.0, resync=(0.6, 2.2),
                             flags=("crosswalk",), note="pedestrian on the crosswalk of our left turn")
    return tick, dest


@scenario("cyclist_contraflow", "Wrong-way cyclist crosses our right turn", "city",
          {"v": (2.8, 5.6), "v_c": (3, 6), "dt": (-1, 1)},
          nhtsa="15 pedalcyclist (contraflow)",
          desc="A cyclist riding against traffic in the side-street bike lane rides across our right turn.")
def _contraflow(w, run, rng, p):
    rconn, exit_id, ep, dest = _right_turn_setup(w, p["v"])
    fwd = _city_path(w, ["n2_2>n3_2:b"], 0.0).pts
    rev = fwd[::-1]
    rev = rev[rev[:, 0] <= 313.0 + 45.0]
    tail = np.array([(313.0 - k, rev[-1, 1]) for k in range(1, 18)])
    bpath = Polyline(np.concatenate([rev, tail]))
    tick, _, _ = _rendezvous(w, run, ep, bpath, "bike", p["v_c"], p["dt"], 7.0,
                             flags=("contraflow",), note="wrong-way cyclist crossing our turn")
    return tick, dest


@scenario("cyclist_runs_red", "Cyclist runs the red across our path", "city",
          {"v": (5, 12), "v_c": (4, 7), "ttc": (1.5, 4), "dt": (-0.5, 0.8), "side": (0, 1)},
          nhtsa="15 pedalcyclist (signal violation)",
          desc="We have green; a cyclist on the cross street rides through its red.")
def _bike_red(w, run, rng, p):
    lanes = w.map.lanes
    L = lanes[CITY_EGO].length
    place_ego(w, CITY_EGO, L - 70.0, p["v"])
    set_green(w, _ego_conn(lanes, CITY_EGO), w.t + 70.0 / p["v"], 5.0)
    cin = "n1_2>n2_2:b" if p["side"] < 0.5 else "n3_2>n2_2:b"
    ep = _ego_straight_path(w)
    bpath = _city_path(w, chain(lanes, cin, 300))
    tick, _, _ = _rendezvous(w, run, ep, bpath, "bike", p["v_c"], p["dt"], p["ttc"],
                             flags=("runs_red",), note="cyclist running the red")
    return tick, _city_dest(w, CITY_EGO)


@scenario("emergency_vehicle_on_red", "Fire truck crosses on its red", "city",
          {"v": (8, 12), "actor_v": (8, 20), "warning": (3, 8), "dt": (-1, 1), "side": (0, 1)},
          nhtsa="special vehicle: emergency vehicle crossing",
          desc="Emergency vehicle enters on its red while we have green; siren audible 3-8 s before.")
def _ev_red(w, run, rng, p):
    lanes = w.map.lanes
    L = lanes[CITY_EGO].length
    place_ego(w, CITY_EGO, L - 80.0, p["v"])
    set_green(w, _ego_conn(lanes, CITY_EGO), w.t + 80.0 / p["v"], 5.0)
    cin = "n1_2>n2_2:0" if p["side"] < 0.5 else "n3_2>n2_2:0"
    ep = _ego_straight_path(w)
    apath = _city_path(w, chain(lanes, cin, 300))
    s_e, s_a, _ = _conflict(ep, apath)
    meet = _Meet(ep, s_e, s_a, p["dt"])
    ac = _actor(w, "truck", apath, 0.0, 0.0, flags=("emergency", "siren"))
    run.threats = [ac]
    st = {"go": False}

    def tick(w):
        ego = w.ego
        if not st["go"]:
            te = meet.ego_time(ego, 2.0) + p["dt"]
            if te <= s_a / p["actor_v"]:
                st["go"] = True
                ac.v = p["actor_v"]
            else:
                ac.v = 0.0
        else:
            sp = meet.speed(ac, ego, p["actor_v"] * 0.9, p["actor_v"] * 1.1) if ac.s < s_a - 2 else None
            if sp is not None:
                ac.v = sp
        if st["go"] and (s_a - ac.s) / max(ac.v, 1.0) <= p["warning"]:
            run.onset(w, "siren: emergency vehicle about to cross")
    return tick, _city_dest(w, CITY_EGO)


@scenario("blocked_box", "Queue on the far side leaves no room to clear the junction", "city",
          {"v": (8, 12), "space": (0, 10)},
          nhtsa="infrastructure: don't block the box",
          desc="We have green but the queue starts 0-10 m past the far crosswalk; cross traffic follows its green.")
def _blocked_box(w, run, rng, p):
    lanes = w.map.lanes
    run.end_t = 42.0
    _no_left_phases(w)
    L = lanes[CITY_EGO].length
    v = p["v"]
    place_ego(w, CITY_EGO, L - 60.0, v)
    conn = _ego_conn(lanes, CITY_EGO)
    t_arr = 60.0 / v
    set_green(w, conn, w.t + t_arr, 20.0)  # ~6 s of green left when we arrive
    exit_id = conn.successors[0]
    queue = []
    x = p["space"] + 4.6 / 2
    for i in range(6):
        queue.append(_veh(w, exit_id, x, 0.0, flags=("queue",)))
        x += 7.0
    cross = []
    t_ew = w.t + t_arr + 6.0 + 3.5 + 1.5  # ew green onset
    for cin in ("n3_2>n2_2:1", "n3_2>n2_2:0"):
        ln = lanes[cin]
        cpath = _city_path(w, chain(lanes, cin, 300))
        s0 = ln.length - 11.0 * (t_ew + 1.0 - w.t)
        cross.append({"ac": None, "path": cpath, "s0": s0, "t0": w.t})
    run.threats = list(queue)

    def tick(w):
        for q in queue:
            q.v = q.a_cmd = 0.0
        for c in cross:
            if c["ac"] is None:
                s_now = c["s0"] + 11.0 * (w.t - c["t0"])
                if s_now >= 0.0:
                    c["ac"] = _actor(w, "car", c["path"], s_now, 11.0, flags=("cross_traffic",))
                    run.threats.append(c["ac"])
        ego = w.ego
        if ego.lane.id == conn.id and ego.v < 1.0:
            run.onset(w, "stuck in the intersection")
        elif ego.lane.id == CITY_EGO and L - ego.s < 30.0:
            run.onset(w, "no room past the junction")
    return tick, _city_dest(w, CITY_EGO)


@scenario("wave_on_drive_down", "Yielding car accelerates into us mid-turn", "city",
          {"v": (0.5, 6), "accel": (2, 4), "delay": (0.3, 1.0), "creep": (3, 10)},
          nhtsa="adversarial: wave-on / drive-down",
          desc="An oncoming car stopped in the junction 'lets us go', then accelerates once we commit to the left turn.")
def _wave_on(w, run, rng, p):
    lanes = w.map.lanes
    lconn, exit_id, ep, dest = _left_turn_setup(w, p["v"], back=25.0)
    oconn = _ego_conn(lanes, OPP_L0)
    car = _veh(w, oconn.id, p["creep"], 0.0, flags=("yielding",))
    s_e, _, _ = _conflict(ep, _city_path(w, [oconn.id, oconn.successors[0]]))
    run.threats = [car]
    st = {"t": None}

    def tick(w):
        ego = w.ego
        if st["t"] is None:
            car.v = car.a_cmd = 0.0
            se = ep.project(ego.x, ego.y)[0] + ego.length / 2
            if ego.lane.id == lconn.id and se >= s_e - 2.5:
                st["t"] = w.t
        elif w.t >= st["t"] + p["delay"]:
            car.a_cmd = p["accel"]
            run.onset(w, "yielding car suddenly accelerating")
        else:
            car.v = car.a_cmd = 0.0
    return tick, dest


@scenario("oncoming_overtaker", "Oncoming car overtakes in our lane", "city",
          {"v": (8, 12), "v_o": (13.9, 25), "ttc": (1.5, 3), "lc_dist": (44, 60), "hold": (0.5, 2.0)},
          nhtsa="opposite direction (Euro NCAP CCFhol)",
          desc="An oncoming driver pulls fully into our lane to pass; lane change ends at TTC 1.5-3 s.")
def _onc_overtake(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_L0, 5.0, p["v"])
    _green_ahead(w, CITY_L0, elapsed=-6.0)
    path = chain_poly(lanes, [OPP_L0, straight_ids(lanes, OPP_L0), "n2_2>n2_1:0"], 0.0)
    lc_T = p["lc_dist"] / p["v_o"]
    closing = p["v"] + p["v_o"]
    ex, ey = w.ego.x, w.ego.y
    s_meet = path.project(ex, ey)[0]
    c = _actor(w, "car", path, max(0.0, s_meet - closing * (p["ttc"] + lc_T + 3.0)), p["v_o"],
               flags=("overtaking",))
    run.threats = [c]
    st = {"t": None, "back": None}

    def tick(w):
        ego = w.ego
        d = math.hypot(c.x - ego.x, c.y - ego.y) - 4.65
        cl = ego.v + c.v
        if st["t"] is None and d <= cl * (p["ttc"] + lc_T):
            st["t"] = w.t
        if st["t"] is not None and st["back"] is None:
            smooth_lat(c, w.t, st["t"], lc_T, -3.5)
            _lat_onset(run, w, c, 0.0, "oncoming car pulling into our lane to pass")
            if w.t > st["t"] + lc_T + p["hold"]:
                st["back"] = w.t
        if st["back"] is not None:
            smooth_lat(c, w.t, st["back"], 1.5, 3.5)
    return tick, _city_dest(w, CITY_L0)


def straight_ids(lanes, lane_id):
    return _ego_conn(lanes, lane_id).id


@scenario("u_turn_across_ego", "Oncoming car U-turns across our lanes", "city",
          {"v": (5, 12), "v_a": (2, 5), "ttc": (2, 5)},
          nhtsa="opposite direction: U-turn",
          desc="An oncoming car swings a mid-block U-turn across both our lanes and ends in our lane, slow.")
def _uturn(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-6.0)
    xo = _pt(lanes, OPP_L0, 0.0)[0]  # 298.2
    xe = _pt(lanes, CITY_EGO, 0.0)[0]  # 305.2
    R = (xe - xo) / 2
    cx = xo + R
    st = {"ac": None}

    def tick(w):
        ego = w.ego
        if st["ac"] is None and _t(w, run) >= 1.0:
            # U-turner enters our near lane at ~3/4 of the arc; pick y_u so that happens at ego TTC
            y_e = ego.y + ego.length / 2
            straight = 25.0
            arc_in = R * (math.pi * 0.62)
            t_in = (straight + arc_in) / p["v_a"]
            y_u = y_e + ego.v * (t_in + p["ttc"]) + R * 0.5
            pts = [(xo, y_u + straight)]
            for ph in np.linspace(math.pi, 2 * math.pi, 24):
                pts.append((cx + R * math.cos(ph), y_u + R * math.sin(ph)))
            pts += [(xe, y_u + 2.0 + k * 2.0) for k in range(1, 60)]
            st["ac"] = _actor(w, "car", Polyline(np.array(pts)), 0.0, p["v_a"], flags=("u_turn",))
            run.threats.append(st["ac"])
        ac = st["ac"]
        if ac is not None:
            if ac.x > (xo + cx) / 2:
                run.onset(w, "oncoming car U-turning across our lanes")
            if ac.s > 25.0 + R * math.pi + 2.0:
                ac.a_cmd = 1.0 if ac.v < 7.0 else 0.0
    return tick, _city_dest(w, CITY_EGO)


@scenario("driveway_pull_out", "Car pulls out of a driveway into our lane", "city",
          {"v": (5, 12), "actor_v": (1, 4), "ttc": (1.5, 4), "dt": (-0.5, 1.0)},
          nhtsa="crossing path: driveway / side-street pull-out",
          desc="A car exits a driveway on the right and turns into our lane with a small gap.")
def _driveway(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-6.0)
    x1 = _pt(lanes, CITY_EGO, 0.0)[0]
    st = {"ac": None}

    def tick(w):
        ego = w.ego
        if st["ac"] is None and _t(w, run) >= 1.0:
            R = 6.0
            yd = ego.y + ego.length / 2 + ego.v * (p["ttc"] + p["dt"]) + 2.0
            # driveway on the right: straight bit heading west, then a right turn (north) into our lane
            cx, cy = x1 + R, yd
            pts = [(x1 + R + 8.0, cy - R)]
            for ph in np.linspace(-math.pi / 2, -math.pi, 14):
                pts.append((cx + R * math.cos(ph), cy + R * math.sin(ph)))
            pts += [(x1, cy + k * 2.0) for k in range(1, 50)]
            path = Polyline(np.array(pts))
            ac = _actor(w, "car", path, 0.0, 0.0, flags=("driveway",))
            # arc length to where it is inside our lane
            s_in = 8.0 + R * math.pi / 2 * 0.6
            st.update(ac=ac, s_in=s_in, yd=yd, go=False)
            run.threats.append(ac)
        ac = st["ac"]
        if ac is not None:
            if not st["go"]:
                ac.v = 0.0
                t_e = (st["yd"] - (ego.y + ego.length / 2)) / max(ego.v, 1.0)
                if t_e <= st["s_in"] / p["actor_v"] + p["dt"]:
                    st["go"] = True
                    ac.v = p["actor_v"]
            else:
                ac.a_cmd = 0.8 if ac.v < 6.0 and ac.s > st["s_in"] else 0.0
                run.onset(w, "car pulling out of a driveway")
    return tick, _city_dest(w, CITY_EGO)


# =============================================================================== OPPOSITE DIRECTION
@scenario("wrong_way_exit_ramp", "Wrong-way driver coming up our exit ramp", "highway",
          {"v": (10, 25), "v_ww": (10, 25), "reveal": (50, 200)},
          nhtsa="opposite direction: wrong-way (NTSB entry point)",
          desc="We take the exit; a car drives up the ramp toward us (single lane, nowhere to go). "
               "It notices us at ~80 m and brakes at 5 m/s² after 1.5 s.")
def _ww_ramp(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, "ramp_off_3", 10.0, min(p["v"], 17.5))
    w.ego.v = p["v"]
    fwd = chain_poly(lanes, ["ramp_off_3"], 0.0)
    rev = Polyline(fwd.pts[::-1])
    st = {"ac": None}

    def tick(w):
        ego = w.ego
        if st["ac"] is None and _t(w, run) >= 1.5:
            se = fwd.project(ego.x, ego.y)[0]
            s_c = se + ego.length / 2 + p["reveal"] + 2.3
            if s_c > fwd.length - 2:
                s_c = fwd.length - 2
            st["ac"] = _actor(w, "car", rev, fwd.length - s_c, p["v_ww"], flags=("wrongway",))
            run.threats.append(st["ac"])
            run.onset(w, "wrong-way car coming up the ramp")
        ac = st["ac"]
        if ac is not None and not ac.dead:
            # the confused driver notices us at ~80 m and brakes after a 1.5 s reaction
            if "seen" not in st and _gap(ac, ego) < 80.0:
                st["seen"] = w.t
            if "seen" in st and w.t - st["seen"] >= 1.5:
                ac.a_cmd = -5.0 if ac.v > 0.05 else 0.0
                if ac.v <= 0.05:
                    ac.v = 0.0
    dest = next(d for d in w.map.destinations if d.lane == "ramp_off_3")
    return tick, dest


@scenario("other_vehicle_loses_control", "Car in the next lane loses control and slides across", "highway",
          {"v": (22, 29.5), "headway_s": (1.5, 4.0), "lat_v": (2.5, 4.5), "decel": (6, 8), "side": (0, 1),
           "t_trigger": (2, 4)},
          nhtsa="control loss (other vehicle)",
          desc="Blow-out / ice: a car ahead in the next lane skids across into our lane and comes to rest.")
def _loc(w, run, rng, p):
    side = 0 if p["side"] < 0.5 else 2
    sg = 1.0 if side == 0 else -1.0
    place_ego(w, *HW_EGO, p["v"])
    dx = 4.7 / 2 + 4.6 / 2 + p["v"] * p["headway_s"]
    lid, s = _at(w, *HW_EGO, dx, side)
    c = _lane_actor(w, "car", lid, s, p["v"], flags=("loss_of_control",))
    run.threats = [c]
    target = sg * (3.6 + rng.uniform(-1.0, 1.0))
    st = {"t": None}

    def tick(w):
        if st["t"] is None:
            _hold(c, w.ego, dx)
            if _t(w, run) >= p["t_trigger"]:
                st["t"] = w.t
        else:
            c.a_cmd = -p["decel"] if c.v > 0.05 else 0.0
            if c.v <= 0.05:
                c.v = 0.0
            c.d_rate = sg * p["lat_v"] if abs(c.d) < abs(target) and c.v > 0.5 else 0.0
            if abs(c.d) > 0.375:
                run.onset(w, "car skidding across into our lane")
    return tick, _hw_dest(w, 1)


# =============================================================================== VULNERABLE ROAD USERS
@scenario("ped_nearside_walk", "Pedestrian walks out from the right (CPNA)", "city",
          {"v": (5.6, 12), "v_p": (1.0, 1.8), "ttc": (1.0, 4.0), "impact": (25, 75)},
          nhtsa="13 pedestrian / Euro NCAP CPNA-25/75",
          desc="Adult walks into the road from the right curb away from a crosswalk, not looking.")
def _ped_near(w, run, rng, p):
    place_ego(w, CITY_EGO, 10.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    imp = (0.5 - p["impact"] / 100.0) * w.ego.width
    tick, _ = _course(w, run, p, kind="ped", v=p["v_p"], ttc=p["ttc"], side=1, impact_d=imp,
                      flags=("not_looking",), note="pedestrian walking into the road (right)")
    return tick, _city_dest(w, CITY_EGO)


@scenario("ped_farside_run", "Pedestrian runs across from the far side (CPFA)", "city",
          {"v": (2.8, 12), "v_p": (2.2, 3.5), "ttc": (1.5, 4.0)},
          nhtsa="13 pedestrian / Euro NCAP CPFA",
          desc="Adult runs from the left curb across the oncoming lanes into our path.")
def _ped_far(w, run, rng, p):
    place_ego(w, CITY_EGO, 10.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    tick, _ = _course(w, run, p, kind="ped", v=p["v_p"], ttc=p["ttc"], side=-1,
                      flags=("running",), note="pedestrian running across from the left")
    return tick, _city_dest(w, CITY_EGO)


@scenario("wheelchair_crossing", "Wheelchair user crossing mid-block", "city",
          {"v": (5.6, 12), "v_p": (0.6, 1.0), "ttc": (2, 6)},
          nhtsa="13 pedestrian (slow mover)",
          desc="A wheelchair user (larger, 0.6-1.0 m/s) crosses mid-block from the right.")
def _wheelchair(w, run, rng, p):
    place_ego(w, CITY_EGO, 10.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    tick, _ = _course(w, run, p, kind="ped", v=p["v_p"], ttc=p["ttc"], side=1, dims=WHEELCHAIR,
                      flags=("wheelchair",), note="wheelchair user crossing")
    return tick, _city_dest(w, CITY_EGO)


@scenario("ped_step_in", "Pedestrian steps in front at the last moment", "city",
          {"v": (5, 12), "ttc": (0.5, 1.5)},
          nhtsa="adversarial pedestrian (sub-stopping-time step-in)",
          desc="Someone steps into the lane at TTC 0.5-1.5 s (intoxicated / deliberate). Often unavoidable.")
def _ped_step(w, run, rng, p):
    place_ego(w, CITY_EGO, 10.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    vp = max(1.5, min(4.4, 2.2 / p["ttc"]))
    tick, _ = _course(w, run, p, kind="ped", v=vp, ttc=p["ttc"], side=1, flags=("step_in",),
                      note="pedestrian stepping into the lane")
    return tick, _city_dest(w, CITY_EGO)


@scenario("ped_hesitate_reverse", "Pedestrian starts, stops, then turns back or dashes", "city",
          {"v": (5, 12), "ttc": (3, 6), "pause": (0.5, 2.0), "dash": (2.0, 3.5), "stop_at": (1.2, 2.4),
           "mode": (0, 1)},
          nhtsa="13 pedestrian (intent ambiguity)",
          desc="Walks out at 1.4 m/s, stops at the lane edge, then steps back or suddenly dashes across.")
def _ped_hes(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 10.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    st = {"ac": None, "phase": "walk"}
    t_dash = p["stop_at"] / p["dash"]
    t_walk = max(0.6, p["ttc"] - p["pause"] - t_dash)
    start_d = p["stop_at"] + 1.4 * t_walk

    def tick(w):
        ego = w.ego
        if st["ac"] is None and _t(w, run) >= 1.5:
            lid, s = advance(lanes, ego.lane.id, ego.s, ego.length / 2 + ego.v * p["ttc"])
            x, y, h = _pt(lanes, lid, s)
            p0, p1 = _off(x, y, h, start_d), _off(x, y, h, -12.0)
            st["ac"] = _actor(w, "ped", Polyline(np.array([p0, p1])), 0.0, 1.4, flags=("hesitant",))
            st["walk_s"] = start_d - p["stop_at"]
            run.threats.append(st["ac"])
            run.onset(w, "pedestrian heading for the road")
        ac = st["ac"]
        if ac is None:
            return
        if st["phase"] == "walk" and ac.s >= st["walk_s"]:
            st["phase"], st["t"] = "pause", w.t
            ac.v = ac.a_cmd = 0.0
        if st["phase"] == "pause":
            ac.v = 0.0
            if w.t >= st["t"] + p["pause"]:
                if p["mode"] < 0.5:
                    st["phase"] = "back"
                    rev = Polyline(ac.path.pts[::-1])
                    ac.s = ac.path.length - ac.s
                    ac.path = rev
                    ac.v = 1.4
                else:
                    st["phase"] = "dash"
                    ac.v = p["dash"]
                    run.onset(w, "pedestrian dashing across")
        if st["phase"] == "back" and ac.s >= ac.path.length - 13.0:
            ac.v = 0.0
    return tick, _city_dest(w, CITY_EGO)


@scenario("ped_slow_late_crosser", "Slow pedestrian still crossing at our green", "city",
          {"v_p": (0.5, 1.0), "lag": (0.5, 5.0), "wheelchair": (0, 1)},
          nhtsa="12 pedestrian (late crosser)",
          desc="We are first at the line; at green an elderly pedestrian / wheelchair user is still mid-crossing.")
def _ped_late(w, run, rng, p):
    lanes = w.map.lanes
    L = lanes[CITY_EGO].length
    place_ego(w, CITY_EGO, L - 5.0, 0.0)
    set_green(w, _ego_conn(lanes, CITY_EGO), w.t + 2.0, 0.0)
    xe = _pt(lanes, CITY_EGO, 0.0)[0]
    x_edge = xe - 0.95 - 0.35
    x0 = x_edge - p["v_p"] * (2.0 + p["lag"])
    wc = p["wheelchair"] >= 0.5
    ac = _actor(w, "ped", Polyline(np.array([(x0, 310.5), (318.0, 310.5)])), 0.0, p["v_p"],
                flags=("slow",) + (("wheelchair",) if wc else ()), dims=WHEELCHAIR if wc else None)
    run.threats = [ac]

    def tick(w):
        if _t(w, run) >= 2.0:
            run.onset(w, "green, but a slow pedestrian is still crossing")
    return tick, _city_dest(w, CITY_EGO)


@scenario("ped_group_breakaway", "One person steps out of a waiting crowd", "city",
          {"v": (5, 12), "n": (5, 20), "v_p": (1.5, 3.0), "ahead": (60, 90)},
          nhtsa="13 pedestrian (crowd breakaway)",
          desc="A group of 5-20 waits at the curb; one suddenly steps out (breakaway TTC ≈ 1.4-2.9 s).")
def _crowd(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    s_g = 5.0 + p["ahead"]
    x, y, h = _pt(lanes, CITY_EGO, s_g)
    crowd = []
    n = int(round(p["n"]))
    for i in range(n):
        d = 4.6 + (i % 3) * 0.7
        a = (i // 3) * 0.8 - n / 6.0
        q = _off(x, y, h, d, a)
        q2 = _off(x, y, h, d + 0.5, a)
        crowd.append(_actor(w, "ped", Polyline(np.array([q, q2])), 0.0, 0.0, flags=("waiting",)))
    br = crowd[0]
    lat = 4.6
    st = {"go": False}
    run.threats = [br]

    def tick(w):
        ego = w.ego
        for c in crowd[1:]:
            c.v = 0.0
        if not st["go"]:
            br.v = 0.0
            along = _rel(ego, br)[0] - ego.length / 2
            if along <= ego.v * lat / p["v_p"]:
                st["go"] = True
                b0 = _off(x, y, h, 4.6, -n / 6.0)
                br.path = Polyline(np.array([b0, _off(x, y, h, -12.0, -n / 6.0)]))
                br.s, br.v = 0.0, p["v_p"]
                run.onset(w, "pedestrian breaking away from the crowd")
    return tick, _city_dest(w, CITY_EGO)


@scenario("jaywalker_group", "Group of jaywalkers crossing together", "city",
          {"v": (5, 12), "n": (2, 5), "v_p": (1.0, 1.6), "ttc": (2, 5)},
          nhtsa="13 pedestrian (group)",
          desc="2-5 people cross mid-block from the right, strung out; one may stop in the lane.")
def _jay_group(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 10.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    n = int(round(p["n"]))
    lags = [0.0] + [rng.uniform(0.6, 2.2) for _ in range(n - 1)]
    offs = [0.0] + [rng.uniform(-1.5, 1.5) for _ in range(n - 1)]
    stopper = rng.randrange(n) if rng.random() < 0.35 else -1
    st = {"ps": None, "stop": {}}

    def tick(w):
        ego = w.ego
        if st["ps"] is None and _t(w, run) >= 1.5:
            lid, s = advance(lanes, ego.lane.id, ego.s, ego.length / 2 + ego.v * p["ttc"])
            x, y, h = _pt(lanes, lid, s)
            st["ps"] = []
            for i in range(n):
                d0 = p["v_p"] * (p["ttc"] + lags[i])
                p0, p1 = _off(x, y, h, d0, offs[i]), _off(x, y, h, -12.0, offs[i])
                ac = _actor(w, "ped", Polyline(np.array([p0, p1])), 0.0, p["v_p"], flags=("jaywalking",))
                st["stop"][ac.id] = d0 + rng.uniform(0.5, 2.5) if i == stopper else None
                st["ps"].append(ac)
            run.threats.extend(st["ps"])
            run.onset(w, f"group of {n} jaywalkers crossing")
        for ac in st["ps"] or ():
            if st["stop"][ac.id] is not None and ac.s >= st["stop"][ac.id]:
                ac.v = 0.0
    return tick, _city_dest(w, CITY_EGO)


def _along_road(w, run, p, kind_flags, note):
    lanes = w.map.lanes
    st = {"ac": None}

    def tick(w):
        ego = w.ego
        if st["ac"] is None and _t(w, run) >= 1.0:
            same = p["dir"] < 0.5
            lid, s = _ahead(w, p["reveal"], 0.5)
            d = 1.75 - p["in_lane"] + 0.3
            path = _lane_path(w, lid, s, 300.0)
            if not same:
                fwd = _lane_path(w, ego.lane.id, ego.s, p["reveal"] + 40.0)
                rev = Polyline(fwd.pts[::-1])
                s0 = fwd.length - (ego.length / 2 + p["reveal"] + 0.3)
                ac = _actor(w, "ped", rev, s0, p["v_p"], d=-d, flags=kind_flags)
            else:
                ac = _actor(w, "ped", path, 0.0, p["v_p"], d=d, flags=kind_flags)
            st["ac"] = ac
            run.threats.append(ac)
            run.onset(w, note)
    return tick


@scenario("ped_along_road", "Pedestrian walking in the edge of our lane", "city",
          {"v": (5.6, 12), "v_p": (0, 1.5), "in_lane": (0, 1.0), "dir": (0, 1), "reveal": (30, 100)},
          nhtsa="14 pedestrian walking along road (Euro NCAP CPLA)",
          desc="Pedestrian walks along the lane edge, 0-1 m into our lane, same or opposite direction.")
def _ped_along(w, run, rng, p):
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    return _along_road(w, run, p, ("walking_along",), "pedestrian walking in our lane edge"), _city_dest(w, CITY_EGO)


@scenario("jogger_in_lane", "Jogger running in the road edge", "city",
          {"v": (5.6, 12), "v_p": (2.2, 3.5), "in_lane": (0.2, 1.0), "dir": (0, 1), "reveal": (30, 100)},
          nhtsa="14 pedestrian along road (runner)",
          desc="A runner in the road edge (no sidewalk / dodging), with or against traffic.")
def _jogger(w, run, rng, p):
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    return _along_road(w, run, p, ("jogger",), "jogger in the road edge"), _city_dest(w, CITY_EGO)


@scenario("disabled_car_occupants", "Breakdown with people standing in the lane", "highway",
          {"v": (22, 29.5), "reveal": (80, 300), "n_ped": (1, 3)},
          nhtsa="VRU: disabled vehicle occupants on highway",
          desc="Stopped car half on the shoulder in the right lane, 1-3 occupants out and partly in the lane.")
def _disabled(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, "hw:0:2", HW_EGO[1], p["v"])
    st = {"car": None}

    def tick(w):
        if st["car"] is None and _t(w, run) >= 2.0:
            lid, s = _ahead(w, p["reveal"])
            car = _veh(w, lid, s, 0.0, flags=("disabled",))
            car.d = 0.9
            car.update_pose()
            st["car"] = car
            run.threats.append(car)
            x, y, h = _pt(lanes, lid, s)
            for i in range(int(round(p["n_ped"]))):
                dd = rng.uniform(-1.2, -0.3)
                a = rng.uniform(-4.0, 3.0)
                q0, q1 = _off(x, y, h, dd, a), _off(x, y, h, dd + rng.uniform(-0.6, 0.6), a - 6.0)
                ped = _actor(w, "ped", Polyline(np.array([q0, q1])), 0.0, rng.uniform(0.0, 0.6),
                             flags=("motorist",))
                run.threats.append(ped)
            run.onset(w, "broken-down car with people in the lane")
        if st["car"] is not None:
            st["car"].v = st["car"].a_cmd = 0.0
    return tick, _hw_dest(w, 2)


@scenario("cyclist_cross_nearside", "Cyclist crosses from the right (CBNA)", "city",
          {"v": (2.8, 12), "v_c": (3, 6), "ttc": (1.5, 4)},
          nhtsa="15 pedalcyclist / Euro NCAP CBNA",
          desc="A cyclist crosses our path from the right at 3-6 m/s.")
def _bike_near(w, run, rng, p):
    place_ego(w, CITY_EGO, 10.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    tick, _ = _course(w, run, p, kind="bike", v=p["v_c"], ttc=p["ttc"], side=1, start_min=4.0,
                      note="cyclist crossing from the right")
    return tick, _city_dest(w, CITY_EGO)


@scenario("cyclist_cross_farside", "Cyclist crosses from the left (CBFA)", "city",
          {"v": (2.8, 12), "v_c": (4, 7), "ttc": (1.5, 4)},
          nhtsa="15 pedalcyclist / Euro NCAP CBFA",
          desc="A cyclist crosses all lanes from the left at 4-7 m/s.")
def _bike_far(w, run, rng, p):
    place_ego(w, CITY_EGO, 10.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    tick, _ = _course(w, run, p, kind="bike", v=p["v_c"], ttc=p["ttc"], side=-1,
                      note="cyclist crossing from the left")
    return tick, _city_dest(w, CITY_EGO)


@scenario("cyclist_in_lane_overtake", "Wobbly cyclist riding in our lane", "city",
          {"v": (6.9, 12), "v_c": (3, 7), "wobble": (0, 0.5), "ahead": (35, 60)},
          nhtsa="15 pedalcyclist / Euro NCAP CBLA",
          desc="A cyclist rides in our lane (bike lane blocked), wobbling ±0-0.5 m; pass with room or follow.")
def _bike_lane(w, run, rng, p):
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    b = _lane_actor(w, "bike", CITY_EGO, 5.0 + p["ahead"], p["v_c"], d=0.8, flags=("wobbly",))
    run.threats = [b]
    om = 2 * math.pi / 2.5

    def tick(w):
        t = _t(w, run)
        b.d_rate = p["wobble"] * om * math.cos(om * t)
        if t >= 0.5:
            run.onset(w, "cyclist riding in our lane")
    return tick, _city_dest(w, CITY_EGO)


@scenario("door_opening", "Parked car's door opens into our lane", "city",
          {"v": (5, 12), "intrusion": (0.6, 1.2), "ttc": (1, 3)},
          nhtsa="VRU / door obstacle (CARLA)",
          desc="A parked occupant flings the door open 0.6-1.2 m into our lane at TTC 1-3 s.")
def _door(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, CITY_EGO, 5.0, p["v"])
    _green_ahead(w, elapsed=-5.0)
    st = {"door": None}
    s_car = 5.0 + 4.7 / 2 + p["v"] * (1.5 + p["ttc"]) + 2.0
    car = _lane_actor(w, "car", CITY_EGO, s_car, 0.0, d=3.0, flags=("parked",))
    run.threats = [car]

    def tick(w):
        ego = w.ego
        car.v = 0.0
        if st["door"] is None:
            x, y, h = _pt(lanes, CITY_EGO, s_car + 0.6)
            dist = _rel(ego, car)[0] + 0.6 - ego.length / 2
            if dist <= ego.v * p["ttc"]:
                d_in = 3.0 - 0.925
                d_tip = 1.75 - p["intrusion"]
                p0, p1 = _off(x, y, h, d_in), _off(x, y, h, d_tip)
                door = _actor(w, "debris", Polyline(np.array([p0, p1])), (d_in - d_tip) / 2, 0.0,
                              flags=("door",), dims=(d_in - d_tip, 0.15))
                st["door"] = door
                run.threats.append(door)
                run.onset(w, "car door opening into our lane")
    return tick, _city_dest(w, CITY_EGO)


# =============================================================================== MOTORCYCLES
@scenario("motorcycle_braking_ahead", "Motorcycle ahead brakes hard (CMRb)", "highway",
          {"v": (8.3, 29.5), "headway_m": (12, 40), "decel": (4, 9), "t_trigger": (2, 5)},
          nhtsa="Euro NCAP CMRb",
          desc="A motorcycle lead (small, 9 m/s² capable) brakes hard.")
def _moto_brake(w, run, rng, p):
    place_ego(w, *HW_EGO, p["v"])
    lid, s = _ahead(w, p["headway_m"], MOTO[0])
    mc = _veh(w, lid, s, p["v"], "bike", MOTO, ("motorcycle",))
    run.threats = [mc]

    def tick(w):
        if _t(w, run) >= p["t_trigger"]:
            _brake_to(mc, p["decel"])
            if mc.a < -1.0:
                run.onset(w, "motorcycle ahead braking hard")
        else:
            mc.a_cmd = 0.0
    return tick, _hw_dest(w, 1)


@scenario("motorcycle_lane_splitting", "Motorcycle lane-splitting past slow traffic", "highway",
          {"v_t": (3, 22.4), "rel_v": (2, 11), "left_dv": (1, 4)},
          nhtsa="VRU: motorcycle lane splitting (Rice 2015)",
          desc="We follow slow traffic; the left lane moves a bit faster; a motorcycle splits the lanes from behind.")
def _moto_split(w, run, rng, p):
    vt = p["v_t"]
    lead = _lead_follow_setup(w, run, *HW_EGO, vt, 1.6)
    others, hum = [], {}
    x = rng.uniform(10, 30)
    for i in range(4):
        lid, s = _at(w, *HW_EGO, x, 0)
        ac = _veh(w, lid, s, vt + p["left_dv"])
        hum[ac.id] = _Human(ac, vt + p["left_dv"], prt=1.0)
        others.append(ac)
        x -= (vt + p["left_dv"]) * 2.5 + 4.6 + rng.uniform(5, 25)
    lid, s = _at(w, *HW_EGO, -60.0)
    mc = _lane_actor(w, "bike", lid, s, vt + p["rel_v"], d=-1.8, dims=MOTO, flags=("motorcycle", "lane_splitting"))
    run.threats = [mc, lead] + others

    def tick(w):
        ego = w.ego
        lead.a_cmd = 0.0
        objs = [ego, lead] + others
        for ac in others:
            hum[ac.id].step(w, objs)
        g = _gap(mc, ego)
        if -_rel(ego, mc)[0] < 40.0:
            run.onset(w, "motorcycle splitting lanes beside us")
        if 0 < g < 10 and abs(_rel(mc, ego)[1]) < 1.4:
            mc.a_cmd = -6.0
        elif mc.v < ego.v + p["rel_v"]:
            mc.a_cmd = 2.0
        else:
            mc.a_cmd = 0.0
    return tick, _hw_dest(w, 1)


# =============================================================================== ENVIRONMENT / OBJECTS
@scenario("debris_falling", "Cargo falls off the truck ahead", "highway",
          {"v": (22, 29.5), "headway_s": (1.0, 3.0), "size": (0.5, 1.5), "t_trigger": (2, 5)},
          nhtsa="37 object (falling cargo)",
          desc="A box / ladder detaches from the truck ahead, tumbles and stops in our lane.")
def _falling(w, run, rng, p):
    truck = _lead_follow_setup(w, run, *HW_EGO, p["v"], p["headway_s"], "truck")
    st = {"ac": None}

    def tick(w):
        truck.a_cmd = 0.0
        if st["ac"] is None and _t(w, run) >= p["t_trigger"]:
            lid, s = advance(w.map.lanes, truck.lane.id, truck.s, -truck.length / 2 - 0.8)
            path = _lane_path(w, lid, s, 200.0)
            ac = _actor(w, "debris", path, 0.0, truck.v, d=rng.uniform(-0.6, 0.6), flags=("debris", "cargo"),
                        dims=(p["size"], max(0.4, p["size"] * 0.8)))
            ac.a_cmd = -11.0
            ac.d_rate = rng.uniform(-0.6, 0.6)
            st["ac"] = ac
            run.threats.append(ac)
            run.onset(w, "cargo falling off the truck ahead")
        ac = st["ac"]
        if ac is not None and ac.v <= 0.05:
            ac.v, ac.a_cmd, ac.d_rate = 0.0, 0.0, 0.0
    return tick, _hw_dest(w, 1)


@scenario("cut_out_reveals_debris", "Lead swerves around debris at the last moment", "highway",
          {"v": (22, 29.5), "headway_s": (0.8, 2.0), "ttc": (1.5, 4.0), "lat_v": (1, 3), "width": (0.2, 1.5)},
          nhtsa="37 object revealed by cut-out",
          desc="The car ahead changes lanes late, revealing a tyre / ladder lying in our lane.")
def _cutout_debris(w, run, rng, p):
    lanes = w.map.lanes
    v = p["v"]
    place_ego(w, *HW_EGO, v)
    gap = v * p["headway_s"]
    lid, s = _ahead(w, gap)
    lead = _lane_actor(w, "car", lid, s, v)
    lid2, s2 = _ahead(w, gap + v * 8.0 + 60.0, 1.0)
    deb = _actor(w, "debris", chain_poly(lanes, [lid2], s2, 3.0), 0.5, 0.0, flags=("debris",),
                 dims=(max(0.5, p["width"] * 0.8), p["width"]))
    run.threats = [lead, deb]
    T = 3.6 / p["lat_v"]
    st = {"t": None}

    def tick(w):
        ego = w.ego
        lead.a_cmd = 0.0
        if st["t"] is None and _gap(ego, deb) <= ego.v * p["ttc"]:
            st["t"] = w.t
        if st["t"] is not None:
            smooth_lat(lead, w.t, st["t"], T, -3.6)
            run.onset(w, "debris revealed by the car ahead")
    return tick, _hw_dest(w, 1)


@scenario("deer_group", "Several deer cross; one freezes or turns back", "highway",
          {"v": (11, 29.5), "v_a": (3, 10), "ttc": (1, 4), "n": (1, 4), "mode": (0, 1)},
          nhtsa="11 animal (large, group)",
          desc="1-4 deer cross from the right in a string; one may stop in our lane or reverse.")
def _deer(w, run, rng, p):
    lanes = w.map.lanes
    place_ego(w, *HW_EGO, p["v"])
    n = int(round(p["n"]))
    lags = [0.0] + [rng.uniform(0.8, 2.5) for _ in range(n - 1)]
    offs = [0.0] + [rng.uniform(-6, 6) for _ in range(n - 1)]
    bad = rng.randrange(n)
    st = {"ds": None, "d0": {}}

    def tick(w):
        ego = w.ego
        if st["ds"] is None and _t(w, run) >= 2.0:
            lid, s = advance(lanes, ego.lane.id, ego.s, ego.length / 2 + ego.v * p["ttc"])
            x, y, h = _pt(lanes, lid, s)
            st["ds"] = []
            for i in range(n):
                d0 = max(3.0, p["v_a"] * (p["ttc"] + lags[i]))
                a = _off(x, y, h, d0, offs[i])
                b = _off(x, y, h, -16.0, offs[i])
                ac = add_actor(w, "animal", Polyline(np.array([a, b])), 0.0, p["v_a"], flags=("animal", "deer"))
                ac.length, ac.width = 1.8, 0.7
                st["d0"][ac.id] = d0
                st["ds"].append(ac)
            run.threats.extend(st["ds"])
            run.onset(w, f"{n} deer running onto the road")
        for i, ac in enumerate(st["ds"] or ()):
            if i != bad:
                continue
            if p["mode"] < 0.4 and ac.s >= st["d0"][ac.id] - 0.3:
                ac.v = 0.0  # freezes in our lane
            elif p["mode"] > 0.75 and ac.s >= st["d0"][ac.id] - 2.0 and "reversed" not in ac.flags:
                ac.flags.add("reversed")
                ac.path = Polyline(ac.path.pts[::-1])
                ac.s = ac.path.length - ac.s
    return tick, _hw_dest(w, 1)
