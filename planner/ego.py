"""Ego planner: generate candidate paths, run them through the safety filter, score what is left, pick one, explain it.

Each step is its own module: sampling.py (what could we do), right_of_way.py (whose turn is it), safety_filter.py (what may we
not do), scoring.py (what is best), maneuvers.py (trouble and tight spots). They share options.py. `plan` runs them in that
order; what one step hands to the next is in `p`, and each step says at its top what it takes and at its end what it leaves."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from brain.tracks import Actor, Ped
from brain.world import WorldModel as World
from nav.router import Route
from planner.agent_model import AgentModel
from planner.around import GoAround
from planner.conditions import ConditionEstimator
from planner.dodge import Dodge
from planner.maneuvers import Maneuvers
from planner.options import PROFILES, Cand, Option, fmt_kind, sample_path  # noqa: F401 (part of this module's face)
from planner.predict import DT, K
from planner.right_of_way import RightOfWay
from planner.safety_filter import SafetyFilter
from planner.sampling import Sampling
from planner.scoring import Scoring
from safety.checks import last_resort_accel


class EgoPlanner(Sampling, RightOfWay, SafetyFilter, Scoring, Maneuvers):
    _s0_lead = 3.5

    def __init__(self, world: World):
        self._waiting_on: dict = {}
        self._open_since: dict = {}  # person id -> [[direction of a crossing open to them, standing at it since, last seen so]]
        self._stall_since = None
        self._lane_want = (None, 0.0, None)  # (side, urgency, route.lane_need) of the lane change the route needs
        self._lc_press = 0.0
        self._standing_by = None  # someone on foot passing our standing car so close every option 'hits' them
        self._gap_expired: set = set()
        self._lamps: dict = {}  # (signal, movement) -> [colour, seen since, saw it change, last seen]
        self._own_sig = None  # (our next signalled movement, its colour as the camera reads it or None)
        self.keep_right = True
        self.agents = AgentModel()  # online behaviour model of every tracked road user
        self.erratic: dict[int, float] = {}  # agent id -> until t: drivers that behaved dangerously  # highway etiquette (disabled in scripted scenarios to keep setups intact)
        self.world = world
        self.last = None
        self.lc_request: tuple[str, float] | None = None  # (dir, expires_at)
        self.prev_a_cmd = 0.0
        self.cond = ConditionEstimator()  # grip / visibility, inferred from cameras + the car's own response
        self.blocked_since: dict[int, float] = {}  # lead id -> t it was first seen stopped & not queued
        self.blocked_wait = 0.0
        self.lead_brakes: dict[int, list] = {}  # lead id -> times we saw it brake hard for no visible reason
        self.lead_slow_since: dict[int, float] = {}
        self._closing_since: dict[int, float] = {}  # follower id -> closing on us without slowing since
        self._closer = None
        self._prof, self._offset = PROFILES["normal"], 0.0
        self._problem = None  # (vehicle, gap, score): a lead worth getting away from
        self.dodge = Dodge()  # making room for someone coming at us in our lane
        self.around = GoAround()  # passing a standing obstruction over the other side of the road
        self.passing: tuple[int, float] | None = None  # (stalled vehicle id we are going around, until t)
        self._index_crosswalks()

    def plan(self, route: Route, profile="normal", speed_offset=0.0, manual_throttle=None):
        w = self.world
        ego = w.ego
        lanes = w.map.lanes
        t = w.t
        # what the road and the air are like right now — inferred, then every limit below scales with it
        slip = w.slip_measurement() if hasattr(w, "slip_measurement") else None
        self.cond.update(t, getattr(w, "cues", None), slip, self.prev_a_cmd, ego.a,
                         bool(getattr(w, "ego_abs", False)))
        for msg in self.cond.events:
            w.event("info", f"Conditions: {msg}")
        self.cond.events.clear()
        prof = self.cond.adapt(PROFILES[profile])
        self._prof = prof
        if self.lc_request and self.lc_request[1] < t:
            w.event("warn", f"Lane change {self.lc_request[0]} request expired: no safe gap")
            self.lc_request = None
        self.agents.update(w, ego)
        self._own_sig = self._own_signal(route, ego)
        if self.cond.vis < 1500:
            small = [(p.id, p.x, p.y) for p in w.peds.values()]
            small += [(a.id, a.x, a.y) for a in w.actors.values() if getattr(a, "kind", "") != "car"]
            self.cond.note_detections(ego, small)
        v_limit = ego.lane.speed_limit
        self._offset = float(np.clip(speed_offset, -0.2, 0.2))
        v_des = v_limit * (1.0 + min(speed_offset, 0.0)) + (float(self._over(v_limit)) if speed_offset >= 0.0 else 0.0)
        # basic speed law: never faster than we can stop within what we can see
        self._v_vis = self.cond.v_visibility()
        v_des = min(v_des, max(self._v_vis, 3.0))
        self._closer = self._closing_follower(ego) if manual_throttle is None else None
        run = 0.0  # how much more than that we may do to stay ahead of someone who is running up on us
        if self._closer is not None:
            run = float(np.clip(self._closer[1] + 0.5 - v_des, 0.0,
                                4.0 if self._v_vis > v_des + 1.0 or self._closer[2] > 0.6 else 2.0))
            v_des += run
        self._ready = self._odd_oncoming(ego) if manual_throttle is None else None
        if self._ready is not None:
            v_des = min(v_des, max(0.8 * v_des, 4.0))  # off the throttle a little, ready if they come across
        self._v_des = v_des if manual_throttle is None else 60.0
        horizon_len = max(40.0, ego.v * K * DT + 30.0)
        p = SimpleNamespace(ego=ego, horizon_len=horizon_len, lanes=lanes, manual_throttle=manual_throttle, prof=prof, route=route,
                            run=run, t=t, v_des=v_des, v_limit=v_limit, w=w)
        self._sideways(p)    # planner/sampling.py
        self._candidates(p)
        self._filter(p)      # planner/safety_filter.py: the hard rules; only a trouble-free candidate goes on
        self._score(p)       # planner/scoring.py
        ok = [c for c in p.cands if c.ok]
        p.evasive_T, self._standing_by = None, None
        if ok:
            p.chosen, p.emergency = max(ok, key=lambda c: c.score), False
        else:
            self._least_bad(p)   # planner/maneuvers.py
        self._manoeuvre(p)
        return self._apply(p)

    def _apply(self, p):
        """The chosen candidate becomes commands, and what the screen shows."""
        around, cands, chosen, ego, emergency, evasive_T = p.around, p.cands, p.chosen, p.ego, p.emergency, p.evasive_T
        first_k, focus, hyps, lane_urg, lanes, lc_T = p.first_k, p.focus, p.hyps, p.lane_urg, p.lanes, p.lc_T
        manual_throttle, opts, reason, risky_ids, w, wanted = p.manual_throttle, p.opts, p.reason, p.risky_ids, p.w, p.wanted
        ww = p.ww
        a_cmd = float(chosen.a[0]) if chosen.kind == "follow" else float(chosen.a_target)
        if emergency and evasive_T is None:
            a_cmd = last_resort_accel(a_cmd, chosen.a_target >= 0 and chosen.kind == "const")
        if ego.v < 0.5 and manual_throttle is None and not emergency:
            # Near standstill decide on *intent*, not on the jerk-limited first rollout sample (which
            # starts from the current brake-hold accel and would keep the car parked forever).
            intent = chosen.target0
            so = chosen.opt
            if (intent >= 0.25 and ego.v < 0.3 and chosen.kind == "follow" and so.stop_s is not None
                    and so.stop_s < 1.5 and (so.lead_gap is None or so.lead_gap > so.stop_s)):
                # standing within a pace of where we have to stop anyway: stopped is stopped — no
                # inching up to the line in little hops (brake lights flickering, never quite still)
                intent = chosen.target0 = 0.0
            if intent < 0.25:
                a_cmd = min(a_cmd, -1.5)  # brake hold: never creep with no brake applied
            else:
                a_cmd = max(a_cmd, intent)  # release the hold and launch (actuator applies jerk limit)
        if self._standing_by is not None:
            a_cmd = -1.5  # brake hold, nothing more
        self._too_close = None
        if ego.v < 3.0 and manual_throttle is None and a_cmd > -1.5:
            tc = self._close_mover(ego)
            if tc is not None:
                # something moving is within arm's length of our nose / doors: don't creep into its
                # swept path (a bus swinging out, a car squeezing past) — wait until it has cleared
                a_cmd = -1.5 if ego.v < 0.3 else -3.0
                self._too_close = tc
        ego.a_cmd = a_cmd
        self.prev_a_cmd = a_cmd
        # in-lane evasive nudge: hold it while the threat lasts, then drift back to the centre
        nd = getattr(self, "_nudge", None)
        if (nd is not None and w.t >= nd[1] and not ego.in_lane_change and chosen.opt.lat == "keep"
                and self._beside_blocks_return(ego, nd[0])):
            self._nudge = nd = (nd[0], w.t + 0.5)  # something still right beside us: don't drift back into it
        if nd is not None and w.t < nd[1] and not ego.in_lane_change and chosen.opt.lat == "keep":
            ego.d_bias = nd[0]
        else:
            self._nudge = None
            ego.d_bias = self._give_room(opts[0], ego, ww[0] if ww is not None else None) if (chosen.opt.lat == "keep" and manual_throttle is None
                                                            and not ego.in_lane_change) else 0.0
        ego.route = list(opts[0].route) if chosen.opt.lat == "keep" else list(chosen.opt.route)
        if manual_throttle is None:
            # visible intent: others can only let us in if they can see what we want. Signal through a
            # lane change, and before it while we are looking for a gap the route needs.
            if ego.in_lane_change:
                ego.blinker = ego.lc_dir
            elif chosen.opt.lat in ("left", "right"):
                ego.blinker = chosen.opt.lat
            elif wanted and lane_urg >= 0.25:
                ego.blinker = wanted
            else:
                ego.blinker = self.lc_request[0] if self.lc_request else self._turn_ahead(ego)
            if around is not None:
                ego.blinker = around[3]
        if chosen.opt.lat == "abort" and manual_throttle is None:
            if ego.abort_lane_change(lanes, 1.5):
                self._lc_cooldown = w.t + 3.0  # don't flip straight back into it
                ego.route = list(chosen.opt.route)
                w.event("warn", f"Lane change aborted — steering back: {reason}")
        elif chosen.opt.lat != "keep" and manual_throttle is None:
            if ego.start_lane_change(chosen.opt.lat, lanes, evasive_T or lc_T):
                self._last_lc_t = w.t
                ego.route = list(chosen.opt.route)
                w.event("info", f"Lane change {chosen.opt.lat}: {reason}")
                if self.lc_request and self.lc_request[0] == chosen.opt.lat:
                    self.lc_request = None
        if emergency and (self.last is None or not self.last.get("emergency")):
            w.event("warn", reason)

        preds = []
        seen = set()
        for hp in hyps:
            if isinstance(hp.obj, Actor):
                pass
            elif hp.label not in ("lane", "runner", "cross") or isinstance(hp.obj, Ped) and hp.label != "cross" and hp.obj.v < 0.2:
                continue
            key = (hp.obj.id, hp.label, float(hp.x[-1]))
            if key in seen:
                continue
            seen.add(key)
            preds.append({"id": hp.obj.id, "pts": [[round(float(a), 2), round(float(b), 2)]
                                                   for a, b in zip(hp.x[1::3], hp.y[1::3])],
                          "risk": hp.obj.id in risky_ids})
        cand_out = []
        for c in cands:
            cand_out.append({"name": c.name, "ok": bool(c.ok), "score": c.score, "why": c.why,
                             "pts": [[round(float(a), 2), round(float(b), 2)] for a, b in zip(c.x[::3], c.y[::3])]})
        self.last = {
            "path": [[round(float(a), 2), round(float(b), 2)] for a, b in zip(chosen.x, chosen.y)],
            "candidates": cand_out,
            "reason": (f"Waiting: {self._too_close.kind} #{self._too_close.id} moving right next to us"
                       if getattr(self, "_too_close", None) is not None and not emergency else reason),
            "predictions": preds[:60],
            "focus": sorted(set(focus)),
            "emergency": emergency,
            "chosen": chosen.name,
            "min_ttc": self._min_ttc(cands, first_k),
            "lead": None if opts[0].lead_obj is None else {"id": opts[0].lead_obj.id,
                                                          "kind": getattr(opts[0].lead_obj, "kind", "agent")},
            "lead_gap": opts[0].lead_gap,
            "watch": self.agents.summary(),
        }
        return self.last
