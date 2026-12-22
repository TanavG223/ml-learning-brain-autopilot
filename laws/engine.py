"""Runtime traffic-law monitors for the ego vehicle.

Phase 0 ships a US-generic rule set (signals, speed limits, crosswalk yield, cyclist passing
clearance, following distance) that holds in every state. Per-state packs live in
laws/states/XX.json (see laws/state_rules.py), each rule with a statute citation; no
state-specific rule is added without a source. ``LawMonitor(world)`` keeps the generic rules
exactly; ``LawMonitor(world, state="CA")`` swaps in the state's bicycle-passing distance,
crosswalk stop/yield + lane rule, right-on-red after a full stop, and (highways) keep-right.

The monitor knows no simulator. `world` is anything with this shape (tests/test_laws_standalone.py builds one from
scratch; a real car's logger can too):
    t; ego (x y h v s d length width lane route blinker in_lane_change lc_dir); vehicles {id: same, + kind, is_ego};
    peds {id: x y crosswalk}; map (lanes {id: Lane}, crosswalks, crosswalks_near(x, y, r)); event(kind, text);
    signal_color(lane) -> "G" "Y" "R" "FY"; conflicts(lane id) -> [(s0, s1, other lane id, _)];
    lane_leader(lane id, s, me, max_dist) -> (s, vehicle) or None
"""
from __future__ import annotations

import math

from .state_rules import GENERIC_BIKE_PASS_M, GENERIC_CROSSWALK_RADIUS_M, StateRules, load_state

MPH = 0.44704


def rect_poly(cx, cy, h, length, width):
    """Corners of an oriented rectangle."""
    c, s, hl, hw = math.cos(h), math.sin(h), length / 2.0, width / 2.0
    return [(cx + a * c - b * s, cy + a * s + b * c) for a, b in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def is_highway(lane) -> bool:
    return lane.freeway or lane.id.startswith(("hw", "ramp", "conn_"))


def _point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


# keep-right: seconds cruising in the leftmost highway lane without passing before it's flagged
KEEP_RIGHT_GRACE_S = 30.0
# right on red: the full stop must happen this close to the stop line (m)
RTOR_STOP_WINDOW_M = 8.0
STOP_SIGN_WINDOW_M = 8.0  # front-of-queue distance (car centre to the line) that counts as stopping at it
BOX_GRACE_S = 8.0  # standing in the junction on red this long is blocking it, not clearing it


class LawMonitor:
    def __init__(self, world, state: str | None = None):
        self.world = world
        self.rules: StateRules | None = load_state(state) if state else None
        self.state = self.rules.code if self.rules else None
        if self.rules is None:
            self.ruleset = "US-generic (signals · speed · crosswalk · 3-ft bike rule) — state packs: Phase 2"
            self._bike_min_m = 0.91
            self._bike_label = "Cyclist clearance (3 ft)"
            self._bike_short = "3 ft"
        else:
            r = self.rules
            self.ruleset = r.ruleset_label
            ft = r.bike_pass_min_ft()
            self._bike_min_m = r.bike_pass_min_m() or GENERIC_BIKE_PASS_M
            self._bike_short = f"{ft:g} ft" if ft else "safe distance; 3 ft used"
            self._bike_label = f"Cyclist clearance ({self._bike_short})"
        self._stop_s: float | None = None  # arc length of the last full stop on the current lane
        self._left_lane_since: float | None = None
        self._keep_right_flagged = False
        self.violations: list[dict] = []
        self.over = (0.0, 0.0)  # what the driver's chosen mode allows over the limit: (share, at most m/s)
        self._speeding_since = None
        self._speeding_flagged = False
        self._prev_lane = world.ego.lane.id
        self._cw_flagged: set = set()
        self._bike_flagged: set = set()
        self.checks: list[dict] = []
        self.signal_text = "No signal ahead"
        self._was_lc = world.ego.in_lane_change
        self._box_since = None
        self._box_flagged = False

    def _violate(self, rule, text):
        w = self.world
        self.violations.append({"t": round(w.t, 2), "rule": rule, "text": text})
        w.event("violation", f"VIOLATION ({rule}): {text}")

    def step(self, plan: dict | None):
        w = self.world
        ego = w.ego
        lanes = w.map.lanes
        # --- red light: evaluated at the moment the ego crosses the stop line
        if ego.lane.id != self._prev_lane:
            ln = ego.lane
            prev = lanes.get(self._prev_lane)
            if ln.signal is not None and prev is not None and prev.signal is None:
                col = w.signal_color(ln)
                if col == "R":
                    if self.rules is not None and self._legal_turn_on_red(ln, prev):
                        w.event("info", f"Right on red after full stop "
                                        f"({self.rules.cite('right_on_red') or self.state})")
                    else:
                        self._violate("signal", f"entered intersection on red ({ln.road})")
            entered = prev is not None and ln.id in prev.successors
            # --- stop sign: a full stop at the line, every time
            if entered and getattr(ln, "control", None) == "stop" and not (
                    self._stop_s is not None and prev.length - self._stop_s <= STOP_SIGN_WINDOW_M):
                self._violate("stop-sign", f"rolled through the stop sign ({prev.road or ln.road})")
            # --- turning without the indicator on
            mv = getattr(ln, "movement", None)
            if entered and mv in ("left", "right") and (ln.signal is not None or getattr(ln, "control", None)) \
                    and ego.blinker != mv:
                self._violate("turn-signal", f"turned {mv} without signalling ({ln.road})")
            self._prev_lane = ego.lane.id
            self._stop_s = None
        if ego.v < 0.1:
            self._stop_s = ego.s
        # --- changing lanes without the indicator on (an emergency swerve is excused)
        if ego.in_lane_change and not self._was_lc and ego.lc_dir in ("left", "right") \
                and ego.blinker != ego.lc_dir and not (plan or {}).get("emergency"):
            self._violate("turn-signal", f"changed lanes {ego.lc_dir} without signalling")
        self._was_lc = ego.in_lane_change
        # --- blocking the box: standing inside a junction well after our light has gone red
        # ... or, where there is no signal, standing across the paths that cross ours because we drove in
        # behind a queue with no room to clear them (waiting in the middle for a gap to turn is not that)
        boxed = False
        if ego.v < 0.3 and ego.lane.signal is not None:
            boxed = w.signal_color(ego.lane) == "R"
        elif ego.v < 0.3 and ego.lane.kind == "connector":
            half = ego.length / 2
            out = set(ego.lane.successors)
            if any(s0 < ego.s + half and ego.s - half < s1 for s0, s1, cid, _ in w.conflicts(ego.lane.id)
                   if not (out & set(w.map.lanes[cid].successors))):  # (across a path that crosses ours)
                lead = w.lane_leader(ego.lane.id, ego.s, ego, 12.0)
                boxed = lead is not None and lead[1].v < 0.3
        if boxed:
            if self._box_since is None:
                self._box_since = w.t
            elif w.t - self._box_since > BOX_GRACE_S and not self._box_flagged:
                self._box_flagged = True
                how = "on red" if ego.lane.signal is not None else "behind a queue"
                self._violate("blocked-box", f"stood in the intersection {how} for {BOX_GRACE_S:.0f} s ({ego.lane.road})")
        else:
            self._box_since = None
            if ego.lane.kind != "connector":
                self._box_flagged = False
        # --- speed
        limit = ego.lane.speed_limit
        # (the driver chose a mode that goes a little over: what counts here is going past that choice)
        if ego.v > limit + min(self.over[0] * limit, self.over[1]) + 2 * MPH:
            if self._speeding_since is None:
                self._speeding_since = w.t
            elif w.t - self._speeding_since > 1.0 and not self._speeding_flagged:
                self._speeding_flagged = True
                self._violate("speed", f"{ego.v / MPH:.0f} mph in a {limit / MPH:.0f} mph zone")
        else:
            self._speeding_since = None
            self._speeding_flagged = False
        # --- crosswalk yield
        corners = rect_poly(ego.x, ego.y, ego.h, ego.length, ego.width)
        yield_ok = True
        yield_txt = "No pedestrians in path"
        cw_radius = (self.rules.crosswalk_conflict_radius_m(ego.lane.width) if self.rules
                     else GENERIC_CROSSWALK_RADIUS_M)
        cw_stop = self.rules is not None and self.rules.crosswalk_mode() == "stop"
        if w.map.crosswalks:
            for cw in w.map.crosswalks_near(ego.x, ego.y, 45.0):
                cx = (cw.poly[0][0] + cw.poly[2][0]) / 2
                cy = (cw.poly[0][1] + cw.poly[2][1]) / 2
                if (cx - ego.x) ** 2 + (cy - ego.y) ** 2 > 25 ** 2:
                    continue
                on_cw = any(_point_in_poly(px, py, cw.poly) for px, py in corners) or _point_in_poly(ego.x, ego.y, cw.poly)
                if not on_cw or ego.v < 0.5:
                    continue
                for p in w.peds.values():
                    if p.crosswalk == cw.id and math.hypot(p.x - ego.x, p.y - ego.y) < cw_radius:
                        yield_ok = False
                        yield_txt = f"pedestrian #{p.id} in crosswalk"
                        key = (cw.id, p.id)
                        if key not in self._cw_flagged:
                            self._cw_flagged.add(key)
                            verb = "stop for" if cw_stop else "yield to"
                            self._violate("crosswalk", f"did not {verb} pedestrian #{p.id}")
        # --- cyclist passing clearance (3 ft ≈ 0.91 m)
        bike_txt = "No cyclists alongside"
        bike_ok = True
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        for v in w.vehicles.values():
            if v.kind != "bike":
                continue
            dx, dy = v.x - ego.x, v.y - ego.y
            along = dx * ch + dy * sh
            if abs(along) > (ego.length + v.length) / 2 + 0.5:
                continue
            lat = abs(-dx * sh + dy * ch)
            if lat > 6:
                continue
            clear = lat - ego.width / 2 - v.width / 2
            bike_txt = f"{clear:.1f} m to cyclist #{v.id}"
            if clear < self._bike_min_m and ego.v > 2.0 and abs(ego.v - v.v) > 1.0:
                bike_ok = False
                if v.id not in self._bike_flagged:
                    self._bike_flagged.add(v.id)
                    self._violate("bike-passing",
                                  f"passed cyclist #{v.id} with {clear:.2f} m (< {self._bike_short})")
        # --- following distance (advisory, not a violation)
        hw_txt, hw_ok = "Clear road", True
        if plan and plan.get("lead") is not None and plan.get("lead_gap") is not None and ego.v > 3:
            hw = plan["lead_gap"] / ego.v
            hw_ok = hw >= 1.0
            hw_txt = f"{hw:.1f} s to {plan['lead'].get('kind', 'agent')} #{plan['lead']['id']}"
        # --- signal text
        sig_txt, sig_ok = "No signal ahead", True
        if ego.route:
            nxt = lanes[ego.route[0]]
            if nxt.signal is not None and ego.lane.signal is None:
                col = w.signal_color(nxt)
                d = ego.lane.length - ego.s
                sig_txt = {"G": "Green", "Y": "Yellow", "R": "Red", "FY": "Flashing yellow arrow"}.get(col, col) + f" in {d:.0f} m"
                sig_ok = col != "R" or ego.v < 0.5 or d > ego.v * ego.v / (2 * 2.5)
        if ego.lane.signal is not None:
            sig_txt = "In intersection"
        self.checks = [
            {"name": "Traffic signal", "ok": sig_ok, "detail": sig_txt},
            {"name": "Speed limit", "ok": ego.v <= limit + 2 * MPH,
             "detail": f"{ego.v / MPH:.0f} / {limit / MPH:.0f} mph"},
            {"name": "Pedestrian stop" if cw_stop else "Pedestrian yield", "ok": yield_ok, "detail": yield_txt},
            {"name": self._bike_label, "ok": bike_ok, "detail": bike_txt},
            {"name": "Following distance", "ok": hw_ok, "detail": hw_txt},
            {"name": "Lane discipline", "ok": True,
             "detail": "Changing lanes" if ego.in_lane_change else "Centered in lane"},
        ]
        if self.rules is not None:
            self.checks.append(self._keep_right_check())

    # ------------------------------------------------------------ state-pack checks
    def _legal_turn_on_red(self, conn, prev) -> bool:
        """Right turn on red after a full stop at the line, where the state allows it.

        Left-on-red (one-way -> one-way) is never credited: the sim maps have no one-way streets.
        Local exceptions (e.g. New York City) are not modelled: the monitor does not know the city.
        """
        r = self.rules
        if conn.movement != "right" or not r.right_on_red_allowed():
            return False
        if r.right_on_red_requires_stop() is False:
            return True
        return self._stop_s is not None and prev.length - self._stop_s <= RTOR_STOP_WINDOW_M

    def _keep_right_check(self) -> dict:
        """Leftmost highway lane while not overtaking anything in the lane to its right.

        A violation is logged only where the state makes left-lane cruising ticketable, and only
        after KEEP_RIGHT_GRACE_S of continuous non-passing cruising above 15 mph.
        """
        w = self.world
        ego = w.ego
        r = self.rules
        rule = r.keep_right_rule()
        name = "Keep right" + (f" ({rule})" if rule else " (no state rule)")
        ln = ego.lane
        if not (is_highway(ln) and ln.left is None and ln.right is not None) or ego.in_lane_change:
            self._left_lane_since = None
            self._keep_right_flagged = False
            return {"name": name, "ok": True, "detail": "Not in the left lane"}
        passing = False
        for v in w.vehicles.values():
            if v.is_ego or v.lane.id != ln.right:
                continue
            if -10.0 < v.s - ego.s < 120.0 and v.v < ego.v + 0.5:
                passing = True
                break
        if passing or ego.v < 15 * MPH:
            self._left_lane_since = None
            return {"name": name, "ok": True,
                    "detail": "Left lane: passing" if passing else "Left lane: slow traffic"}
        if self._left_lane_since is None:
            self._left_lane_since = w.t
        dwell = w.t - self._left_lane_since
        ok = dwell <= KEEP_RIGHT_GRACE_S or rule is None
        if not ok and r.left_lane_camping_ticketable() and not self._keep_right_flagged:
            self._keep_right_flagged = True
            self._violate("keep-right", f"cruised {dwell:.0f} s in the left lane without passing "
                                        f"({r.cite('keep_right_except_to_pass') or self.state})")
        return {"name": name, "ok": ok, "detail": f"Left lane {dwell:.0f} s, not passing"}
