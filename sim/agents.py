"""Agent state: lane-following vehicles (cars, trucks, buses, bikes, ego) and pedestrians."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .geometry import smoothstep5
from .roadmap import Lane

DIMS = {  # length, width
    "car": (4.6, 1.85),
    "truck": (9.5, 2.5),
    "bus": (12.0, 2.55),
    "bike": (1.8, 0.65),
    "moto": (2.2, 0.8),
    "ped": (0.45, 0.6),
    "child": (0.35, 0.45),
    "debris": (1.2, 1.0),
}


@dataclass(eq=False, slots=True)
class Vehicle:
    id: int
    kind: str
    lane: Lane
    s: float
    v: float
    length: float = 4.6
    width: float = 1.85
    a: float = 0.0
    a_cmd: float = 0.0
    # lateral (Frenet) offset from lane centre, +right; used during lane changes
    d: float = 0.0
    d_dot: float = 0.0
    lc_d0: float = 0.0
    lc_t: float = 0.0
    lc_T: float = 0.0
    lc_dir: str | None = None
    d_bias: float = 0.0  # in-lane lateral offset target (+right): an evasive nudge away from a threat
    # how far the body is turned off the lane (+ = nose to the right) while it steers across it: the front
    # axle is what `d` places, the rest of the vehicle follows it round (see _follow_front; never the ego)
    lc_yaw: float = 0.0
    route: list = field(default_factory=list)  # upcoming lane ids
    # IDM / MOBIL parameters
    v0: float = 13.0
    T: float = 1.4
    amax: float = 1.6
    bcomf: float = 2.2
    s0: float = 2.5
    politeness: float = 0.3
    # behaviour
    runner: str = ""  # "", "late" (treats fresh red as yellow), "reckless" (ignores red)
    cutin: bool = False
    target_exit: int | None = None
    brake_until: float = -1.0
    stall_until: float = -1.0
    crashed_at: float = -1.0
    stopped_since: float = -1.0
    stop_lane: str = ""  # lane at whose end (stop line) this vehicle last came to a stop, and when:
    stop_t: float = -1.0  # at a stop sign that is its place in the queue
    next_lc_check: float = 0.0
    is_ego: bool = False
    dead: bool = False
    flags: set = field(default_factory=set)
    x: float = 0.0
    y: float = 0.0
    h: float = 0.0
    # signal remembered when crossing a stop line (for law monitors)
    last_lane_id: str = ""
    # scenario-controlled: skip NPC logic (a scenario script sets a_cmd / lane changes)
    scripted: bool = False
    # turn signals: what other drivers can see. Habit = probability this driver signals a manoeuvre.
    blinker: str | None = None  # "left" | "right" | None  (observable)
    signal_habit: float = 0.9
    blinker_stuck: str | None = None  # forgot to cancel it
    pending_lc: tuple | None = None  # (dir, start_t, duration, give_up_t) — signalled, not yet moving
    turn_sig_for: str = ""
    # letting a vehicle that stands in the junction go first: its id, until when, and no repeat before
    yield_for: int = -1
    yield_until: float = -1.0
    yield_cool: float = -1.0
    held_id: int = -1  # what this driver is stopping / following for right now (World._npc_decide)
    backed: float = 0.0  # metres it has backed up to let a turning bus / truck round (World._backs_for)
    squeeze_t: float = -1.0  # last tick it was edging past something standing beside it (World._clears)
    # what this driver is doing about a neighbour's turn signal: whom it is leaving room for, and until
    # when its patience lasts (after that it takes no notice of that vehicle for a while)
    sig_for: int = -1
    sig_until: float = -1.0
    blink_on: str | None = None  # the indicator as it was at the last step, and since when it shows that
    blink_t: float = -1e9
    lc_last: float = -1e9  # last time this vehicle was in a lane change (who moved into whom, after a crash)
    lc_last_dir: str | None = None  # ...and which way that lane change went
    hard_brake_t: float = -1e9  # last time it braked hard (below -4 m/s²)
    # driver in the loop: how often (s) it takes a fresh look at what is ahead, and the picture it is
    # acting on in between: [t taken in, leader id, gap carried forward, leader speed then, t carried to]
    react: float = 0.0
    seen_lead: list | None = None
    # weather habits currently applied to v0 / T, and how bad the weather was when they were set (they
    # are set again when it has changed)
    wx_fv: float = 1.0
    wx_fT: float = 1.0
    wx_bad: float = 0.0

    def _lane_pt(self, s, lanes=None):
        """Point on the path at s (this lane's frame): past the end it follows the lane we are about to
        take, before the start the lane we came from (so a bus's body doesn't snap when its centre moves
        onto a turn); straight extension only when that lane isn't known."""
        lane = self.lane
        L = lane.length
        if lanes is not None:
            if s > L and self.route:
                nxt = lanes.get(self.route[0])
                if nxt is not None and nxt.id in lane.successors and s - L <= nxt.length:
                    lane, s = nxt, s - L
                    L = lane.length
            elif s < 0.0 and self.last_lane_id:
                prv = lanes.get(self.last_lane_id)
                if prv is not None and lane.id in prv.successors and -s <= prv.length:
                    lane, s = prv, prv.length + s
                    L = lane.length
        sc = min(max(s, 0.0), L)
        x, y, h = lane.poly.at(sc)
        x, y, h = float(x), float(y), float(h)
        ex = s - sc
        if ex:
            x += ex * math.cos(h)
            y += ex * math.sin(h)
        return x, y, h

    def update_pose(self, lanes=None):
        if self.length > 6.0:
            # long vehicles: both axles stay on the path and the body lies on the chord between them
            # (rear off-tracks *inside* the turn, like a real bus/truck) — not a box rotated about its
            # centre, which would swing its tail out into the next lane
            half = 0.5 * self.length - 1.0
            xr, yr, _ = self._lane_pt(self.s - half, lanes)
            xf, yf, _ = self._lane_pt(self.s + half, lanes)
            x, y = 0.5 * (xr + xf), 0.5 * (yr + yf)
            h = math.atan2(yf - yr, xf - xr)
        else:
            x, y, h = self.lane.poly.at(self.s)
            x = float(x)
            y = float(y)
            h = float(h)
        if self.is_ego or self.length <= 2.5:
            # the ego (its planner steers it) and bicycles: the centre is `d` off the lane, turned the way
            # it is moving
            if self.d != 0.0:
                x += self.d * math.sin(h)
                y -= self.d * math.cos(h)
                h -= math.atan2(self.d_dot, max(self.v, 1.0))
        elif self.d != 0.0 or self.lc_yaw != 0.0:
            # everyone else is a steered vehicle: `d` is where its front axle is, and the body trails
            # that at its own angle (lc_yaw) — the nose goes into the new lane first and the rear is
            # pulled in after it; nothing swings out the other way, nothing overshoots the lane
            half = 0.5 * self.length - 1.0
            h1 = h - self.lc_yaw
            x += self.d * math.sin(h) + half * (math.cos(h) - math.cos(h1))
            y += -self.d * math.cos(h) + half * (math.sin(h) - math.sin(h1))
            h = h1
        self.x, self.y, self.h = x, y, h

    def _onto(self, nb, d_guess):
        """(s, d) on lane nb of the exact spot we are at now (projection), so switching the reference lane
        never moves the car. Falls back to proportional s if the projection lands somewhere implausible."""
        x0, y0, h0 = self.lane.poly.at(min(max(self.s, 0.0), self.lane.length))
        px = float(x0) + self.d * math.sin(float(h0))
        py = float(y0) - self.d * math.cos(float(h0))
        s_new, lat = nb.poly.project(px, py)
        s_ratio = self.s * nb.length / max(self.lane.length, 1e-6)
        if abs(s_new - s_ratio) > 15.0 or abs(lat - d_guess) > 3.0:
            return s_ratio, d_guess
        return s_new, lat

    @property
    def in_lane_change(self) -> bool:
        return self.lc_T > 0.0

    def start_lane_change(self, direction: str, lanes: dict, duration: float) -> bool:
        nb_id = self.lane.left if direction == "left" else self.lane.right
        if not nb_id or self.in_lane_change:
            return False
        nb = lanes[nb_id]
        sep = (self.lane.width + nb.width) / 2.0
        self.s, self.d = self._onto(nb, self.d + (sep if direction == "left" else -sep))
        self.lc_d0 = self.d
        self.lc_t = 0.0
        self.lc_T = duration
        self.lc_dir = direction
        self.lane = nb
        self.route = []
        return True

    def abort_lane_change(self, lanes: dict, duration: float) -> bool:
        """Steer back into the lane we came from (the lane change turned out unsafe half-way)."""
        if not self.in_lane_change or self.lc_dir not in ("left", "right"):
            return False
        back_id = self.lane.right if self.lc_dir == "left" else self.lane.left
        if not back_id:
            return False
        back = lanes[back_id]
        sep = (self.lane.width + back.width) / 2.0
        self.s, self.d = self._onto(back, self.d - sep if self.lc_dir == "left" else self.d + sep)
        self.lc_d0 = self.d
        self.lc_t = 0.0
        self.lc_T = duration
        self.lc_dir = "right" if self.lc_dir == "left" else "left"
        self.lane = back
        self.route = []
        return True

    def cancel_lane_change(self, lanes: dict) -> bool:
        """Not going after all, before the car has moved over at all: it is simply back in its lane."""
        if not self.in_lane_change or self.lc_dir not in ("left", "right"):
            return False
        back_id = self.lane.right if self.lc_dir == "left" else self.lane.left
        if not back_id:
            return False
        back = lanes[back_id]
        sep = (self.lane.width + back.width) / 2.0
        self.s, self.d = self._onto(back, self.d - sep if self.lc_dir == "left" else self.d + sep)
        self.lane = back
        self.lc_t = self.lc_T = self.d_dot = 0.0
        self.lc_dir = None
        self.route = []
        return True

    def _follow_front(self, dt: float):
        """The body follows its front axle (how a steered vehicle moves): the front wheels go where they
        are pointed and the rear axle is pulled along behind them, it never moves sideways by itself.
        So a car pulling out turns only as fast as it rolls, its tail does not swing out, and a bus
        finishing a lane change brings its rear in after the front instead of overshooting with its
        nose. Standing still it stays at whatever angle it stopped at."""
        ds = self.v * dt
        if ds <= 0.0:
            return
        th = math.atan2(self.d_dot, max(self.v, 0.3))  # the way the front axle is travelling, off the lane
        self.lc_yaw += ds / (self.length - 2.0) * math.sin(th - self.lc_yaw)
        if self.d_dot == 0.0 and abs(self.lc_yaw) < 2e-3:
            self.lc_yaw = 0.0

    def side_speed(self) -> float:
        """Sideways speed of the middle of the body (+right), as anyone watching it sees it: the rear axle
        goes where the body points, and the middle swings round it with the nose."""
        if self.is_ego or self.length <= 2.5:
            return self.d_dot
        psi = self.lc_yaw
        turn = self.v / (self.length - 2.0) * math.sin(math.atan2(self.d_dot, max(self.v, 0.3)) - psi)
        return self.v * math.sin(psi) + (0.5 * self.length - 1.0) * math.cos(psi) * turn

    def step_lateral(self, dt: float):
        self._step_lateral(dt)
        if (self.lc_yaw != 0.0 or self.d_dot != 0.0) and not self.is_ego and self.length > 2.5:
            self._follow_front(dt)

    def _step_lateral(self, dt: float):
        if self.lc_T > 0.0:
            # lateral motion needs forward motion (steering geometry): below ~3 m/s the change slows
            # down, at a standstill it pauses — no sliding sideways while stopped
            m = min(1.0, max(self.v, 0.0) / 3.0)
            # ...and sideways speed is bounded by steering geometry (≤ ~27° off the lane: 0.5·v) — a
            # crawling car can't crab across a lane faster than it rolls forward
            t0 = self.lc_t / self.lc_T
            slope = abs(self.lc_d0) * 30.0 * t0 * t0 * (1.0 - t0) ** 2 / self.lc_T
            cap = 0.5 * max(self.v, 0.0)
            if slope * m > cap and slope > 0.0:
                m = cap / slope
            self.lc_t += dt * m
            tau = self.lc_t / self.lc_T
            if tau >= 1.0:
                self.d = 0.0
                self.d_dot = 0.0
                self.lc_T = 0.0
                self.lc_dir = None
                if self.blinker and not self.is_ego:
                    self.blinker = self.blinker_stuck
            else:
                nd = self.lc_d0 * (1.0 - float(smoothstep5(tau)))
                self.d_dot = (nd - self.d) / dt
                self.d = nd
        elif self.d_bias != 0.0 or self.d != 0.0:
            # in-lane nudge toward d_bias (and back to the centre afterwards); steering needs speed
            err = self.d_bias - self.d
            # sideways speed is bounded by steering geometry: ~14° off the lane at most (0.25·v), so a
            # car crawling at 1 m/s can't slide 1 m/s sideways and swing its nose 40° into the next car
            # (swinging out round something standing in the lane is a deliberate turn of the wheel: ~22°)
            big = max(abs(self.d_bias), abs(self.d)) > 1.0
            rate = min(2.2, (0.4 if big else 0.25) * max(self.v, 0.0))
            step = max(-rate * dt, min(rate * dt, err * min(1.0, dt / 0.15)))
            if abs(err) < 0.005:
                step = err
            self.d_dot = step / dt
            self.d += step


@dataclass(eq=False, slots=True)
class Ped:
    id: int
    x: float
    y: float
    node: str
    speed: float = 1.35
    v: float = 0.0
    h: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    length: float = 0.45
    width: float = 0.6
    waypoints: list = field(default_factory=list)  # [(x, y, tag)]
    target_node: str | None = None
    edge: tuple | None = None  # (from, to, info) currently traversing
    waiting: str = ""  # "" | "signal" | "gap"
    late: bool = False  # starts crossing during flashing don't-walk
    reckless: bool = False  # jaywalks / crosses without checking traffic
    jaywalk_p: float = 0.0
    legs_left: int = 8
    crosswalk: str | None = None  # crosswalk id while crossing
    crashed_at: float = -1.0
    dead: bool = False
    flags: set = field(default_factory=set)
    blocked_since: float = 0.0  # waiting for a stopped vehicle in the way
    detours: int = 0  # times stepped round one
    tick_try: int = 0  # next tick to look for a way round a stopped car
    z: float = 0.0  # height of the walkway under them (bridges); follows the waypoints
    gate_since: float = -1.0  # waiting at the kerb for a gap since (patience runs out)
    alt_node: str | None = None  # the other end of a crossing given up on (tried next if the way back is shut too)
    room_for: int = -1  # the turning bus / truck this person on the pavement is keeping back from
    room_t: float = -1e9  # ...and when its body last had them in its way


@dataclass(eq=False, slots=True)
class Actor:
    """Free-path scripted agent (wrong-way driver, crossover, darting ped, debris...).

    Not bound to the lane graph. A scenario moves it along `path` (a Polyline) with speed `v`
    and optional lateral offset `d` (+right). Prediction treats it as unknown: constant velocity /
    constant turn rate only — the planner never sees the script.
    """
    id: int
    kind: str  # car | truck | bike | ped | child | debris
    path: object  # Polyline
    s: float
    v: float
    length: float = 4.6
    width: float = 1.85
    a: float = 0.0
    a_cmd: float = 0.0
    d: float = 0.0
    d_rate: float = 0.0
    x: float = 0.0
    y: float = 0.0
    h: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0
    crashed_at: float = -1.0
    dead: bool = False
    is_ego: bool = False
    flags: set = field(default_factory=set)
    # the grade level / deck height it is on (World._actor_deck), and where that was last read
    lvl: int | None = None
    zc: float | None = None
    lvl_xy: tuple | None = None

    def update_pose(self, dt: float = 0.0):
        px, py, ph = self.x, self.y, self.h
        x, y, h = self.path.at(self.s)
        x, y, h = float(x), float(y), float(h)
        if self.d != 0.0 or self.d_rate != 0.0:
            x += self.d * math.sin(h)
            y -= self.d * math.cos(h)
            h -= math.atan2(self.d_rate, max(self.v, 1.0))
        self.x, self.y, self.h = x, y, h
        if dt > 0:
            self.vx = (x - px) / dt
            self.vy = (y - py) / dt
            dh = (h - ph + math.pi) % (2 * math.pi) - math.pi
            self.yaw_rate = 0.7 * self.yaw_rate + 0.3 * dh / dt
        else:
            self.vx = self.v * math.cos(h)
            self.vy = self.v * math.sin(h)
