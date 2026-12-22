"""What the brain holds about road users, rebuilt every frame from the sensor frame (plain data).

`Vehicle`, `Ped` and `Actor` are the brain's own track types — what a camera stack can tell about another
road user and nothing else (no route, no plan, no driver parameters: asking for one raises
AttributeError, exactly like asking a camera). `EgoCar` is the car's own state as its own sensors and
localisation report it; what the brain *does* with the car is recorded on it as commands
(`EgoCar.commands`), which leave the brain in its output message — never as a write into the simulator.
"""
from __future__ import annotations

import math


class _Obs:
    """Plain attribute bag: fields are exactly the ones the frame gave."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class Vehicle(_Obs):
    """Another vehicle as seen: pose, speed, size, lamps, the lane it appears to be in (map-matched)."""

    @property
    def in_lane_change(self) -> bool:
        return self.lc_T > 0.0


class Ped(_Obs):
    """A person (or an animal, `flags` says what it looks like) as seen."""


class Actor(_Obs):
    """An off-lane road user (wrong-way driver, darting child, debris, deer) as seen."""


# neutral values a camera-made vehicle observation carries (the behaviour-side fields it cannot know)
VEH_NEUTRAL = dict(
    lc_d0=0.0, lc_t=0.0, lc_T=0.0, d_bias=0.0, next_lc_check=0.0, signal_habit=0.0, lc_yaw=0.0,
    lc_dir=None, target_exit=None, blinker_stuck=None, pending_lc=None, lc_last_dir=None,
    runner="", turn_sig_for="", last_lane_id="", cutin=False, is_ego=False, dead=False, scripted=False,
    brake_until=-1.0, stall_until=-1.0, yield_until=-1.0, yield_cool=-1.0, yield_for=-1, sig_for=-1,
    sig_until=-1.0, blink_on=None, lc_last=-1e9, hard_brake_t=-1e9, blink_t=-1e9)
PED_NEUTRAL = dict(node="", waypoints=(), target_node=None, edge=None, alt_node=None, late=False, reckless=False,
                   dead=False, jaywalk_p=0.0, blocked_since=0.0, legs_left=0, detours=0, tick_try=0,
                   gate_since=-1.0, room_for=-1, room_t=-1e9)
ACT_NEUTRAL = dict(path=None, s=0.0, d=0.0, dead=False, is_ego=False)


class EgoCar(Vehicle):
    """The car itself, from its own sensors. Lane changes are started here (the brain needs the new
    reference lane at once, as the car does) and the same request is sent out as a command."""

    def __init__(self, lanes, **kw):
        super().__init__(**kw)
        self._lanes = lanes
        self.commands = []  # (name, args) in the order the brain issued them

    @property
    def in_lane_change(self) -> bool:
        return self.lc_T > 0.0

    def _onto(self, nb, d_guess):
        x0, y0, h0 = self.lane.poly.at(min(max(self.s, 0.0), self.lane.length))
        px = float(x0) + self.d * math.sin(float(h0))
        py = float(y0) - self.d * math.cos(float(h0))
        s_new, lat = nb.poly.project(px, py)
        s_ratio = self.s * nb.length / max(self.lane.length, 1e-6)
        if abs(s_new - s_ratio) > 15.0 or abs(lat - d_guess) > 3.0:
            return s_ratio, d_guess
        return s_new, lat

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
        self.commands.append(("start_lane_change", (direction, duration)))
        return True

    def abort_lane_change(self, lanes: dict, duration: float) -> bool:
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
        self.commands.append(("abort_lane_change", (duration,)))
        return True

    def retime_lane_change(self, d0: float, t: float, T: float):
        """Finish the lane change we are in on a new schedule (an emergency: the rest of the way, fast)."""
        self.lc_d0, self.lc_t, self.lc_T = d0, t, T
        self.commands.append(("retime_lane_change", (d0, t, T)))
