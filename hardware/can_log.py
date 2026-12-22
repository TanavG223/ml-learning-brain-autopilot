"""Reads what a car said on its CAN bus, from a recording. Read-only by construction.

There is no code here that builds, sends or replays a CAN message, no socket, no device handle: it takes files and
returns numbers (tests/test_shadow_mode.py checks that nothing in hardware/ or control/ can talk to a bus).

Signal layouts come from opendbc's DBC files; which signals mean speed, steering angle, throttle and brake on a given
car is in PROFILES. Logs: a comma2k19 segment, `candump -l` text, or CSV (time, address, bus, data hex).
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KMH = 1 / 3.6


# ------------------------------------------------------------------------------------------------ DBC
@dataclass(frozen=True)
class Signal:
    name: str
    start: int
    size: int
    little: bool
    signed: bool
    factor: float
    offset: float
    unit: str

    def bits(self):
        """(byte, bit in byte) from the most significant bit down."""
        if self.little:
            return [((self.start + k) // 8, (self.start + k) % 8) for k in range(self.size - 1, -1, -1)]
        out, byte, bit = [], self.start // 8, self.start % 8
        for _ in range(self.size):
            out.append((byte, bit))
            byte, bit = (byte + 1, 7) if bit == 0 else (byte, bit - 1)
        return out

    def decode(self, data):
        """data: (n, 8) uint8 -> physical values (n,)."""
        raw = np.zeros(len(data), np.int64)
        for byte, bit in self.bits():
            raw = (raw << 1) | ((data[:, byte] >> bit) & 1)
        if self.signed:
            raw = np.where(raw >> (self.size - 1) & 1, raw - (1 << self.size), raw)
        return raw * self.factor + self.offset


@dataclass(frozen=True)
class Message:
    address: int
    name: str
    size: int
    signals: dict


_BO = re.compile(r"^BO_ (\d+) (\w+)\s*: (\d+)")
_SG = re.compile(r'^\s+SG_ (\w+)\s*(?:M|m\d+)?\s*: (\d+)\|(\d+)@([01])([+-]) \(([^,]+),([^)]+)\) \[[^\]]*\] "([^"]*)"')


def parse_dbc(text) -> dict:
    """{message name: Message}"""
    out, cur = {}, None
    for line in text.splitlines():
        m = _BO.match(line)
        if m:
            cur = Message(int(m[1]) & 0x1FFFFFFF, m[2], int(m[3]), {})
            out[cur.name] = cur
            continue
        m = _SG.match(line)
        if m and cur is not None:
            cur.signals[m[1]] = Signal(m[1], int(m[2]), int(m[3]), m[4] == "1", m[5] == "-", float(m[6]), float(m[7]), m[8])
    if not out:
        raise ValueError("no messages in this DBC")
    return out


def load_dbc(name) -> dict:
    """A DBC file by path, or one of opendbc's by name (its generated ones included)."""
    p = Path(name)
    if p.suffix == ".dbc" and p.exists():
        return parse_dbc(p.read_text())
    import opendbc
    f = Path(opendbc.DBC_PATH) / f"{name}.dbc"
    if f.exists():
        return parse_dbc(f.read_text())
    gen = opendbc.get_generated_dbcs()
    if name not in gen:
        raise KeyError(f"opendbc has no {name!r}")
    return parse_dbc(gen[name])


# ------------------------------------------------------------------------------------------------ logs
@dataclass
class CanLog:
    t: np.ndarray        # s
    address: np.ndarray
    bus: np.ndarray
    data: np.ndarray     # (n, 8) uint8, padded with zeros

    def pick(self, address, bus=None):
        m = self.address == address
        if bus is not None:
            m &= self.bus == bus
        return self.t[m], self.data[m]


def _pad(rows):
    out = np.zeros((len(rows), 8), np.uint8)
    for i, b in enumerate(rows):
        out[i, :min(len(b), 8)] = np.frombuffer(b[:8], np.uint8)
    return out


def read_comma2k19(segment) -> CanLog:
    d = Path(segment) / "processed_log" / "CAN" / "raw_can"
    a = {}
    for k in ("t", "address", "src", "data"):
        with open(d / k, "rb") as f:
            a[k] = np.load(f, allow_pickle=False)
    raw = a["data"].astype("S8")
    return CanLog(a["t"], a["address"].astype(int), a["src"].astype(int), np.frombuffer(raw.tobytes(), np.uint8).reshape(-1, 8))


_DUMP = re.compile(r"^\((\d+\.\d+)\)\s+(\S+)\s+([0-9A-Fa-f]+)#([0-9A-Fa-f]*)")


def read_candump(path) -> CanLog:
    t, a, b, d, buses = [], [], [], [], {}
    for line in Path(path).read_text().splitlines():
        m = _DUMP.match(line.strip())
        if m:
            t.append(float(m[1]))
            b.append(buses.setdefault(m[2], len(buses)))
            a.append(int(m[3], 16))
            d.append(bytes.fromhex(m[4]))
    return CanLog(np.array(t), np.array(a, int), np.array(b, int), _pad(d))


def read_csv(path) -> CanLog:
    t, a, b, d = [], [], [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            r = {k.strip().lower(): v.strip() for k, v in r.items()}
            t.append(float(r["time"]))
            a.append(int(r.get("address") or r["addr"], 0))
            b.append(int(r.get("bus") or 0))
            d.append(bytes.fromhex(r["data"].removeprefix("0x")))
    return CanLog(np.array(t), np.array(a, int), np.array(b, int), _pad(d))


# ------------------------------------------------------------------------------------------------ cars
# quantity -> [(message, signal, scale)], added up (mean for "mean:" ones). Units after scaling: m/s, deg (left +),
# share of the pedal 0..1, 0/1
PROFILES = {
    "toyota_2017": {
        "dbc": "toyota_new_mc_pt_generated", "bus": 0, "wheelbase": 2.66, "steer_ratio": 16.0,
        "speed": ("mean", [("WHEEL_SPEEDS", f"WHEEL_SPEED_{w}", KMH) for w in ("FL", "FR", "RL", "RR")]),
        "steer_deg": ("sum", [("STEER_ANGLE_SENSOR", "STEER_ANGLE", 1.0), ("STEER_ANGLE_SENSOR", "STEER_FRACTION", 1.0)]),
        "throttle": ("sum", [("GAS_PEDAL", "GAS_PEDAL", 0.01)]),
        "brake": ("sum", [("BRAKE_MODULE", "BRAKE_PRESSED", 1.0)]),
        "cruise": ("sum", [("PCM_CRUISE", "CRUISE_ACTIVE", 1.0)]),
        "turn": ("sum", [("BLINKERS_STATE", "TURN_SIGNALS", 1.0)]),   # 1 left, 2 right, 3 none
    },
    "honda_civic_2016": {
        "dbc": "honda_civic_touring_2016_can_generated", "bus": 0, "wheelbase": 2.70, "steer_ratio": 15.38,
        "speed": ("mean", [("WHEEL_SPEEDS", f"WHEEL_SPEED_{w}", KMH) for w in ("FL", "FR", "RL", "RR")]),
        "steer_deg": ("sum", [("STEERING_SENSORS", "STEER_ANGLE", 1.0)]),
        "throttle": ("sum", [("POWERTRAIN_DATA", "PEDAL_GAS", 1 / 255)]),
        "brake": ("sum", [("POWERTRAIN_DATA", "BRAKE_PRESSED", 1.0)]),
    },
}
NEEDED = ("speed", "steer_deg", "throttle", "brake")


def guess_profile(log: CanLog) -> str:
    """The profile whose needed messages are all in this log."""
    have = set(np.unique(log.address).tolist())
    best = None
    for name, p in PROFILES.items():
        try:
            dbc = load_dbc(p["dbc"])
        except KeyError:
            continue
        n = sum(all(dbc[m].address in have for m, _, _ in p[q][1]) for q in NEEDED)
        if best is None or n > best[0]:
            best = (n, name)
    if best is None or best[0] < len(NEEDED):
        raise ValueError("no car profile fits this log: add one to hardware/can_log.py PROFILES")
    return best[1]


def decode(log: CanLog, profile=None) -> dict:
    """{quantity: (t, values)} at the rate the car sent each."""
    p = PROFILES[profile or guess_profile(log)]
    dbc = load_dbc(p["dbc"])
    out = {}
    for q, spec in p.items():
        if not isinstance(spec, tuple):
            continue
        how, parts = spec
        t0, acc = None, []
        for msg, sig, k in parts:
            if msg not in dbc or sig not in dbc[msg].signals:
                continue
            t, data = log.pick(dbc[msg].address, p["bus"])
            if not len(t):
                continue
            acc.append(dbc[msg].signals[sig].decode(data) * k)
            t0 = t
        if acc:
            out[q] = (t0, np.mean(acc, 0) if how == "mean" else np.sum(acc, 0))
    missing = [q for q in NEEDED if q not in out]
    if missing:
        raise ValueError(f"this log has no {', '.join(missing)}")
    return out


def vehicle_state(log: CanLog, profile=None, hz=20.0) -> dict:
    """Speed (m/s), steering wheel angle (deg, + left), throttle and brake on one common clock, plus `accel` from the
    wheel speeds (smoothed over 0.3 s)."""
    raw = decode(log, profile)
    t = np.arange(max(v[0][0] for v in raw.values() if len(v[0]) > 1), min(v[0][-1] for v in raw.values() if len(v[0]) > 1), 1 / hz)
    out = {"t": t, "profile": profile or guess_profile(log)}
    for q, (tq, v) in raw.items():
        step = q in ("brake", "cruise", "turn")
        out[q] = v[np.clip(np.searchsorted(tq, t, "right") - 1, 0, len(v) - 1)] if step else np.interp(t, tq, v)
    k = max(3, int(0.3 * hz) | 1)
    win = np.hanning(k + 2)[1:-1]
    v = np.convolve(np.pad(out["speed"], k // 2, "edge"), win / win.sum(), "valid")
    out["accel_wheels"] = np.gradient(v, t)
    return out
