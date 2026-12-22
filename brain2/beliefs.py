"""Beliefs the brain learns from what it *sees* other road users do — and revises when it was wrong.

Each belief starts as a textbook prior ("drivers signal before changing lanes"), stated as a number.
While driving, the behaviour model (planner/agent_model.py) reports visible outcomes — a blinker came
on, did the car then move over? a car braked hard for no reason, did it do it again? — and they are
counted in the vault. ``refresh()`` turns the counts into a posterior; when the evidence clearly
contradicts what the current note says (the stated value is outside the 90% credible interval, with
enough observations), the old note is kept but marked *superseded* and a new note with the corrected
value replaces it. The planner reads the current value (``value(key)``) — so what it learned on the
road changes how much it trusts the same cue next time.

No belief reads simulator internals: only blinkers, lanes, speeds — the same things a camera sees.

Reads are a per-process snapshot (so one run is reproducible); torture/exam runs pin the snapshot via
FSD_BRAIN2_SNAPSHOT so every worker drives with the same knowledge.
"""
from __future__ import annotations

import json
import math
import os
import threading

from .store import store, writes_enabled

BELIEFS = {
    "blinker_then_lc": dict(
        prior=0.95, n0=6.0, min_n=25,
        claim="A car with its turn signal on (not at a turn) moves over within 5 s",
        unit="%", used_by="planner/predict.py: weight of the 'signalling' prediction for that car"),
    "lc_signalled": dict(
        prior=0.95, n0=6.0, min_n=25,
        claim="Drivers turn their signal on before changing lanes",
        unit="%", used_by="knowledge: an unsignalled lane change is not rare — watch the drift, not the lamp"),
    "hardbrake_repeat": dict(
        prior=0.10, n0=6.0, min_n=12,
        claim="A driver who brakes hard for no reason does it again within 30 s",
        unit="%", used_by="planner/predict.py: weight of the 'may brake-check again' prediction"),
    "weaver_lc_unsignalled": dict(
        prior=0.30, n0=6.0, min_n=12,
        claim="A car seen weaving changes lanes without signalling",
        unit="%", used_by="knowledge: weaving cars get a wider berth"),
    "ped_lurch_repeat": dict(
        prior=0.15, n0=6.0, min_n=10,
        claim="A pedestrian/cyclist who lurched suddenly does it again within 20 s",
        unit="%", used_by="knowledge: risk score of pedestrians"),
}

_lock = threading.Lock()
_buf: dict[str, list[float]] = {}  # key -> [yes, no]
_samples: dict[str, list[float]] = {}
_snapshot: dict | None = None


# ------------------------------------------------------------------ reading (planner side)
def _load_snapshot() -> dict:
    global _snapshot
    if _snapshot is not None:
        return _snapshot
    snap = {}
    env = os.environ.get("FSD_BRAIN2_SNAPSHOT")
    if env:
        try:
            snap = json.loads(env)
        except json.JSONDecodeError:
            snap = {}
    elif os.environ.get("FSD_BRAIN2_READ", "1") != "0":
        try:
            snap = current_values()
        except Exception:  # noqa: BLE001 - no vault yet: priors
            snap = {}
    _snapshot = snap
    return snap


def value(key: str) -> float:
    """What the brain currently believes (posterior mean), or the prior if it has not learned yet."""
    v = _load_snapshot().get(key)
    return float(v) if v is not None else float(BELIEFS[key]["prior"])


def reset_snapshot():
    global _snapshot
    _snapshot = None


def current_values() -> dict:
    s = store()
    out = {}
    for key in BELIEFS:
        cur = s.meta(f"belief:{key}")
        if cur:
            out[key] = cur["value"]
    return out


# ------------------------------------------------------------------ evidence (observer side)
def observe(key: str, yes: bool, sample: float | None = None):
    if key not in BELIEFS:
        return
    with _lock:
        b = _buf.setdefault(key, [0.0, 0.0])
        b[0 if yes else 1] += 1.0
        if sample is not None:
            _samples.setdefault(key, []).append(round(float(sample), 2))


def pending() -> int:
    with _lock:
        return int(sum(a + b for a, b in _buf.values()))


def flush():
    """Write buffered observations to the vault (cheap; call every few seconds)."""
    if not writes_enabled():
        with _lock:
            _buf.clear()
            _samples.clear()
        return
    with _lock:
        buf, smp = dict(_buf), dict(_samples)
        _buf.clear()
        _samples.clear()
    if not buf:
        return
    s = store()
    for k, (y, n) in buf.items():
        s.count(f"belief:{k}", y, n, {"samples": smp.get(k, [])} if smp.get(k) else None)


# ------------------------------------------------------------------ learning: counts -> notes
def _beta_interval(a: float, b: float, z: float = 1.645):
    m = a / (a + b)
    sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    return m, max(0.0, m - z * sd), min(1.0, m + z * sd)


def refresh(reason_src: str = "driving") -> list[str]:
    """Recompute every belief from its evidence; override notes the evidence contradicts.
    Returns human-readable lines for what changed."""
    s = store()
    counts = s.counts()
    changed = []
    s.upsert("hub:beliefs", "hub", "What I believe about other road users",
             "Beliefs learned from watching traffic. Each starts from a textbook prior and is **overridden** "
             "when what I actually see contradicts it. Superseded beliefs stay linked so the history is visible.")
    for key, B in BELIEFS.items():
        cur = s.meta(f"belief:{key}")
        if cur is None:
            cur = {"version": 0, "stated": B["prior"], "value": B["prior"]}
            nid = f"belief:{key}:v0"
            s.upsert(nid, "belief", f"{B['claim']}: {B['prior']:.0%} (textbook prior)",
                     f"**Prior** — what the rulebook/textbook says before I've seen anything.\n\n"
                     f"Used by: {B['used_by']}", {"key": key, "version": 0, "stated": B["prior"], "n": 0,
                                                   "tag": "prior"},
                     confidence=0.3, reason="initial prior")
            s.link(nid, "hub:beliefs", "part_of")
            s.meta(f"belief:{key}", cur)
        c = counts.get(f"belief:{key}", {"yes": 0.0, "no": 0.0, "extra": {}})
        y, n = c["yes"], c["no"]
        a = B["prior"] * B["n0"] + y
        b = (1 - B["prior"]) * B["n0"] + n
        mean, lo, hi = _beta_interval(a, b)
        nobs = y + n
        nid = f"belief:{key}:v{cur['version']}"
        stated = cur["stated"]
        conf = min(0.99, 1.0 - (hi - lo))
        smp = c["extra"].get("samples") or []
        extra_txt = ""
        if smp:
            ss = sorted(smp)
            extra_txt = (f"\n\nLead time (signal on → moved over): median {ss[len(ss) // 2]:.1f} s, "
                         f"90% within {ss[int(0.9 * (len(ss) - 1))]:.1f} s  (n={len(ss)})")
        body = (f"**Evidence:** {int(y)} yes / {int(n)} no ({int(nobs)} observations)\n\n"
                f"Posterior {mean:.0%} (90% interval {lo:.0%}–{hi:.0%})\n\nUsed by: {B['used_by']}{extra_txt}")
        if nobs >= B["min_n"] and not (lo <= stated <= hi) and abs(mean - stated) > 0.04:
            v = cur["version"] + 1
            new_id = f"belief:{key}:v{v}"
            why = (f"I believed {stated:.0%}, but over {int(nobs)} observations it happened {mean:.0%} "
                   f"of the time (90% interval {lo:.0%}–{hi:.0%}) — overriding the old belief")
            s.upsert(new_id, "belief", f"{B['claim']}: {mean:.0%} (learned, v{v})", body + f"\n\n> {why}",
                     {"key": key, "version": v, "stated": mean, "n": nobs, "lo": lo, "hi": hi, "tag": "learned"},
                     confidence=conf, reason=f"learned from {reason_src}")
            s.link(new_id, "hub:beliefs", "part_of")
            s.supersede(nid, new_id, why)
            cur = {"version": v, "stated": mean, "value": mean}
            changed.append(f"OVERRIDE {key}: {stated:.0%} → {mean:.0%} (n={int(nobs)})")
        else:
            old = s.get(nid)
            if old is not None:
                s.upsert(nid, "belief", old["title"], body, {"n": nobs, "lo": lo, "hi": hi, "posterior": mean},
                         confidence=conf if nobs >= 5 else old["confidence"], reason=f"more evidence from {reason_src}")
            cur["value"] = mean
        s.meta(f"belief:{key}", cur)
    return changed
