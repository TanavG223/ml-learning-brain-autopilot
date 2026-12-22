"""Road-condition awareness for the ego brain — inferred, never told.

Two independent sources, fused:

* **Camera scene cues** (what the 4 cameras see: wet sheen / spray / snow cover / haze, and how far
  out things are still detected) → a *prior* on grip and an estimate of visibility. Classification
  is noisy and lags, like a real road-condition classifier.
* **The car's own response** (IMU / wheel-slip): every time we brake or accelerate firmly the slip
  measurement says how much grip there is; and if we command more braking than we get, the tyres
  are at their limit — that is a hard, immediate measurement (black ice, standing water).

The prior per cue class is *learned*: after each drive the slip measurements update the belief
"what grip does a road that looks like this have?" (stored in the 2nd brain), so the next drive in
the rain starts from experience instead of a hand-set table.

Output is a few continuous quantities the planner scales by — grip it can count on (a conservative
lower bound), visibility, perception noise — never a "rain mode" switch.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

G = 9.81
BELIEF_FILE = Path(__file__).resolve().parent.parent / "brain2" / "vault" / "grip_beliefs.json"

# starting beliefs before any experience (deliberately vague: sd 0.2)
DEFAULT_PRIOR = {"dry": (0.97, 0.05), "damp": (0.85, 0.12), "wet": (0.70, 0.2), "snow": (0.40, 0.2)}


def load_beliefs() -> dict:
    try:
        d = json.loads(BELIEF_FILE.read_text())
        return {k: (float(v["mean"]), float(v["sd"]), int(v.get("n_drives", 0))) for k, v in d.items()}
    except Exception:
        return {k: (m, s, 0) for k, (m, s) in DEFAULT_PRIOR.items()}


def save_beliefs(drives: list):
    """drives: one dict per drive, cue -> list of slip-measured mu values. Folds them into the stored
    belief *robustly*: each drive contributes its median (single slip readings are very noisy, and
    puddles / ice patches are local), the belief's spread is the spread *between drives* (how much
    roads that look like this really differ), and old experience is weighted by drive count."""
    import statistics
    per_cue: dict[str, list[float]] = {}
    for d in drives or []:
        for cue, vals in (d or {}).items():
            if len(vals) >= 20:
                per_cue.setdefault(cue, []).append(statistics.median(vals))
    if not per_cue:
        return
    cur = load_beliefs()
    for cue, meds in per_cue.items():
        if len(meds) < 3:
            continue
        m0, s0, n0 = cur.get(cue, (*DEFAULT_PRIOR.get(cue, (0.7, 0.2)), 0))
        n_new = len(meds)
        mean_new = statistics.median(meds)
        # spread between drives, robust to the odd mislabelled drive (median absolute deviation)
        sd_new = 1.4826 * statistics.median([abs(x - mean_new) for x in meds])
        w_old = min(n0, 60) if n0 else 6  # the textbook prior counts as ~6 drives of experience
        mean = (m0 * w_old + mean_new * n_new) / (w_old + n_new)
        var = ((s0 ** 2) * w_old + (sd_new ** 2) * n_new) / (w_old + n_new)
        cur[cue] = (mean, min(max(math.sqrt(var), 0.04), 0.25), n0 + n_new)
    try:
        BELIEF_FILE.parent.mkdir(parents=True, exist_ok=True)
        BELIEF_FILE.write_text(json.dumps({k: {"mean": round(m, 3), "sd": round(s, 3), "n_drives": n}
                                           for k, (m, s, n) in cur.items()}, indent=1))
    except Exception:
        pass


class ConditionEstimator:
    def __init__(self, beliefs: dict | None = None):
        self.beliefs = beliefs if beliefs is not None else load_beliefs()
        self.cue = "dry"
        m, s, _ = self.beliefs.get("dry", (0.95, 0.15, 0))
        self.mu, self.var = m, s * s
        self.vis = 3000.0
        self.noise = 0.0
        self.t_last = None
        self.cue_since = 0.0
        self.patch_mu, self.patch_t = 1.0, -99.0
        self.slip_log: dict[str, list] = {}
        self.last_sat = -99.0
        self.events: list[str] = []
        # how far out (as a fraction of the visibility estimate) we first pick up *small* things —
        # people, bikes, animals, debris. Measured from our own tracker: a new small object straight
        # ahead was first seen at distance d. Prior 0.5 (small, low-contrast things fade first).
        self.small_ratio_obs: list[float] = []
        self._seen_small: set = set()

    # ------------------------------------------------------------------ updates
    def update(self, t: float, cues: dict | None, slip_mu: float | None, a_cmd_prev: float, a_now: float,
               abs_active: bool = False):
        dt = 0.1 if self.t_last is None else max(t - self.t_last, 0.0)
        self.t_last = t
        # grip changes along the road: without fresh measurements, drift back to what this kind of road
        # usually gives (the learned prior for the current look) — never wander off on its own
        pm, ps, _ = self.beliefs.get(self.cue, (*DEFAULT_PRIOR.get(self.cue, (0.7, 0.2)), 0))
        a = min(1.0, dt / 30.0)
        self.mu += (pm - self.mu) * a
        self.var = min(self.var + 0.0015 * dt, max(ps * ps, self.var))
        if cues:
            cue = cues.get("class", "dry")
            if cue != self.cue:
                # the road *looks* different now: move toward what that look has meant before
                m, s, _ = self.beliefs.get(cue, (*DEFAULT_PRIOR.get(cue, (0.7, 0.2)), 0))
                w = 0.7
                self.mu = w * m + (1 - w) * self.mu
                self.var = max(self.var, s * s)
                self.events.append(f"road looks {cue} now — expecting grip ≈ {m:.2f}")
                self.cue = cue
                self.cue_since = t
            v = float(cues.get("vis", 3000.0))
            # the air closing in is obvious at once (a white-out is seen in a frame); trusting that it
            # has cleared takes longer. Smooth in log space (visibility spans 30 m .. 3 km).
            tau = 0.4 if v < self.vis else 3.0
            lv = math.log(max(self.vis, 1.0)) + (math.log(max(v, 1.0)) - math.log(max(self.vis, 1.0))) * min(1.0, dt / tau)
            self.vis = math.exp(lv)
            self.noise = float(cues.get("noise", 0.0))
        if slip_mu is not None:
            self._fuse(slip_mu, 0.16 ** 2)
            if t - self.cue_since > 5.0:  # only learn "what this look means" once the look has settled
                self.slip_log.setdefault(self.cue, []).append(slip_mu)
        # ABS / traction control intervened: the tyres are at their limit right now, and the
        # deceleration (or acceleration) we actually get *is* the grip — a hard, immediate measurement.
        # (Plain actuator lag — asked for -8, getting -4 a moment later — is NOT this signal.)
        if abs_active and abs(a_now) > 0.3:
            mu_sat = (-a_now / (0.92 * G)) if a_now < 0 else (a_now / (0.45 * G))
            self.patch_mu, self.patch_t = mu_sat, t  # what the tyres have *right here*
            if mu_sat < self.mu - 0.15:
                # far below what this road has been giving: most likely a patch (ice, standing water).
                # Respect it now; let it move the road belief only a little
                self._fuse(mu_sat, 0.2 ** 2)
            elif mu_sat < self.mu:
                self._fuse(mu_sat, 0.05 ** 2)
            if mu_sat < self.mu:
                if t - self.last_sat > 3.0:
                    self.events.append(f"brakes at the grip limit — grip only ≈ {mu_sat:.2f}")
                self.last_sat = t

    def note_detections(self, ego, objs):
        """objs: (id, x, y) of small road users the cameras see now. First sightings straight ahead
        tell us how far out small things become visible in this air."""
        if self.vis >= 1500:
            return
        ch, sh = math.cos(ego.h), math.sin(ego.h)
        for oid, x, y in objs:
            if oid in self._seen_small:
                continue
            self._seen_small.add(oid)
            dx, dy = x - ego.x, y - ego.y
            fwd, lat = dx * ch + dy * sh, -dx * sh + dy * ch
            if fwd > 5.0 and abs(lat) < 0.5 * fwd:
                self.small_ratio_obs.append(min(1.2, fwd / max(self.vis, 5.0)))
                del self.small_ratio_obs[:-40]

    @property
    def small_ratio(self) -> float:
        o = sorted(self.small_ratio_obs)
        if len(o) < 8:
            return 0.5
        return max(0.3, min(1.0, o[int(0.75 * (len(o) - 1))]))

    def _fuse(self, z, r):
        k = self.var / (self.var + r)
        self.mu += k * (z - self.mu)
        self.var *= (1 - k)

    # ------------------------------------------------------------------ outputs
    @property
    def mu_here(self) -> float:
        """Road grip, pulled down by a patch we just hit (fades within a few seconds of leaving it)."""
        if self.patch_mu >= self.mu or self.t_last is None:
            return self.mu
        f = math.exp(-max(self.t_last - self.patch_t, 0.0) / 2.5)
        return self.mu - (self.mu - self.patch_mu) * f

    @property
    def mu_safe(self) -> float:
        """Grip we can count on: a lower bound (mean − 1 sd), never above dry."""
        return max(0.12, min(1.0, self.mu_here - math.sqrt(self.var)))

    @property
    def brake_max(self) -> float:
        return 0.92 * G * self.mu_safe

    def adapt(self, prof: dict) -> dict:
        """Scale a driving profile to the conditions (continuous — identical to `prof` on a dry clear day)."""
        mu = self.mu_safe
        gb = self.brake_max
        p = dict(prof)
        acc = sorted({max(a, -gb) for a in prof["accels"]}, reverse=True)
        p["accels"] = acc
        p["amax"] = min(prof["amax"], 0.4 * G * mu)
        p["comfort"] = min(prof["comfort"], 0.4 * gb)
        p["lat"] = min(prof["lat"], 0.45 * G * mu)
        p["T"] = prof["T"] * (1.0 + 1.1 * max(0.0, 0.9 - mu)) + 0.7 * max(0.0, (150.0 - self.vis) / 150.0)
        p["brake_max"] = gb
        return p

    def v_visibility(self) -> float:
        """Basic speed law: be able to stop within the distance we can see (with reaction time) —
        and "see" means seeing the *smallest* thing that might be lying in the lane, not the fog line."""
        d = 0.8 * self.vis * self.small_ratio
        # (brake_max is already a lower bound on what the road gives, and we act within a few tenths; for
        # something lying in the road we would use most of it. Being much slower than that is no safer:
        # it is what gets us run into from behind)
        b = 0.8 * self.brake_max
        tr = 0.7
        return -tr * b + math.sqrt((tr * b) ** 2 + 2 * b * d)

    @property
    def margin_extra(self) -> float:
        return 0.35 * self.noise

    def summary(self) -> dict:
        return {"cue": self.cue, "mu": round(float(self.mu), 2), "mu_safe": round(float(self.mu_safe), 2),
                "brake_max": round(float(self.brake_max), 1), "vis": round(float(self.vis)),
                "v_vis": round(float(self.v_visibility()), 1), "noise": round(float(self.noise), 2)}
