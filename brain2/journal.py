"""The brain's own thinking, written down: what it decided, why, and how it turned out.

Attached to a driving session (the live demo, torture workers). Every time the planner switches to a
notable line of thought — an emergency, getting out of the way of a fast follower, overtaking a
brake-checker, waiting for a car moving beside us — it becomes a *thought* note linked to its
*concept*. Four seconds later the outcome is filled in (did we hit anything?), and the concept keeps a
count of how often it went by without a collision.

This is a log to read, not something the brain learns from: nothing here changes how it drives. Those counts could not
be used for that either — "no collision within 4 s" is true of nearly everything, good ideas and bad ones, and an
emergency swerve scores worse than cruising only because it is used when things are already going wrong. What does
change its driving: beliefs (brain2/beliefs.py), the surprise model (learn/surprise.py), the learned motion forecaster
(learn/predictor.py) and the numbers practice settled on (planner/tuned.json). eval/ablation.py measures what each is worth.

Crashes become *crash* notes linked to the thought that was active, the agent kind, and the cause.
"""
from __future__ import annotations

import re
import time

from . import beliefs
from .store import store, writes_enabled

CONCEPTS = [
    # (id, regex on the planner's stated reason, title)
    ("post_collision", r"^Collision", "After an impact: stop and secure the scene"),
    ("emergency_swerve", r"EMERGENCY.*(swerv|steer)", "Emergency swerve"),
    ("emergency_accel", r"EMERGENCY.*accelerating away", "Emergency: accelerate away"),
    ("emergency_hold", r"EMERGENCY.*holding speed", "Emergency: hold speed"),
    ("emergency_brake", r"EMERGENCY", "Emergency braking"),
    ("rear_threat", r"getting out of the way", "Get out of the way of a fast follower"),
    ("wait_close_mover", r"^Waiting: .*moving right next to us", "Wait: something moving right beside us"),
    ("overtake", r"overtak|passing|pass (the|a) ", "Overtake / pass"),
    ("avoid_risky", r"unpredictable|erratic|weav|brake-check|braked hard", "Keep away from an unpredictable driver"),
    ("yield_ped", r"pedestrian|crosswalk|child|cyclist|bike", "Yield to a pedestrian / cyclist"),
    ("red_light", r"red light|yellow", "Stop for a signal"),
    ("yield", r"yield|right of way|stop sign", "Yield right of way"),
    ("lane_change", r"lane change|changing lanes|merge", "Change lanes / merge"),
    ("slow_hazard", r"collision risk|slowing|caution", "Slow for a predicted conflict"),
]
_RX = [(cid, re.compile(rx, re.I), title) for cid, rx, title in CONCEPTS]
NOTABLE = {c[0] for c in CONCEPTS}


def concept_of(reason: str):
    for cid, rx, title in _RX:
        if rx.search(reason or ""):
            return cid, title
    return None, None


class Journal:
    def __init__(self, label: str, thoughts: bool = True, keep_thoughts: int = 400):
        self.label = label
        self.thoughts = thoughts and writes_enabled()
        self.keep = keep_thoughts
        self.cur = None
        self.pending: list[dict] = []
        self.n_coll = 0
        self.last_flush = time.monotonic()
        self.last_refresh = time.monotonic()
        self.changes: list[str] = []
        self.n_thoughts = 0
        if writes_enabled():
            try:
                self._ensure_hubs()
            except Exception:  # noqa: BLE001 - never take driving down
                pass

    def _ensure_hubs(self):
        s = store()
        s.upsert("hub:thinking", "hub", "My own thinking",
                 "Every notable decision I make while driving: what I was thinking, why, and what happened next. "
                 "**A log for people to read. It does not change how I drive.**")
        s.upsert("hub:crashes", "hub", "Crashes I've been in",
                 "Every collision from the live demo and the torture tests: what happened, why, and what changed.")

    # ------------------------------------------------------------------ per plan
    def on_plan(self, sess):
        w = sess.world
        plan = sess.plan or {}
        reason = str(plan.get("reason") or "")
        cid, title = concept_of(reason)
        t = w.t
        # a collision since the last plan?
        if len(w.ego_collisions) > self.n_coll:
            for col in w.ego_collisions[self.n_coll:]:
                self._crash(sess, col)
            self.n_coll = len(w.ego_collisions)
        if cid and cid != (self.cur or {}).get("cid"):
            th = {"cid": cid, "title": title, "t": t, "reason": reason, "v": round(w.ego.v * 2.237),
                  "map": w.map_name, "coll0": len(w.ego_collisions),
                  "watching": [f"{r['kind']} #{r['id']} risk {r['risk']:.0%}"
                               + (f" ({r['why']})" if r.get("why") else "")
                               for r in sess.planner.agents.summary(3)] if hasattr(sess.planner, "agents") else []}
            self.pending.append(th)
        self.cur = {"cid": cid} if cid else None
        # settle thoughts whose outcome is now known
        done = [p for p in self.pending if t - p["t"] >= 4.0]
        if done:
            self.pending = [p for p in self.pending if t - p["t"] < 4.0]
            for p in done:
                p["outcome"] = "crash" if len(w.ego_collisions) > p["coll0"] else "ok"
                self._settle(p)
        now = time.monotonic()
        if now - self.last_flush > 3.0:
            self.last_flush = now
            try:
                beliefs.flush()
                if writes_enabled():
                    self._flush_concepts()
            except Exception:  # noqa: BLE001
                pass
        if now - self.last_refresh > 20.0:
            self.last_refresh = now
            try:
                ch = beliefs.refresh(f"live driving ({self.label})")
                for c in ch:
                    w.event("info", f"2nd brain: {c}")
                self.changes += ch
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ writers
    def _flush_concepts(self):
        buf, self._cbuf = getattr(self, "_cbuf", {}), {}
        for cid, (title, y, n) in buf.items():
            store().count(f"concept:{cid}", y, n)
            self._concept(cid, title, None)

    def _concept(self, cid, title, ok: bool | None):
        if ok is not None:  # batched: written every few seconds, not per thought
            if not hasattr(self, "_cbuf"):
                self._cbuf = {}
            t_, y, n = self._cbuf.get(cid, (title, 0.0, 0.0))
            self._cbuf[cid] = (title, y + (1.0 if ok else 0.0), n + (0.0 if ok else 1.0))
            return
        s = store()
        c = s.counts().get(f"concept:{cid}", {"yes": 0, "no": 0})
        n = c["yes"] + c["no"]
        rate = c["yes"] / n if n else None
        body = (f"Used **{int(n)}** times; ended without a collision {int(c['yes'])} times"
                + (f" ({rate:.1%})" if rate is not None else "") + " within 4 s.\n\n*Log only: this number is not used "
                "for driving, and it does not say the idea was a good one.*")
        old = s.get(f"concept:{cid}")
        if old is not None and old["data"].get("n") and n < 1.1 * old["data"]["n"] + 5 and \
                (old["confidence"] is None or rate is None or abs(rate - old["confidence"]) < 0.01):
            return  # nothing worth a new revision yet
        s.upsert(f"concept:{cid}", "concept", title, body, {"n": n, "ok": c["yes"], "crash": c["no"]},
                 confidence=rate, reason=f"{int(n)} outcomes so far")
        s.link(f"concept:{cid}", "hub:thinking", "part_of")

    def _settle(self, p):
        if not writes_enabled():
            return
        try:
            self._concept(p["cid"], p["title"], p["outcome"] == "ok")
            if not self.thoughts:
                return
            s = store()
            self.n_thoughts += 1
            nid = f"thought:{self.label}:{p['t']:.1f}:{p['cid']}"
            body = (f"> {p['reason']}\n\nAt {p['v']} mph on **{p['map']}**, t={p['t']:.1f}s."
                    + ("\n\nWatching: " + "; ".join(p["watching"]) if p["watching"] else "")
                    + f"\n\nOutcome after 4 s: **{'no contact' if p['outcome'] == 'ok' else 'COLLISION'}**")
            s.upsert(nid, "thought", f"{p['title']} @ {p['t']:.0f}s", body,
                     {"t": p["t"], "concept": p["cid"], "outcome": p["outcome"], "session": self.label,
                      "tag": p["outcome"]}, confidence=1.0 if p["outcome"] == "ok" else 0.0)
            s.link(nid, f"concept:{p['cid']}", "instance_of")
            if self.n_thoughts % 50 == 0:
                s.prune("thought", self.keep)
        except Exception:  # noqa: BLE001
            pass

    def _crash(self, sess, col):
        if not writes_enabled():
            return
        try:
            w = sess.world
            s = store()
            cat = col.get("category", "collision")
            ok = col.get("other_kind", "object")
            reason = str((sess.plan or {}).get("reason") or "")
            nid = f"crash:live:{self.label}:{col.get('t', w.t):.1f}"
            cid, title = concept_of(reason)
            body = (f"Live collision with a **{ok}** (#{col.get('other_id')}) at "
                    f"{col.get('ego_v', w.ego.v) * 2.237:.0f} mph — sim category `{cat}`.\n\n"
                    f"What I was thinking: > {reason}")
            s.upsert(nid, "crash", f"Live: {cat.replace('_', ' ')} with {ok}", body,
                     {"category": cat, "other_kind": ok, "t": col.get("t"), "session": self.label,
                      "map": w.map_name, "source": "live", "tag": "open"}, status="open",
                     reason="collision on the live demo")
            s.link(nid, "hub:crashes", "part_of")
            s.upsert(f"cause:{cat}", "cause", cat.replace("_", " ").capitalize(), "", bump=True)
            s.link(nid, f"cause:{cat}", "caused_by")
            s.upsert(f"agent:{ok}", "agent_kind", ok.capitalize(), "", bump=True)
            s.link(nid, f"agent:{ok}", "involved")
            if cid:
                self._concept(cid, title, None)
                s.link(nid, f"concept:{cid}", "while_thinking")
        except Exception:  # noqa: BLE001
            pass

    def close(self):
        try:
            beliefs.flush()
            if writes_enabled():
                self._flush_concepts()
        except Exception:  # noqa: BLE001
            pass
