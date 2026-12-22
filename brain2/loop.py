"""Crash -> re-run -> variants -> remember.

For every crash in the vault that isn't settled, re-drive:
  * the *same* episode (same seed) with the current brain — did what I learned fix it?
  * N randomised *variants* of the same family (new seeds -> new speeds, gaps, timings, other drivers),
    so a fix has to generalise, not just memorise one replay.

Results become `variant` notes linked to the crash; the crash note is marked fixed / still open /
regressed, and failing variants are added to the regression set that every later campaign re-runs.

    uv run python -m brain2.loop --variants 6 --workers 12
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .store import ROOT, store

RESULTS = ROOT / "brain2" / "vault" / "variant_results.jsonl"
REGRESSION = ROOT / "brain2" / "vault" / "regression_jobs.json"


def _jobs_for(crash: dict, n_var: int, rng: random.Random):
    d = crash["data"]
    job = dict(d.get("job") or {})
    if not job:
        return []
    t = float(d.get("t") or 30.0)
    out = []
    reg = dict(job)
    if reg.get("kind") != "scenario":
        reg["duration"] = round(t + 8.0, 1)  # just past where it crashed
    out.append(("rerun", reg))
    for k in range(n_var):
        v = dict(job)
        v["seed"] = int(rng.randrange(100000, 400000))  # training-side seeds; exam seeds (>= 500000) stay unseen
        if v.get("kind") != "scenario":
            v["duration"] = 120.0
        # the same kind of crash, but the road is wet / foggy / snowy too (half the variants)
        if k % 2 == 1:
            v["weather"] = rng.choice(["rain", "heavy_rain", "fog", "dense_fog", "snow", "storm", "changing"])
        out.append((f"variant{k + 1}", v))
    return out


def _run(args):
    crash_id, role, job = args
    from eval.torture import run_episode
    import os
    os.environ.setdefault("FSD_BRAIN2_WRITE", "1")
    r = run_episode(job)
    cols = r.get("sim_collisions") or []
    at_fault = [c for c in cols if c.get("category") == "at_fault"]
    scn = r.get("scenario") or {}
    return {"crash": crash_id, "role": role, "job": job, "ts": time.time(), "error": r.get("error"),
            "collisions": len(cols), "at_fault": len(at_fault),
            "categories": [c.get("category") for c in cols], "scenario_status": scn.get("status"),
            "scenario_note": scn.get("note"), "params": scn.get("params"), "sim_s": r.get("sim_s")}


def pick(s, statuses=("open", "regressed", "unclear", "unavoidable"), limit=40, families=None):
    rows = s.conn().execute(
        f"SELECT id FROM nodes WHERE kind='crash' AND status IN ({','.join('?' * len(statuses))}) "
        "ORDER BY CASE status WHEN 'open' THEN 0 WHEN 'regressed' THEN 1 ELSE 2 END, updated DESC LIMIT ?",
        (*statuses, limit)).fetchall()
    out = [s.get(r[0]) for r in rows]
    if families:
        out = [c for c in out if any(f in json.dumps(c["data"].get("job")) for f in families)]
    return [c for c in out if c and c["data"].get("job")]


def run_loop(n_var=6, workers=10, limit=40, statuses=None, families=None, seed=0):
    s = store()
    crashes = pick(s, tuple(statuses) if statuses else ("open", "regressed", "unclear", "unavoidable"), limit, families)
    rng = random.Random(seed or int(time.time()))
    tasks = [(c["id"], role, job) for c in crashes for role, job in _jobs_for(c, n_var, rng)]
    print(f"re-driving {len(crashes)} crashes: {len(tasks)} episodes ({n_var} variants each + the original)")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(workers) as ex, open(RESULTS, "a") as f:
        futs = [ex.submit(_run, t) for t in tasks]
        for fu in as_completed(futs):
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = {"error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(r, default=str) + "\n")
            f.flush()
            done += 1
            if done % 10 == 0:
                print(f"  {done}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    apply_results(s)
    from . import beliefs
    beliefs.flush()
    beliefs.refresh("re-driving crash variants")


def apply_results(s):
    """Fold variant results into the vault (idempotent; latest result per (crash, role) wins)."""
    if not RESULTS.exists():
        return 0
    latest: dict[tuple, dict] = {}
    for line in RESULTS.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "crash" in r:
            latest[(r["crash"], r["role"])] = r
    by_crash: dict[str, list] = {}
    for (cid, _), r in latest.items():
        by_crash.setdefault(cid, []).append(r)
    regression = json.loads(REGRESSION.read_text()) if REGRESSION.exists() else []
    reg_keys = {json.dumps(j, sort_keys=True) for j in regression}
    for cid, rs in by_crash.items():
        c = s.get(cid)
        if c is None:
            continue
        rerun = next((r for r in rs if r["role"] == "rerun"), None)
        var = [r for r in rs if r["role"] != "rerun" and not r.get("error")]
        vfail = [r for r in var if r["at_fault"] > 0 or (r["collisions"] > 0 and r.get("scenario_status") == "collision")]
        lines = []
        for r in sorted(rs, key=lambda r: r["role"]):
            ok = not r.get("error") and r["collisions"] == 0
            vid = f"variant:{cid}:{r['role']}"
            j = r["job"]
            title = f"{'Re-run' if r['role'] == 'rerun' else 'Variant'} seed {j.get('seed')}: " + (
                "error" if r.get("error") else "no contact" if ok else
                f"{r['collisions']} collision(s){' — AT FAULT' if r['at_fault'] else ''}")
            s.upsert(vid, "variant", title,
                     f"{r.get('scenario_note') or ''}\n\nParams: `{json.dumps(r.get('params'))}`\n\n"
                     f"Collision kinds: {', '.join(r.get('categories') or []) or 'none'}",
                     {"job": j, "ok": ok, "at_fault": r["at_fault"], "tag": "pass" if ok else "fail"},
                     confidence=1.0 if ok else 0.0, status="pass" if ok else "fail",
                     reason=f"re-driven {time.strftime('%Y-%m-%d %H:%M', time.localtime(r['ts']))}")
            s.link(vid, cid, "variant_of")
            lines.append(f"- {title}")
            if not ok and r["role"] != "rerun" and not r.get("error"):
                k = json.dumps(j, sort_keys=True)
                if k not in reg_keys:
                    reg_keys.add(k)
                    regression.append(j)
        cat = c["data"].get("category")
        rerun_ok = rerun is not None and not rerun.get("error") and rerun["collisions"] == 0
        rerun_fault = rerun is not None and rerun.get("at_fault", 0) > 0
        if rerun is None:
            st = c["status"]
        elif rerun_ok and not vfail:
            st = "fixed"
        elif rerun_ok:
            st = "fixed_partly"
        elif c["status"] == "fixed":
            st = "regressed"
        elif cat == "c" and not rerun_fault:
            st = "unavoidable"
        else:
            st = "open"
        summ = (f"\n\n### Re-driven with the current brain\nOriginal episode: "
                f"**{'no longer crashes' if rerun_ok else 'still crashes' if rerun else 'not re-run'}**. "
                f"Variants: {len(var) - len(vfail)}/{len(var)} without fault.\n" + "\n".join(lines))
        body = c["body"].split("\n\n### Re-driven")[0] + summ
        s.upsert(cid, "crash", c["title"], body, {"variants": len(var), "variant_fail": len(vfail),
                                                  "rerun_ok": rerun_ok, "tag": st}, status=st,
                 reason=f"re-driven: {st}")
    REGRESSION.write_text(json.dumps(regression, indent=1))
    return len(by_crash)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=6)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--status", default="", help="comma list (default: open,regressed,unclear,unavoidable)")
    ap.add_argument("--only", default="", help="comma list of substrings of the job (e.g. wrong_way,backing)")
    ap.add_argument("--apply", action="store_true", help="only fold existing results into the vault")
    a = ap.parse_args(argv)
    if a.apply:
        print(apply_results(store()), "crashes updated")
        return
    run_loop(a.variants, a.workers, a.limit, [x for x in a.status.split(",") if x] or None,
             [x for x in a.only.split(",") if x] or None)


if __name__ == "__main__":
    main()
