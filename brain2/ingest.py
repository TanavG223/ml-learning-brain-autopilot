"""Feed everything the project has learned into the 2nd brain.

    uv run python -m brain2.ingest            # torture runs, exams, models, real-crash library, lessons
    uv run python -m brain2.ingest --run runs/torture_XXXX

Idempotent: re-ingesting updates notes (with revisions) instead of duplicating them.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

from . import beliefs
from .journal import concept_of
from .store import ROOT, store

CAT_TITLE = {"b": "Brain at fault (avoidable)", "a": "Simulator / auditor bug", "c": "Unavoidable (nothing avoids it)",
             "d": "Unclear", "near_miss": "Near miss"}
CAT_STATUS = {"b": "open", "a": "sim_bug", "c": "unavoidable", "d": "unclear"}
LESSONS = Path(__file__).resolve().parent / "lessons.json"


def family_of(job: dict) -> tuple[str, str]:
    if job.get("kind") == "scenario":
        return f"family:scenario:{job['sid']}", f"Scenario: {job['sid'].replace('_', ' ')}"
    k = f"{job.get('kind')}:{job.get('map')}:{job.get('stress')}{':chaos' if job.get('chaos') else ''}"
    return f"family:{k}", f"{job.get('kind', '').capitalize()} · {job.get('map')} · {job.get('stress')}" + (
        " + chaos" if job.get("chaos") else "")


def crash_id(inc: dict) -> str:
    return f"crash:{inc.get('episode')}:{float(inc.get('t', 0)):.1f}"


def ingest_incident(s, inc: dict, run: str | None = None):
    job = inc.get("job") or {}
    cat = inc.get("category") or "d"
    sim = inc.get("sim") or {}
    simcat = sim.get("category") or "collision"
    ok = inc.get("other_kind") or "object"
    nid = crash_id(inc)
    fam_id, fam_title = family_of(job)
    old = s.get(nid)
    status = old["status"] if old and old["status"] in ("fixed", "regressed") else CAT_STATUS.get(cat, "unclear")
    reason = inc.get("reason") or ""
    tri = inc.get("triage")
    cf = ""
    if isinstance(tri, str):
        hits = re.findall(r"'([a-z_]+@[0-9.]+)': \{'hit': (True|False)", tri)
        if hits:
            cf = "\n\nWhat-ifs (counterfactual replays): " + ", ".join(
                f"{k} → {'still hit' if h == 'True' else '**avoided**'}" for k, h in hits[:8])
    body = (f"**{simcat.replace('_', ' ')}** with a {ok} (#{inc.get('other_id')}) at "
            f"{(inc.get('ego') or {}).get('v', 0) * 2.237:.0f} mph, t={inc.get('t')}s in `{inc.get('episode')}`.\n\n"
            f"Verdict: **{CAT_TITLE.get(cat, cat)}**"
            + (" — perception-limited (cameras saw it too late)" if inc.get("perception_limited") else "")
            + f"\n\nWhat I was thinking:\n> {reason}{cf}\n\nReproduce:\n```\n{inc.get('repro', '')}\n```")
    s.upsert(nid, "crash", f"{fam_title.split(': ')[-1]} — {simcat.replace('_', ' ')} ({ok})", body,
             {"category": cat, "sim_category": simcat, "other_kind": ok, "job": job, "t": inc.get("t"),
              "episode": inc.get("episode"), "run": run, "source": "torture", "tag": status}, status=status,
             reason=f"from torture run {run}")
    s.link(nid, "hub:crashes", "part_of")
    s.upsert(fam_id, "family", fam_title, f"Episodes of this kind: `{json.dumps({k: v for k, v in job.items() if k != 'seed'})}`",
             {"job": {k: v for k, v in job.items() if k != "seed"}}, bump=old is None)
    s.link(nid, fam_id, "in_family")
    s.upsert(f"cause:{simcat}", "cause", simcat.replace("_", " ").capitalize(), "", bump=old is None)
    s.link(nid, f"cause:{simcat}", "caused_by")
    s.upsert(f"agent:{ok}", "agent_kind", ok.capitalize(), "", bump=old is None)
    s.link(nid, f"agent:{ok}", "involved")
    s.upsert(f"category:{cat}", "category", CAT_TITLE.get(cat, cat), "", bump=old is None)
    s.link(nid, f"category:{cat}", "verdict")
    cid, title = concept_of(reason)
    if cid:
        s.upsert(f"concept:{cid}", "concept", title, "")
        s.link(f"concept:{cid}", "hub:thinking", "part_of")
        s.link(nid, f"concept:{cid}", "while_thinking")
    if run:
        s.link(nid, f"run:{run}", "found_by")
    return nid


def ingest_run(s, d: Path):
    inc_p = d / "incidents.json"
    if not inc_p.exists():
        return 0
    incs = json.loads(inc_p.read_text())
    eps = json.loads((d / "episodes.json").read_text()) if (d / "episodes.json").exists() else []
    sim_h = sum(float(e.get("sim_s") or 0) for e in eps) / 3600.0
    crashes = [i for i in incs if i.get("kind") == "crash"]
    by = {}
    for i in crashes:
        by[i.get("category", "d")] = by.get(i.get("category", "d"), 0) + 1
    nm = sum(1 for i in incs if i.get("kind") == "near_miss")
    code = (d / "code_hash.txt").read_text().strip() if (d / "code_hash.txt").exists() else ""
    s.upsert(f"run:{d.name}", "run", f"Torture run {d.name.replace('torture_', '')}",
             f"{len(eps)} episodes, {sim_h:.2f} sim-hours. Crashes: {len(crashes)} "
             f"({', '.join(f'{CAT_TITLE.get(k, k)}: {v}' for k, v in sorted(by.items()))}); near misses {nm}.\n\n"
             f"Code version `{code[:12]}`.",
             {"episodes": len(eps), "sim_h": sim_h, "crashes": len(crashes), "by_category": by, "near_miss": nm,
              "code": code, "tag": "run"}, confidence=None)
    s.upsert("hub:runs", "hub", "Stress / torture runs", "Every stress run that has fed this brain.")
    s.link(f"run:{d.name}", "hub:runs", "part_of")
    for i in crashes:
        ingest_incident(s, i, d.name)
    return len(crashes)


def ingest_exams(s):
    n = 0
    s.upsert("hub:exams", "hub", "Held-out exams",
             "Exams on seeds and hazard types the brain never trained on — reported in aggregate only.")
    for p in sorted(glob.glob(str(ROOT / "runs" / "exam_*.json"))):
        try:
            sm = json.loads(Path(p).read_text())["summary"]
        except Exception:  # noqa: BLE001
            continue
        nm = Path(p).stem
        s.upsert(f"exam:{nm}", "exam", f"{sm.get('split', '?')} exam {nm.split('_')[-2]}_{nm.split('_')[-1]}"
                 + (" (learned model ON)" if sm.get("learned_model") else " (learned model OFF)"),
                 f"{sm.get('episodes')} episodes, {sm.get('hazards')} hazards → {sm.get('collisions')} collisions "
                 f"({sm.get('crash_rate_per_100_hazards')}/100), at fault {sm.get('at_fault')} "
                 f"({sm.get('at_fault_per_100_hazards')}/100). Never-seen hazards: {sm.get('never_seen_hazards')} → "
                 f"{sm.get('never_seen_crashes')} crashes, {sm.get('never_seen_at_fault')} at fault.",
                 {k: v for k, v in sm.items() if not isinstance(v, dict)} | {"tag": sm.get("split")},
                 confidence=max(0.0, 1.0 - float(sm.get("crash_rate_per_100_hazards") or 0) / 100.0))
        s.link(f"exam:{nm}", "hub:exams", "part_of")
        if sm.get("learned_model"):
            s.link(f"exam:{nm}", "model:surprise", "evaluates")
        n += 1
    return n


def ingest_models(s):
    p = ROOT / "runs" / "surprise_train.json"
    if p.exists():
        t = json.loads(p.read_text())
        s.upsert("model:surprise", "model", "Learned surprise model (where my predictions fail)",
                 f"Self-supervised: learns which road users my own 2 s predictions get wrong. "
                 f"Validation AUC **{t.get('auc_val', 0):.3f}**, flagged-agent lift {t.get('val_flagged_surprise_lift')}×, "
                 f"trained on {t.get('n_train')} samples from {t.get('episodes')} episodes.\n\n"
                 f"Base surprise rate by kind: {json.dumps(t.get('base_by_kind'))}",
                 {k: v for k, v in t.items() if k != "feats"} | {"tag": "model"}, confidence=float(t.get("auc_val", 0)))
        s.upsert("hub:models", "hub", "Learned models", "Models trained from my own experience.")
        s.link("model:surprise", "hub:models", "part_of")
        s.link("model:surprise", "hub:thinking", "feeds")


def ingest_real_crashes(s):
    p = ROOT / "docs" / "real_crash_taxonomy.json"
    if not p.exists():
        return 0
    from sim.scenarios import REGISTRY
    types = json.loads(p.read_text())
    s.upsert("hub:real_world", "hub", "Real-world crash library",
             "Crash types from NHTSA pre-crash typology and dash-cam datasets (DoTA, DADA-2000, Nexar). "
             "Each is recreated as randomised scenarios the brain has never seen exactly.")
    for x in types:
        nid = f"real:{x['id']}"
        fr = x.get("frequency") or {}
        k = x.get("kinematics") or {}
        s.upsert(nid, "real_crash", x["name"],
                 f"{x.get('description', '')}\n\n**Share of US crashes:** {fr.get('share_of_crashes_pct', '?')}% "
                 f"(fatal: {fr.get('share_of_fatal_pct', '?')}%)\n\n**Ego role:** {x.get('ego_role')} · "
                 f"**road:** {x.get('road')}\n\nKinematics: `{json.dumps(k)}`\n\n"
                 f"Avoidable? {x.get('avoidable_by_ego_notes', '')}\n\nSources:\n"
                 + "\n".join(f"- {src}" for src in (x.get("source") or [])[:5]),
                 {"share_pct": fr.get("share_of_crashes_pct"), "road": x.get("road"), "ego_role": x.get("ego_role"),
                  "tag": "real"}, confidence=None)
        s.link(nid, "hub:real_world", "part_of")
        # which of our scenario families recreate it (by shared keywords)
        toks = set(re.findall(r"[a-z]{4,}", (x["id"] + " " + x["name"]).lower())) - {
            "vehicle", "lead", "ego", "path", "across", "direction", "opposite", "same", "into", "from", "road"}
        for sid, reg in REGISTRY.items():
            st = set(re.findall(r"[a-z]{4,}", (sid + " " + reg.get("name", "") + " " + str(reg.get("nhtsa") or "")).lower()))
            if len(toks & st) >= 2 or (x["id"].split("_")[0] in sid and len(toks & st) >= 1):
                s.upsert(f"family:scenario:{sid}", "family", f"Scenario: {sid.replace('_', ' ')}",
                         reg.get("desc", "") or "", {"job": {"kind": "scenario", "sid": sid}})
                s.link(f"family:scenario:{sid}", nid, "recreates")
    return len(types)


def ingest_lessons(s):
    if not LESSONS.exists():
        return 0
    ls = json.loads(LESSONS.read_text())
    s.upsert("hub:lessons", "hub", "Lessons (what I changed after a crash)",
             "Each lesson is a change to how I drive, made because of a specific crash, and checked by re-running "
             "randomised variants of that crash.")
    for L in ls:
        nid = f"lesson:{L['id']}"
        s.upsert(nid, "lesson", L["title"], L["body"] + ("\n\nCode: " + ", ".join(f"`{c}`" for c in L.get("code", []))),
                 {"code": L.get("code", []), "date": L.get("date"), "tag": "lesson"}, confidence=L.get("confidence"))
        s.link(nid, "hub:lessons", "part_of")
        for fam in L.get("families", []):
            s.upsert(fam, "family", fam.replace("family:", "").replace("scenario:", "Scenario: ").replace("_", " "), "")
            s.link(nid, fam, "fixes")
        for c in L.get("concepts", []):
            s.link(nid, f"concept:{c}", "teaches")
        for b in L.get("beliefs", []):
            s.link(nid, b, "about")
        # crashes of those families get linked to the lesson
        for fam in L.get("families", []):
            for r in s.conn().execute("SELECT src FROM edges WHERE dst=? AND rel='in_family'", (fam,)):
                s.link(r[0], nid, "taught")
    return len(ls)


def ingest_all(runs: list[str] | None = None, verbose=True):
    s = store()
    for h, t, b in (("hub:crashes", "Crashes I've been in", "Every collision from the live demo and torture tests."),
                    ("hub:thinking", "My own thinking", "Notable decisions I make while driving, and whether they worked.")):
        if s.get(h) is None:
            s.upsert(h, "hub", t, b)
    dirs = [Path(r) for r in runs] if runs else [Path(p).parent for p in sorted(
        glob.glob(str(ROOT / "runs" / "torture_*" / "incidents.json")), key=os.path.getmtime)]
    nc = sum(ingest_run(s, d) for d in dirs)
    ne = ingest_exams(s)
    ingest_models(s)
    nr = ingest_real_crashes(s)
    nl = ingest_lessons(s)
    ch = beliefs.refresh("ingest")
    try:
        from .loop import apply_results
        apply_results(s)
    except Exception as e:  # noqa: BLE001
        if verbose:
            print("variant results:", e)
    if verbose:
        print(f"ingested {len(dirs)} runs ({nc} crashes), {ne} exams, {nr} real-world crash types, {nl} lessons")
        for c in ch:
            print(" ", c)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append")
    a = ap.parse_args(argv)
    ingest_all(a.run)


if __name__ == "__main__":
    main()
