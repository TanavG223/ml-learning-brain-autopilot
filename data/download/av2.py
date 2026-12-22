"""Argoverse 2 Motion Forecasting from the public S3 bucket (no sign-in).

    s3://argoverse/datasets/av2/motion-forecasting/{train,val,test}/<scenario_id>/
        scenario_<id>.parquet          (~160 KB, 11 s of tracks @10 Hz)
        log_map_archive_<id>.json      (~60 KB, local vector map)

Usage (from repo root):
    uv run --project data python data/download/av2.py --split val
    uv run --project data python data/download/av2.py --split train --max-gb 40

Resumable: files already present with the right size are skipped, so just
re-run the same command. Stops cleanly (exit 3) when the 60 GB dataset cap or
the 70 GB free-disk floor would be crossed.

License: CC BY-NC-SA 4.0 (non-commercial). Terms: https://www.argoverse.org/about.html#terms-of-use
"""

from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore import UNSIGNED
from botocore.config import Config

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # works under python -I too

from _common import (DATASETS, GB, BudgetExceeded, check_budget, dir_bytes, free_bytes,
                     log, main_guard, manifest_update, MIN_FREE_BYTES, BUDGET_BYTES)

BUCKET = "argoverse"
PREFIX = "datasets/av2/motion-forecasting/"
LICENSE = "CC BY-NC-SA 4.0 (Argoverse terms of use; non-commercial)"
OUT = DATASETS / "av2" / "motion-forecasting"


def s3_client():
    return boto3.client(
        "s3", region_name="us-east-1",
        config=Config(signature_version=UNSIGNED, max_pool_connections=96,
                      retries={"max_attempts": 10, "mode": "adaptive"}),
    )


def list_split(s3, split: str) -> list[tuple[str, int, str]]:
    """List (key, size, etag) for a split, cached to a TSV for fast resumes."""
    cache = OUT / f"_listing_{split}.tsv"
    if cache.exists():
        rows = []
        for line in cache.read_text().splitlines():
            k, s, e = line.split("\t")
            rows.append((k, int(s), e))
        log(f"listing cache: {len(rows)} objects for {split}")
        return rows
    log(f"listing s3://{BUCKET}/{PREFIX}{split}/ ...")
    rows = []
    pag = s3.get_paginator("list_objects_v2")
    for page in pag.paginate(Bucket=BUCKET, Prefix=f"{PREFIX}{split}/"):
        for c in page.get("Contents", []):
            rows.append((c["Key"], c["Size"], c["ETag"].strip('"')))
        if len(rows) % 50000 < 1000:
            log(f"  listed {len(rows)}")
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text("".join(f"{k}\t{s}\t{e}\n" for k, s, e in rows))
    tmp.replace(cache)
    log(f"listed {len(rows)} objects ({sum(r[1] for r in rows) / GB:.2f} GB) for {split}")
    return rows


def group_by_scenario(rows):
    groups: dict[str, list] = {}
    for k, s, e in rows:
        sid = k[len(PREFIX):].split("/")[1]
        groups.setdefault(sid, []).append((k, s, e))
    return groups


def run(split: str, max_gb: float | None, max_scenarios: int | None, workers: int):
    s3 = s3_client()
    OUT.mkdir(parents=True, exist_ok=True)

    # Small top-level metadata files.
    if split == "train":
        meta_key = PREFIX + "av2_mf_train_scenario_to_slice.csv"
        dest = OUT / "av2_mf_train_scenario_to_slice.csv"
        if not dest.exists():
            s3.download_file(BUCKET, meta_key, str(dest))

    rows = list_split(s3, split)
    groups = group_by_scenario(rows)
    sids = sorted(groups)
    if max_scenarios:
        sids = sids[:max_scenarios]

    used0 = dir_bytes(DATASETS)
    split_cap = max_gb * GB if max_gb else None
    log(f"{split}: {len(sids)} scenarios targeted; datasets/ currently {used0 / GB:.2f} GB, "
        f"free {free_bytes() / GB:.1f} GB")

    lock = threading.Lock()
    state = {"new_bytes": 0, "done": 0, "skipped": 0, "stop": None}
    split_existing = 0

    todo = []
    for sid in sids:
        need = []
        for k, size, _ in groups[sid]:
            p = OUT / k[len(PREFIX):]
            if p.exists() and p.stat().st_size == size:
                split_existing += size
            else:
                need.append((k, size, p))
        if need:
            todo.append((sid, need))
        else:
            state["skipped"] += 1
    log(f"{split}: {state['skipped']} scenarios already complete ({split_existing / GB:.2f} GB), "
        f"{len(todo)} to fetch")

    def budget_ok(extra: int) -> str | None:
        if split_cap and split_existing + state["new_bytes"] + extra > split_cap:
            return f"per-split cap {max_gb} GB reached"
        if used0 + state["new_bytes"] + extra > BUDGET_BYTES:
            return f"datasets/ cap {BUDGET_BYTES / GB:.0f} GB reached"
        if free_bytes() - extra < MIN_FREE_BYTES:
            return f"free disk floor {MIN_FREE_BYTES / GB:.0f} GB reached"
        return None

    def fetch(sid, need):
        if state["stop"]:
            return 0
        total = sum(s for _, s, _ in need)
        with lock:
            reason = budget_ok(total)
            if reason:
                state["stop"] = reason
                return 0
            state["new_bytes"] += total  # reserve
        for k, size, p in need:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".part")
            for attempt in range(6):
                try:
                    s3.download_file(BUCKET, k, str(tmp))
                    if tmp.stat().st_size != size:
                        raise IOError("size mismatch")
                    tmp.replace(p)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 5:
                        log(f"FAILED {k}: {e}")
                        with lock:
                            state["new_bytes"] -= size
                    time.sleep(2 * (attempt + 1))
        with lock:
            state["done"] += 1
            if state["done"] % 1000 == 0:
                log(f"{split}: +{state['done']} scenarios, +{state['new_bytes'] / GB:.2f} GB, "
                    f"free {free_bytes() / GB:.1f} GB")
        return total

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        # Submit in batches so a stop condition does not leave 100k queued futures.
        batch = workers * 20
        for i in range(0, len(todo), batch):
            if state["stop"]:
                break
            futs = [ex.submit(fetch, sid, need) for sid, need in todo[i:i + batch]]
            for f in as_completed(futs):
                f.result()

    complete = sum(
        1 for sid in groups
        if all((OUT / k[len(PREFIX):]).exists() for k, _, _ in groups[sid])
    )
    split_bytes = dir_bytes(OUT / split)
    log(f"{split}: finished in {(time.time() - t0) / 60:.1f} min; {complete}/{len(groups)} scenarios "
        f"on disk, {split_bytes / GB:.2f} GB. stop reason: {state['stop']}")
    manifest_update(f"av2/motion-forecasting/{split}/", {
        "source": "Argoverse 2 Motion Forecasting",
        "url": f"s3://{BUCKET}/{PREFIX}{split}/ (https://{BUCKET}.s3.amazonaws.com/)",
        "license": LICENSE,
        "size_bytes": split_bytes,
        "sha256": None,
        "notes": (f"{complete}/{len(groups)} scenarios downloaded; per-object S3 ETags in "
                  f"av2/motion-forecasting/_listing_{split}.tsv. "
                  + (f"Stopped early: {state['stop']}." if state["stop"]
                     else ("Complete." if complete == len(groups) else "Partial (limited run)."))),
    })
    if state["stop"]:
        raise BudgetExceeded(state["stop"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--max-gb", type=float, default=None, help="cap for this split")
    ap.add_argument("--max-scenarios", type=int, default=None)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    main_guard(lambda: run(a.split, a.max_gb, a.max_scenarios, a.workers))


if __name__ == "__main__":
    main()
