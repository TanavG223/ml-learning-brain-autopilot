"""NGSIM vehicle trajectories (US-101, I-80, Lankershim Blvd, Peachtree St).

Source: data.transportation.gov dataset 8ect-6jqj, "Next Generation Simulation
(NGSIM) Vehicle Trajectories and Supporting Data". No sign-in.

What this fetches:
  1. The full trajectory table (11.85M rows, 25 columns) via the SODA API,
     paged in 500k-row CSV parts ordered by the internal row id, so an
     interrupted run resumes at the next missing part. (The legacy
     rows.csv export endpoint now returns 410 Gone.)
  2. Supporting attachments: per-site raw data zips (US-101, Lankershim,
     Peachtree; include original trajectory txt files + CAD/geometry),
     metadata PDFs, algorithms/reports zip, aerial ortho-photos.
     Processed video zips (~2.1 GB) only with --videos.

Usage:
    uv run --project data python data/download/ngsim.py [--videos] [--skip-attachments]

License: data.transportation.gov lists CC BY-SA 3.0 Unported for this dataset
(US DOT / FHWA; NGSIM data are commonly described as public domain).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import urllib.parse

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # works under python -I too

from _common import (DATASETS, UA, check_budget, curl_download, fetch_file, log, main_guard,
                     manifest_update, sha256_file)

DOMAIN = "https://data.transportation.gov"
DATASET = "8ect-6jqj"
LICENSE = "CC BY-SA 3.0 Unported (as listed on data.transportation.gov); US DOT/FHWA NGSIM"
OUT = DATASETS / "ngsim"
PAGE = 500_000

ATTACHMENTS = {
    # assetId: (filename, is_video)
    "fe9732c7-064f-4133-ac25-ac38c3a0048a": ("Algorithms_and_Reports.zip", False),
    "ae894ea3-70b5-400e-b8ed-dc60e1827224": ("US-101-LosAngeles-CA.zip", False),
    "ab1e1876-7f87-4312-a358-a88f3593be13": ("Lankershim-Boulevard-LosAngeles-CA.zip", False),
    "7244a8b5-077f-4851-bc06-3cfc7a75f0b0": ("Peachtree-Street-Atlanta-GA.zip", False),
    "50459f5f-c40b-4eec-b9a0-72dfef577f15": ("US_101_Metadata_Documentation.pdf", False),
    "dbec670b-e6a7-4b9d-8dce-d3630034610e": ("I-80_Metadata_Documentation.pdf", False),
    "38de7132-edbb-44ea-b9c5-c53b33317ee5": ("Lankershim_Blvd_Metadata_Documentation.pdf", False),
    "f67b7b30-9bc7-4944-b9e2-3b8aa2f881bc": ("Lankershim-Boulevard-LosAngeles-CA-aerial-ortho-photo.zip", False),
    "8b9f641f-7658-4c02-916e-778a48aed7ef": ("I-80-Emeryville-CA-aerial-ortho-photo.zip", False),
    "31cf3bc5-3418-49ca-9269-e9fe85b9dd02": ("peachtree-street-Peachtree-ProcessedVideo-1245pm-0100pm-Cam1234.zip", True),
    "3059d985-e373-4878-be4e-ec360e8e3eab": ("i-80-ProcessedVideo-0400pm-0415pm-Cam567.zip", True),
    "4b70c944-8b38-466a-b332-e10b8df92838": ("Lankershim-Boulevard-ProcessedVideo-0830am-0845am-Cam45.zip", True),
}


def _get(url: str) -> bytes:
    return subprocess.run(["curl", "-fsSL", "-A", UA, url], capture_output=True, check=True).stdout


def row_count() -> int:
    q = urllib.parse.urlencode({"$select": "count(*)"})
    return int(json.loads(_get(f"{DOMAIN}/resource/{DATASET}.json?{q}"))[0]["count"])


def fetch_trajectories(part_range: tuple[int, int] | None = None):
    tdir = OUT / "trajectories"
    tdir.mkdir(parents=True, exist_ok=True)
    n = row_count()
    pages = (n + PAGE - 1) // PAGE
    log(f"NGSIM: {n} rows -> {pages} parts of {PAGE}")
    check_budget(2 * 1024**3, what="ngsim trajectories (~1.7 GB csv)")
    lo, hi = part_range if part_range else (0, pages - 1)
    for i in range(lo, min(hi, pages - 1) + 1):
        dest = tdir / f"part_{i:03d}.csv"
        expected = min(PAGE, n - i * PAGE)
        if dest.exists():
            with open(dest, "rb") as fh:
                have = sum(1 for _ in fh) - 1  # header; Socrata CSV has no embedded newlines here
            if have == expected:
                continue
            log(f"part {i}: {have} rows != {expected}, refetching")
        q = urllib.parse.urlencode({"$order": ":id", "$limit": PAGE, "$offset": i * PAGE})
        url = f"{DOMAIN}/resource/{DATASET}.csv?{q}"
        curl_download(url, dest, resumable=False)
        with open(dest, "rb") as fh:
            have = sum(1 for _ in fh) - 1
        if have != expected:
            raise RuntimeError(f"part {i}: got {have} rows, expected {expected}")
        log(f"part {i + 1}/{pages} ok ({have} rows)")
    present = sorted(tdir.glob("part_*.csv"))
    if len(present) < pages:
        log(f"{len(present)}/{pages} parts present; manifest entry written when all are done")
        return
    total_rows = 0
    for p in present:
        with open(p, "rb") as fh:
            total_rows += sum(1 for _ in fh) - 1
    size = sum(p.stat().st_size for p in tdir.glob("part_*.csv"))
    manifest_update("ngsim/trajectories/", {
        "source": "NGSIM Vehicle Trajectories (data.transportation.gov 8ect-6jqj)",
        "url": f"{DOMAIN}/resource/{DATASET}.csv ($order=:id, paged {PAGE})",
        "license": LICENSE,
        "size_bytes": size,
        "sha256": {p.name: sha256_file(p) for p in sorted(tdir.glob("part_*.csv"))},
        "notes": f"{total_rows} rows in {pages} CSV parts; locations us-101, i-80, lankershim, peachtree. "
                 "Units: feet, ft/s, 0.1 s frames; Global_Time ms since epoch.",
    })


def fetch_metadata():
    meta = _get(f"{DOMAIN}/api/views/{DATASET}.json")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dataset_metadata.json").write_bytes(meta)


def fetch_attachments(videos: bool):
    adir = OUT / "attachments"
    for asset, (fname, is_video) in ATTACHMENTS.items():
        if is_video and not videos:
            continue
        url = f"{DOMAIN}/api/views/{DATASET}/files/{asset}?download=true&filename={fname}"
        fetch_file("NGSIM supporting data", url, adir / fname, license=LICENSE,
                   notes="video" if is_video else "supporting data attachment")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", action="store_true", help="also fetch processed video zips (~2.1 GB)")
    ap.add_argument("--skip-attachments", action="store_true")
    ap.add_argument("--skip-trajectories", action="store_true")
    ap.add_argument("--parts", default=None,
                    help="only fetch CSV parts LO-HI (0-based, inclusive), to run several in parallel")
    a = ap.parse_args()

    def run():
        fetch_metadata()
        if not a.skip_trajectories:
            rng = tuple(int(v) for v in a.parts.split("-")) if a.parts else None
            fetch_trajectories(rng)
        if not a.skip_attachments:
            fetch_attachments(a.videos)
        log("NGSIM done")

    main_guard(run)


if __name__ == "__main__":
    main()
