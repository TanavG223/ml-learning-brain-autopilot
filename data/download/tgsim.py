"""FHWA Third Generation Simulation (TGSIM) trajectories, 2022-2023 (no sign-in).

USDOT ITS JPO DataHub on data.transportation.gov. 0.1 s trajectories with
Kalman-filtered position/speed/acceleration and object sizes:
  - foggy_bottom  brzy-6zfh  Washington DC urban grid (4 intersections,
                  crosswalks): pedestrians, bicycles, scooters, cars, buses,
                  trucks, one SAE L3 test vehicle. 12 fixed 4K cameras.
  - i395          97n2-kuqi  I-395 DC freeway (weaving/merges)
  - i90_94_moving 6a6e-vfvi  Chicago I-90/94, helicopter-tracked, L2 ACC AVs
  - i90_94_stationary 9uas-hf8b  same corridor, fixed cameras
  - i294_l1       7zjf-a4zf  Hinsdale IL I-294, L1 ACC platoon runs
  - i294_l2       tpsq-zrwa  same, L2 runs
Plus every attachment (data dictionaries, region polygons, reference images,
lane-centerline geometry CSVs).

Rows are paged via the SODA API in 500k-row CSV parts ordered by row id, so
re-running resumes at the first missing/short part.

Usage:
    uv run --project data python data/download/tgsim.py [--sets foggy_bottom,i395]

License: no license listed on the portal; FHWA-funded US Government data
(treat as public domain, cite: FHWA TGSIM, https://rosap.ntl.bts.gov/view/dot/74647).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import urllib.parse

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # works under python -I too

from _common import (DATASETS, UA, check_budget, curl_download, fetch_file, log, main_guard,
                     manifest_update, sha256_file)

DOMAIN = "https://data.transportation.gov"
LICENSE = "No license listed (US DOT FHWA government data; treat as public domain, cite TGSIM)"
OUT = DATASETS / "tgsim"
PAGE = 500_000
SETS = {
    "foggy_bottom": "brzy-6zfh",
    "i395": "97n2-kuqi",
    "i90_94_moving": "6a6e-vfvi",
    "i90_94_stationary": "9uas-hf8b",
    "i294_l1": "7zjf-a4zf",
    "i294_l2": "tpsq-zrwa",
}


def _get(url: str) -> bytes:
    return subprocess.run(["curl", "--http1.1", "-fsSL", "-A", UA, url],
                          capture_output=True, check=True).stdout


def count_lines(path) -> int:
    with open(path, "rb") as fh:
        return sum(1 for _ in fh) - 1


def socrata_paged_csv(dataset_id: str, out_dir, name: str) -> int:
    q = urllib.parse.urlencode({"$select": "count(*)"})
    n = int(json.loads(_get(f"{DOMAIN}/resource/{dataset_id}.json?{q}"))[0]["count"])
    pages = (n + PAGE - 1) // PAGE
    check_budget(int(n * 200), what=f"tgsim {name} (~{n * 150 / 1e9:.1f} GB csv)")
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(pages):
        dest = out_dir / f"part_{i:03d}.csv"
        expected = min(PAGE, n - i * PAGE)
        if dest.exists() and count_lines(dest) == expected:
            continue
        q = urllib.parse.urlencode({"$order": ":id", "$limit": PAGE, "$offset": i * PAGE})
        curl_download(f"{DOMAIN}/resource/{dataset_id}.csv?{q}", dest, resumable=False)
        got = count_lines(dest)
        if got != expected:
            raise RuntimeError(f"{name} part {i}: {got} rows != {expected}")
        log(f"{name}: part {i + 1}/{pages} ok")
    return n


def fetch_set(name: str, dataset_id: str):
    meta = json.loads(_get(f"{DOMAIN}/api/views/{dataset_id}.json"))
    sdir = OUT / name
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "dataset_metadata.json").write_text(json.dumps(meta, indent=2))
    n = socrata_paged_csv(dataset_id, sdir / "trajectories", name)
    parts = sorted((sdir / "trajectories").glob("part_*.csv"))
    manifest_update(f"tgsim/{name}/trajectories/", {
        "source": f"TGSIM {meta['name']} ({dataset_id})",
        "url": f"{DOMAIN}/resource/{dataset_id}.csv ($order=:id, paged {PAGE})",
        "license": LICENSE,
        "size_bytes": sum(p.stat().st_size for p in parts),
        "sha256": {p.name: sha256_file(p) for p in parts},
        "notes": f"{n} rows; 0.1 s; positions in metres in a site-local frame (see data dictionary).",
    })
    seen = set()
    for att in meta.get("metadata", {}).get("attachments", []):
        fname = att["filename"]
        if fname in seen:  # the portal lists some files twice
            continue
        seen.add(fname)
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in fname)
        url = (f"{DOMAIN}/api/views/{dataset_id}/files/{att['assetId']}?download=true&filename="
               + urllib.parse.quote(fname))
        try:
            fetch_file(f"TGSIM {name} attachment", url, sdir / "attachments" / safe, license=LICENSE)
        except RuntimeError as e:
            log(f"FAILED attachment {fname}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default=",".join(SETS))
    a = ap.parse_args()

    def run():
        for name in a.sets.split(","):
            log(f"== TGSIM {name}")
            fetch_set(name, SETS[name])
        log("TGSIM done")

    main_guard(run)


if __name__ == "__main__":
    main()
