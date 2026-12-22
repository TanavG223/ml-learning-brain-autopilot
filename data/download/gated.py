"""Download helpers for datasets that need a sign-up / license acceptance.

Nothing here signs up, accepts terms or stores credentials. Each subcommand
runs only after YOU have registered and been granted access (see
data/README.md, "Gated datasets", for the exact steps), and it uses
credentials/links you supply.

  waymo     Waymo Open Motion Dataset via gsutil (Google account that accepted
            the Waymo Open Dataset terms; `gcloud auth login` first).
              python data/download/gated.py waymo --version v_1_3_0 --split validation --max-shards 20
  urls      Generic resumable downloader for portals that give you (signed)
            links after login: nuPlan, nuScenes, highD/exiD/rounD/inD (levelXdata),
            BDD100K, INTERACTION. Paste one URL per line into a text file.
              python data/download/gated.py urls --name nuplan --list ~/nuplan_urls.txt
            Files land in datasets/<name>/; re-run to resume (curl -C -).

All downloads are budget-checked (60 GB cap for datasets/, 70 GB free-disk floor).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # works under python -I too

from _common import DATASETS, check_budget, fetch_file, log, main_guard

LICENSES = {
    "waymo": "Waymo Open Dataset License (non-commercial)",
    "nuplan": "nuPlan Dataset License (CC BY-NC-SA 4.0 based, non-commercial)",
    "nuscenes": "nuScenes Terms of Use (CC BY-NC-SA 4.0, non-commercial)",
    "levelx": "levelXdata research license (non-commercial, no redistribution)",
    "bdd100k": "BDD100K license (non-commercial research)",
    "interaction": "INTERACTION dataset license (non-commercial research)",
}


def waymo(a):
    if not shutil.which("gsutil"):
        sys.exit("gsutil not found: install the Google Cloud CLI, run `gcloud auth login` with the "
                 "account that accepted the Waymo Open Dataset terms, then re-run.")
    bucket = f"gs://waymo_open_dataset_motion_{a.version}/uncompressed/scenario/{a.split}/"
    out = DATASETS / "waymo_motion" / a.version / a.split
    out.mkdir(parents=True, exist_ok=True)
    ls = subprocess.run(["gsutil", "ls", "-l", bucket], capture_output=True, text=True)
    if ls.returncode != 0:
        sys.exit(f"gsutil ls failed (access not granted yet?):\n{ls.stderr}")
    shards = [(int(p[0]), p[2]) for line in ls.stdout.splitlines()
              if len(p := line.split()) == 3 and p[0].isdigit()]
    shards = shards[: a.max_shards] if a.max_shards else shards
    need = sum(s for s, uri in shards if not (out / uri.rsplit("/", 1)[1]).exists())
    check_budget(need, what=f"waymo {a.split}")
    log(f"waymo: {len(shards)} shards, {need / 1e9:.1f} GB to fetch -> {out}")
    subprocess.run(["gsutil", "-m", "cp", "-n", *[u for _, u in shards], str(out)], check=True)


def urls(a):
    lines = [l.strip() for l in Path(a.list).expanduser().read_text().splitlines()]
    for url in [l for l in lines if l and not l.startswith("#")]:
        name = Path(urllib.parse.urlparse(url).path).name or "download.bin"
        fetch_file(a.name, url, DATASETS / a.name / name,
                   license=LICENSES.get(a.name, "see data/README.md"),
                   notes="user-supplied link (gated dataset)", hash_it=not a.no_hash)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("waymo")
    w.add_argument("--version", default="v_1_3_0")
    w.add_argument("--split", default="validation",
                   choices=["training", "validation", "testing", "validation_interactive",
                            "testing_interactive", "training_20s"])
    w.add_argument("--max-shards", type=int, default=None)
    u = sub.add_parser("urls")
    u.add_argument("--name", required=True, help="output dir under datasets/, e.g. nuplan")
    u.add_argument("--list", required=True, help="text file, one URL per line")
    u.add_argument("--no-hash", action="store_true")
    a = ap.parse_args()
    main_guard(lambda: {"waymo": waymo, "urls": urls}[a.cmd](a))


if __name__ == "__main__":
    main()
