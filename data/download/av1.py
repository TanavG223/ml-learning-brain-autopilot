"""Argoverse 1.1 motion forecasting (public S3, no sign-in) - optional extra.

AV1.1 forecasting = 324k 5 s sequences from Pittsburgh + Miami at 10 Hz,
CSV per sequence (AGENT / AV / OTHERS; no object classes, so it is not
converted to the common schema - AV2 supersedes it). Kept as tarballs:
    hd_maps.tar.gz                   17 MB   vector maps for both cities
    forecasting_val_v1.1.tar.gz     660 MB   39k sequences
    forecasting_train_v1.1.tar.gz   3.8 GB   205k sequences  (--train)

Usage:
    uv run --project data python data/download/av1.py [--train]
Extract safely (no absolute paths / links) with:
    uv run --project data python -I -c "import tarfile,sys; tarfile.open(sys.argv[1]).extractall(sys.argv[2], filter='data')" \
        datasets/av1/forecasting_val_v1.1.tar.gz datasets/av1/

License: CC BY-NC-SA 4.0 (Argoverse terms of use; non-commercial).
"""

from __future__ import annotations

import argparse

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # works under python -I too

from _common import DATASETS, fetch_file, log, main_guard

BASE = "https://s3.amazonaws.com/argoverse/datasets/av1.1/tars/"
LICENSE = "CC BY-NC-SA 4.0 (Argoverse terms of use; non-commercial)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    a = ap.parse_args()
    files = ["hd_maps.tar.gz", "forecasting_val_v1.1.tar.gz"] + (["forecasting_train_v1.1.tar.gz"] if a.train else [])

    def run():
        for f in files:
            fetch_file("Argoverse 1.1 forecasting", BASE + f, DATASETS / "av1" / f, license=LICENSE)
        log("AV1 done")

    main_guard(run)


if __name__ == "__main__":
    main()
