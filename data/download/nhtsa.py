"""NHTSA crash data for building crash-test scenarios.

  - FARS  (Fatality Analysis Reporting System): every fatal US crash, national CSV.
  - CRSS  (Crash Report Sampling System): nationally representative sample of
          police-reported crashes of all severities, CSV.
  - CISS  (Crash Investigation Sampling System): in-depth investigated
          passenger-vehicle tow-away crashes, CSV.
  - Pre-crash scenario typology report, DOT HS 810 767 (Najm et al., 2007),
    which defines the 37 pre-crash scenarios. The official nhtsa.gov / rosap
    URLs sit behind bot protection that refuses scripted clients, so this
    fetches the Internet Archive's byte-exact capture of the official URL
    (recorded as such in MANIFEST.json).

All are US government works (public domain). Zips are kept as-is (CSVs are
~10x larger unzipped). Use data/convert/nhtsa.py to turn them into compact
per-table Parquet, or pass --extract to unzip CSVs next to the zips
(member names validated; nothing is executed).

Usage:
    uv run --project data python data/download/nhtsa.py [--years 2020-2024] [--extract]
"""

from __future__ import annotations

import argparse

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # works under python -I too

from _common import DATASETS, fetch_file, log, main_guard, safe_extract_zip

LICENSE = "Public domain (US Government work, NHTSA)"
OUT = DATASETS / "nhtsa"
STATIC = "https://static.nhtsa.gov/nhtsa/downloads"

TYPOLOGY_OFFICIAL = ("https://www.nhtsa.gov/sites/nhtsa.gov/files/"
                     "pre-crash_scenario_typology-final_pdf_version_5-2-07.pdf")
# id_ = raw original bytes, no Wayback toolbar.
TYPOLOGY_MIRROR = "https://web.archive.org/web/20261130082036id_/" + TYPOLOGY_OFFICIAL


def urls_for(year: int) -> dict[str, str]:
    return {
        "FARS": f"{STATIC}/FARS/{year}/National/FARS{year}NationalCSV.zip",
        "CRSS": f"{STATIC}/CRSS/{year}/CRSS{year}CSV.zip",
        "CISS": f"{STATIC}/CISS/{year}/CISS_{year}_CSV_files.zip",
    }


def parse_years(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2020-2024")
    ap.add_argument("--systems", default="FARS,CRSS,CISS")
    ap.add_argument("--extract", action="store_true", help="also unzip CSVs (~10x size)")
    a = ap.parse_args()
    systems = a.systems.split(",")

    def run():
        for year in parse_years(a.years):
            for system, url in urls_for(year).items():
                if system not in systems:
                    continue
                dest = OUT / system.lower() / str(year) / url.rsplit("/", 1)[1]
                try:
                    fetch_file(f"NHTSA {system} {year}", url, dest, license=LICENSE)
                except RuntimeError as e:
                    log(f"FAILED {system} {year}: {e}")
                    continue
                if a.extract:
                    done = dest.parent / ".extracted"
                    if not done.exists():
                        n = len(safe_extract_zip(dest, dest.parent / "csv"))
                        done.write_text(str(n))
                        log(f"extracted {n} files from {dest.name}")
        try:
            fetch_file("NHTSA pre-crash scenario typology (DOT HS 810 767)", TYPOLOGY_MIRROR,
                       OUT / "reports" / "DOT_HS_810_767_pre-crash_scenario_typology.pdf",
                       license=LICENSE, official_url=TYPOLOGY_OFFICIAL,
                       notes="Internet Archive capture 2026-11-30 of the official nhtsa.gov file; "
                             "official host blocks scripted downloads.", resumable=False)
        except RuntimeError as e:
            log(f"FAILED typology report: {e}")
        log("NHTSA done")

    main_guard(run)


if __name__ == "__main__":
    main()
