"""OpenStreetMap road networks for dense US city cores (future sim maps).

Uses the Overpass API to pull, per city bounding box:
  - every way tagged highway=* (roads, footways, cycleways, crossings),
  - all their nodes (incl. tagged nodes: traffic_signals, stop, crossing, ...),
  - turn-restriction relations.
Output is plain OSM XML (`<city>.osm`), readable by SUMO netconvert,
osmnx, CARLA's OSM importer, etc. Small: a few MB to a few tens of MB each.

Usage:
    uv run --project data python data/download/osm.py [--cities manhattan,sf_downtown]
    uv run --project data python data/download/osm.py --list

License: ODbL 1.0, (c) OpenStreetMap contributors. Attribution required;
derived databases must stay under ODbL (share-alike).
"""

from __future__ import annotations

import argparse
import subprocess
import time
import urllib.parse

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # works under python -I too

from _common import DATASETS, UA, check_budget, log, main_guard, manifest_update, sha256_file

LICENSE = "ODbL 1.0 (c) OpenStreetMap contributors"
OUT = DATASETS / "osm"
ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

# name: (south, west, north, east, description)
CITIES = {
    "manhattan_lower_midtown": (40.700, -74.020, 40.770, -73.960, "Lower + Midtown Manhattan, NYC"),
    "sf_downtown": (37.770, -122.430, 37.812, -122.385, "Downtown San Francisco (FiDi, SoMa, Tenderloin)"),
    "chicago_loop": (41.865, -87.645, 41.900, -87.612, "Chicago Loop + River North"),
    "boston_downtown": (42.345, -71.075, 42.370, -71.045, "Downtown Boston + Back Bay"),
    "la_downtown": (34.035, -118.270, 34.062, -118.235, "Downtown Los Angeles"),
    "seattle_downtown": (47.596, -122.350, 47.622, -122.322, "Downtown Seattle"),
    "dc_downtown": (38.890, -77.045, 38.910, -77.010, "Downtown Washington DC"),
    "philly_center_city": (39.945, -75.180, 39.960, -75.140, "Center City Philadelphia"),
    "phoenix_downtown": (33.440, -112.085, 33.460, -112.060, "Downtown Phoenix (robotaxi ODD)"),
    "pittsburgh_downtown": (40.435, -80.010, 40.450, -79.985, "Downtown Pittsburgh (Argoverse city)"),
    "miami_downtown": (25.760, -80.200, 25.790, -80.185, "Downtown Miami (Argoverse city)"),
    # NGSIM arterial sites, to give the NGSIM trajectories a road network.
    "ngsim_lankershim": (34.128, -118.368, 34.148, -118.355, "Lankershim Blvd, Universal City (NGSIM)"),
    "ngsim_peachtree": (33.768, -84.392, 33.790, -84.380, "Peachtree St, Midtown Atlanta (NGSIM)"),
    # a whole downtown plus its freeway ring: Uptown Charlotte, I-277 inner loop, I-77
    "charlotte_uptown": (35.198, -80.875, 35.252, -80.815, "Uptown Charlotte + I-277 loop + I-77, NC"),
}


def query(s, w, n, e) -> str:
    bbox = f"{s},{w},{n},{e}"
    return (
        "[out:xml][timeout:300][maxsize:536870912];\n"
        f"(way[\"highway\"]({bbox});\n"
        f" relation[\"type\"=\"restriction\"]({bbox});\n"
        f" node[\"highway\"~\"traffic_signals|stop|give_way|crossing|turning_circle\"]({bbox});\n"
        ");\n(._;>;);\nout body;\n"
    )


def fetch_city(name: str):
    s, w, n, e, desc = CITIES[name]
    dest = OUT / f"{name}.osm"
    if dest.exists() and dest.stat().st_size > 10_000:
        log(f"skip (exists): {dest.name}")
        return
    check_budget(200 * 1024**2, what=f"osm {name}")
    data = urllib.parse.urlencode({"data": query(s, w, n, e)})
    tmp = dest.with_suffix(".osm.part")
    for attempt in range(9):
        ep = ENDPOINTS[attempt % len(ENDPOINTS)]
        log(f"{name}: POST {ep} (attempt {attempt + 1})")
        r = subprocess.run(["curl", "--http1.1", "-fsS", "-A", UA, "--max-time", "900", "--data", data,
                            "-o", str(tmp), ep])
        if r.returncode == 0 and tmp.exists():
            head = tmp.read_bytes()[:400]
            tail = tmp.read_bytes()[-200:]
            if b"<osm" in head and b"</osm>" in tail and b"<remark>" not in tail:
                tmp.replace(dest)
                break
            log(f"{name}: incomplete/error response, retrying")
        time.sleep(30 * (attempt + 1))
    else:
        raise RuntimeError(f"overpass failed for {name}")
    manifest_update(str(dest.relative_to(DATASETS)), {
        "source": "OpenStreetMap via Overpass API",
        "url": ep,
        "license": LICENSE,
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "notes": f"{desc}; bbox S,W,N,E = {s},{w},{n},{e}; highway ways + nodes + turn restrictions.",
    })
    log(f"{name}: {dest.stat().st_size / 1e6:.1f} MB")
    time.sleep(10)  # be polite to the public Overpass servers


def fetch_buildings(name: str):
    """Building footprints (+ height / levels tags) of a city box -> <city>_buildings.json (Overpass JSON,
    every way with its geometry inline). Used to draw the real city blocks in the 3D view."""
    s, w, n, e, desc = CITIES[name]
    dest = OUT / f"{name}_buildings.json"
    if dest.exists() and dest.stat().st_size > 10_000:
        log(f"skip (exists): {dest.name}")
        return
    check_budget(300 * 1024**2, what=f"osm buildings {name}")
    bbox = f"{s},{w},{n},{e}"
    q = ("[out:json][timeout:300][maxsize:536870912];\n"
         f"(way[\"building\"]({bbox});\n relation[\"building\"]({bbox});\n);\nout tags geom;\n")
    data = urllib.parse.urlencode({"data": q})
    tmp = dest.with_suffix(".json.part")
    for attempt in range(9):
        ep = ENDPOINTS[attempt % len(ENDPOINTS)]
        log(f"{name} buildings: POST {ep} (attempt {attempt + 1})")
        r = subprocess.run(["curl", "--http1.1", "-fsS", "-A", "osm-research-client/0.1", "--max-time", "900",
                            "--data", data, "-o", str(tmp), ep])
        if r.returncode == 0 and tmp.exists():
            raw = tmp.read_bytes()
            if raw[:200].lstrip().startswith(b"{") and b'"elements"' in raw[:2000] and raw.rstrip().endswith(b"}") \
                    and b'"remark"' not in raw[-400:]:
                tmp.replace(dest)
                break
            log(f"{name} buildings: incomplete/error response, retrying")
        time.sleep(30 * (attempt + 1))
    else:
        raise RuntimeError(f"overpass failed for {name} buildings")
    manifest_update(str(dest.relative_to(DATASETS)), {
        "source": "OpenStreetMap via Overpass API",
        "url": ep,
        "license": LICENSE,
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "notes": f"{desc}; bbox S,W,N,E = {s},{w},{n},{e}; building footprints with tags.",
    })
    log(f"{name} buildings: {dest.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", default=",".join(CITIES))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--buildings", action="store_true", help="fetch building footprints instead of roads")
    a = ap.parse_args()
    if a.list:
        for k, v in CITIES.items():
            print(f"{k:28s} {v[:4]}  {v[4]}")
        return

    def run():
        OUT.mkdir(parents=True, exist_ok=True)
        failed = []
        for c in a.cities.split(","):
            try:
                (fetch_buildings if a.buildings else fetch_city)(c)
            except RuntimeError as e:
                log(f"FAILED {c}: {e}")
                failed.append(c)
        log(f"OSM done; failed: {failed}")

    main_guard(run)


if __name__ == "__main__":
    main()
