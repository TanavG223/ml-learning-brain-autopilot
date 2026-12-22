# data/: dataset ingest for fsd-remake (Phase 1)

This folder holds one download script per source, the converters that put
trajectory data into a common Parquet schema, and a DuckDB scenario index.
Downloaded files go in `datasets/`, which is gitignored and never committed.
`datasets/MANIFEST.json` records the source URL, license, size, sha256 (where
feasible) and date for every file or collection.

> **License warning: most of this data is for non-commercial research only.**
> Argoverse (CC BY-NC-SA 4.0) and every gated dataset below (Waymo, nuPlan,
> nuScenes, levelXdata, BDD100K, INTERACTION) forbid commercial use. You can
> use them to research and build this project. You cannot use them, or models
> trained on them, in a commercial product without separate permission.
> OSM data is ODbL (share-alike). NGSIM, TGSIM and NHTSA are US government data.
> comma2k19 is MIT.

## Status snapshot (2026-12-16)

Total on disk: **58.3 GB** (54.3 GiB) under `datasets/`, including 4.2 GB of converted output.

| source | status | on disk | what | license |
|---|---|---|---|---|
| NGSIM (US-101, I-80, Lankershim, Peachtree) | downloaded | 3.2 GB | 11.85M rows (11.15M after dropping exact duplicates) in 24 CSV parts, `ngsim_raw.parquet`, 9 attachments (per-site raw zips with CAD, signal timing and detector data; metadata PDFs; ortho photos). Processed videos skipped. | CC BY-SA 3.0 (as listed on the portal); US DOT |
| Argoverse 2 Motion Forecasting, val | downloaded | 6.4 GB | all 24,988 scenarios (parquet + map JSON) | CC BY-NC-SA 4.0 |
| Argoverse 2 Motion Forecasting, train | partial (stopped at budget cap) | 38.2 GB | 148,811 of 199,908 scenarios (74%) | CC BY-NC-SA 4.0 |
| NHTSA FARS / CRSS / CISS 2020–2024 | downloaded | 0.5 GB zips + 0.3 GB Parquet | 15 national CSV zips; 517 tables / 25.7M rows as Parquet | public domain |
| NHTSA pre-crash typology, DOT HS 810 767 | downloaded (Internet Archive copy) | 6.4 MB | the 37 pre-crash scenarios | public domain |
| OpenStreetMap city cores | downloaded | 0.09 GB | 13 areas: Manhattan (lower/midtown), SF, Chicago Loop, Boston, LA, Seattle, DC, Philadelphia, Phoenix, Pittsburgh, Miami, plus the Lankershim and Peachtree NGSIM sites. About 130k highway ways, 7.1k traffic signals, 3.1k turn restrictions. | ODbL 1.0 |
| FHWA TGSIM (6 sets) | downloaded (12 small I-294 L2 attachments skipped by the disk floor) | 2.35 GB | 13.8M rows. Foggy Bottom, DC: 4 urban intersections, 19k pedestrian and 311 bike/scooter tracks, an L3 AV. I-395, I-90/94 ×2, I-294 L1/L2 with ACC/AV runs. | no license listed; US Gov (FHWA) |
| comma2k19 sample | partial (on purpose) | 2.6 GB | 3 demo log parquets (66 segments); 7 whole routes / 47 one-minute segments with video from Chunk_1 | MIT |
| Argoverse 1.1 forecasting val + HD maps | downloaded (extra) | 0.68 GB | tarballs, not converted | CC BY-NC-SA 4.0 |
| Waymo Motion, nuPlan, nuScenes, highD/exiD/rounD/inD, BDD100K, INTERACTION | gated, not downloaded | — | see "Gated datasets" | non-commercial |

Converted into the common schema (`datasets/processed/trajectories/`, 3.4 GB):

| source | scenarios | rows | notes |
|---|---|---|---|
| AV2 val | 24,988 (11 s) | 71.7M | 6 cities; 133k pedestrian and 9.8k cyclist tracks |
| NGSIM | 393 (20 s windows) | 10.3M | us-101, i-80, lankershim. **Peachtree is excluded**: the public table overlays its two recording periods (see `data/convert/ngsim.py`). |
| TGSIM | 1,176 (20 s windows) | 13.8M | foggy_bottom, i395, i90_94_moving, i90_94_stationary, i294_l1, i294_l2 |
| **total** | **26,557** | **95.7M** | indexed in `datasets/index.duckdb` |

Checks (`data/convert/validate.py`): every file matches the schema and there are no duplicate
(scenario, track, timestamp) keys. NGSIM speed derived from position matches the
dataset's own v_Vel per vehicle (correlation 0.996–0.9999). TGSIM frame handedness
was checked against the real Foggy Bottom street grid.

Left undone:
- AV2 train conversion. It needs about 18 GB more, which doesn't fit under the cap; see "Converters".
- The remaining 51k AV2 train scenarios.
- 12 TGSIM I-294 L2 attachments (lane-geometry CSVs and reference PNGs). Re-run
  `data/download/tgsim.py --sets i294_l2` once free disk is above 70 GB.

## Setup

```bash
# uv project pinned to Python 3.13, separate from the rest of the repo
uv sync --project data
```

Run every script from the repo root. Downloaded files are untrusted data, so:
- the converters run with `python -I` (isolated mode: no cwd or user site on `sys.path`);
- archives are kept zipped, or extracted with member-path and symlink checks;
- nothing inside `datasets/` is ever executed.

## Download scripts (`data/download/`)

| script | source | login? | notes |
|---|---|---|---|
| `ngsim.py` | NGSIM US-101, I-80, Lankershim Blvd, Peachtree St (data.transportation.gov `8ect-6jqj`) | no | SODA API, 24 CSV parts of 500k rows, resumable per part; `--parts 10-14` lets several run in parallel. Attachments: per-site raw zips (with CAD/geometry), metadata PDFs, ortho photos. `--videos` adds about 2.1 GB of processed video. |
| `av2.py` | Argoverse 2 Motion Forecasting, `s3://argoverse/datasets/av2/motion-forecasting/` | no | Parallel unsigned S3. Skips complete files. Stops cleanly at the budget. `--split val/train/test`, `--max-gb`, `--max-scenarios`. |
| `run_av2_background.sh` | wraps `av2.py`: full val split, then train up to `$1` GB | no | `nohup data/download/run_av2_background.sh 35 > datasets/_logs/av2.log 2>&1 &` |
| `nhtsa.py` | FARS, CRSS and CISS national CSV zips (static.nhtsa.gov), plus the pre-crash typology report DOT HS 810 767 | no | `--years 2020-2024`. Zips are kept as-is; `--extract` unzips them (about 10x the size). The typology PDF comes from the Internet Archive's capture of the official nhtsa.gov URL, because nhtsa.gov and rosap block scripted downloads. |
| `osm.py` | OpenStreetMap via the Overpass API: 11 dense US city cores plus 2 NGSIM sites | no | roads, footways, signals, crossings and turn restrictions as OSM XML. `--list` shows the bboxes; rotates across Overpass mirrors. |
| `tgsim.py` | FHWA TGSIM (data.transportation.gov): Foggy Bottom DC urban, I-395, I-90/94, I-294 | no | 0.1 s Kalman-filtered trajectories with sizes and pedestrians/cyclists/scooters (Foggy Bottom), plus AV/ACC test vehicles, data dictionaries, region polygons and lane geometry. |
| `comma2k19.py` | comma2k19 on Hugging Face (`commaai/comma2k19`) | no | demo log parquets, plus whole routes cut out of `raw_data/Chunk_1.zip` with HTTP range reads (`--sample-gb`). |
| `av1.py` | Argoverse 1.1 forecasting val + HD maps (public S3) | no | optional extra; `--train` adds 3.8 GB. Not converted, because it has no agent classes. |
| `gated.py` | Waymo Open Motion (`waymo`) and any portal that gives you links (`urls`) | **yes** | runs only after you have access; see "Gated datasets" below. |

### Budget and resume

- `_common.py` enforces a **60 GiB cap on `datasets/`** and a **70 GiB free-disk
  floor**. A script that would break either limit exits with code 3 and the
  message `STOPPED (budget)`. Override with `FSD_BUDGET_GB=...` and `FSD_MIN_FREE_GB=...`.
- Every script is resumable: run the same command again. HTTP downloads use
  `curl -C -` with retries. S3/SODA downloads skip complete files and parts.
- Logs from background runs are in `datasets/_logs/<source>.log`.
- Get more AV2 train data later by raising the cap and resuming. With the
  default cap you'll also need `FSD_BUDGET_GB`:
  `FSD_BUDGET_GB=80 uv run --project data python data/download/av2.py --split train --max-gb 50`

## Common trajectory schema

Converted output is in `datasets/processed/trajectories/<source>/*.parquet` (zstd).
There is one row per agent per timestamp, sorted by (scenario_id, track_id, timestamp_s).
The full definition is in `data/convert/schema.py`.

| column | type | meaning |
|---|---|---|
| scenario_id | string | globally unique, e.g. `av2_<uuid>`, `ngsim_lankershim_00042`, `tgsim_foggy_bottom_r0_00017` |
| track_id | string | unique within the scenario |
| agent_type | string | `vehicle, pedestrian, cyclist, motorcycle, bus, truck, unknown` |
| timestamp_s | float64 | seconds since the scenario start |
| x_m, y_m | float64 | position in metres, in a right-handed planar frame that is consistent within a scenario |
| heading_rad | float64 | yaw, counter-clockwise from +x (NaN if the agent never moves) |
| vx_mps, vy_mps | float64 | velocity in the same frame |
| length_m, width_m | float32 | size |
| source | string | `av2`, `ngsim`, `tgsim` |
| location | string | AV2 city, NGSIM site, TGSIM set |
| split | string | AV2 split; `all` otherwise |
| dims_imputed | bool | true when the size is a per-type nominal value (all AV2 rows; TGSIM pedestrians, bikes and scooters) |
| is_ego | bool | AV2 recording vehicle (track `AV`) |
| is_focal | bool | AV2 focal (scored) agent; TGSIM automated or ACC-engaged test vehicle |

Per-source mapping:
- **AV2**: the city map frame. `motorcyclist` maps to motorcycle. static, background, construction and riderless_bicycle map to `unknown`. Each scenario is 11 s at 10 Hz.
- **NGSIM**: state-plane Global_X/Y in feet, converted to metres and shifted by a per-site origin (`datasets/processed/ngsim_origins.json`, which also records the assumed EPSG). Duplicate rows from the Socrata export are dropped. Tracks are split at gaps longer than 1 s. Velocity is the central difference of position, smoothed over 0.5 s. v_Class 1/2/3 maps to motorcycle/vehicle/truck. Scenarios are 20 s windows (`--window-s`).
- **TGSIM**: metres in each site's reference-image frame, with y flipped to point up. Handedness is checked against the street layout and printed. Scooters map to `cyclist`. Scenarios are 20 s windows per run.

## Converters (`data/convert/`)

```bash
uv run --project data python -I data/convert/av2.py --split val     # done
uv run --project data python -I data/convert/av2.py --split train   # documented; ~0.5x the raw size, see note
uv run --project data python -I data/convert/ngsim.py               # also writes datasets/ngsim/ngsim_raw.parquet
uv run --project data python -I data/convert/tgsim.py
uv run --project data python -I data/convert/nhtsa.py               # FARS/CRSS/CISS zips -> per-table Parquet
uv run --project data python -I data/convert/build_index.py         # rebuild datasets/index.duckdb
```

Converting AV2 train needs about 0.5 GB of Parquet per GB downloaded.
With the default 60 GB cap that does not fit next to the raw files. Either raise
`FSD_BUDGET_GB`, convert part of it (the converter writes 1000-scenario parts
in sorted order and resumes), or delete raw scenarios after conversion.

NHTSA tables end up in `datasets/processed/nhtsa/<system>/<TABLE>/year=<YYYY>/data.parquet`.
Every column is stored as a string because codes change between years.

## DuckDB index: `datasets/index.duckdb`

- `scenarios`: one row per scenario, with source, location, split, file, n_rows,
  n_tracks, `n_vehicle` / `n_pedestrian` / `n_cyclist` / `n_motorcycle` / `n_bus` /
  `n_truck` / `n_unknown`, duration_s, n_timesteps, `has_pedestrians`, `has_cyclists`,
  `has_motorcycles`, `max_density` (most agents at one timestamp),
  `max_density_road_users` (excluding `unknown`), `max_vru_density`
  (pedestrians plus cyclists), mean and max speed, and the x/y bounding box.
- `sources`: totals per source, location and split.
- `trajectories`: a view over every converted Parquet file. It uses absolute paths, so rebuild the index if the repo moves.

```sql
-- busiest urban scenes with vulnerable road users
SELECT scenario_id, location, n_pedestrian, n_cyclist, max_vru_density
FROM scenarios WHERE has_pedestrians AND has_cyclists
ORDER BY max_vru_density DESC LIMIT 20;
```

## Other raw data on disk

- `datasets/osm/*.osm`: city road networks (ODbL). Read them with osmnx or `netconvert --osm-files`.
- `datasets/nhtsa/reports/DOT_HS_810_767_pre-crash_scenario_typology.pdf`: the 37 pre-crash scenarios.
- `datasets/comma2k19/`: demo log parquet files (22 segments each) and `raw_sample/Chunk_1/<route>/<segment>/`,
  which holds video.hevc, processed_log/ and raw_log.bz2 per 1-minute segment.
- `datasets/av1/`: AV1.1 forecasting val and HD map tarballs.

## Gated datasets: sign-up steps

None of these were accessed. Each one needs **you** to register and accept its
license. After that, the commands below download into `datasets/` under the same budget rules.

| dataset | how to get access | then run |
|---|---|---|
| **Waymo Open Motion** (v1.3.x) | 1. Go to https://waymo.com/open/ and click "Access Waymo Open Dataset". 2. Sign in with a Google account and accept the Waymo Dataset License Agreement (non-commercial). 3. Install the Google Cloud CLI (`brew install --cask google-cloud-sdk`) and run `gcloud auth login` with that same account. 4. Check the current version name at https://waymo.com/open/download/. | `uv run --project data python data/download/gated.py waymo --version v_1_3_0 --split validation --max-shards 20` (files are TFRecords of `Scenario` protos; parsing needs the `waymo-open-dataset` package, and no converter is written yet) |
| **nuPlan** | 1. Create an account at https://www.nuscenes.org/sign-up. 2. Log in, open https://www.nuscenes.org/nuplan#download and accept the nuPlan terms. 3. Copy the links you want (start with maps and `nuplan-v1.1_mini`) into a text file, one per line. | `uv run --project data python data/download/gated.py urls --name nuplan --list ~/nuplan_urls.txt` |
| **nuScenes** | Same account as nuPlan. Open https://www.nuscenes.org/nuscenes#download and accept the terms of use. Copy the links (mini, CAN bus expansion, map expansion). They expire, so use them right away. | `... gated.py urls --name nuscenes --list ~/nuscenes_urls.txt` |
| **highD / exiD / rounD / inD** (levelXdata) | 1. Go to https://levelxdata.com/, choose a dataset and click "Request data". 2. Fill in the form (name, institution, purpose: non-commercial research). 3. Wait for the download link by email. | `... gated.py urls --name levelx --list ~/levelx_urls.txt` |
| **BDD100K** | Register at https://bdd-data.berkeley.edu/ (see http://bdd100k.com), log in, accept the license and copy the links for the parts you want. Labels and info are small; the videos are about 1.8 TB. | `... gated.py urls --name bdd100k --list ~/bdd_urls.txt` |
| **INTERACTION** | Fill in the request form at https://interaction-dataset.com/ ("Get the dataset": name, affiliation, intended use) and accept the license. The link arrives by email. | `... gated.py urls --name interaction --list ~/interaction_urls.txt` |

These are public but were left out to save space or effort (documented here only):
- AV2 test split, which has no future trajectories (`av2.py --split test`).
- The rest of comma2k19 (about 95 GB). Raise `--sample-gb`, or `--chunk N` for other chunks.
- NGSIM processed videos (`ngsim.py --videos`, 2.1 GB).
- Stanford Drone Dataset (campus pedestrians and cyclists, about 70 GB with videos) and ETH/UCY pedestrian sets.
- pNEUMA (Athens drone swarm, urban). Downloading it requires accepting terms on its site.
