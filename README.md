<h1><img src="assets/icon.svg" width="34" height="34" alt=""> ML Learning Brain Autopilot</h1>

**A four-camera self-driving brain that pairs learned models with a safety-checked planner, built sim-first to retrofit
onto ordinary cars through an edge compute box and [`opendbc`](https://github.com/commaai/opendbc). Every claim is
measured: ablations, confidence intervals, real crash data and read-only shadow mode.**

[![CI](https://github.com/TanavG223/ml-learning-brain-autopilot/actions/workflows/ci.yml/badge.svg)](https://github.com/TanavG223/ml-learning-brain-autopilot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)
![PyTorch to ONNX](https://img.shields.io/badge/PyTorch-%E2%86%92%20ONNX-ee4c2c.svg)

![Seven seconds of a live drive: the car in a generated world with its four camera views](docs/media/drive.gif)

## At a glance

| | |
|---|---|
| Real NHTSA crashes replayed at recorded speeds (development set) | **0 of 2,573** crashed; a simple scripted baseline crashed in 340 |
| 200 generated worlds on never-used seeds | crashed in **10**; the baseline crashed in 86 |
| Unseen, hazard-packed exam drives (the hardest test) | about **29 crashes per 100 drives** |
| What the learned motion forecaster is worth | **5.0 fewer crashes per 100 drives** (95% CI 0.8 to 10.8) |
| Cost of seeing through pixels instead of exact positions | crash rate **1.0% → 12.2%** |
| Pictures to driving command, Apple M5 Pro | **91 ms** p99 |
| Shadow mode on recorded human driving | 39 scored minutes, 0 emergency calls, nothing sent to a car |

## What this project demonstrates

- **Machine learning end to end:** data ingest from public driving datasets, a PyTorch motion forecaster and camera
  detector, ONNX export, and on-device inference.
- **Evaluation that can say no:** paired ablations with bootstrap intervals, a forgetting test, unseen exam seeds, and
  negative results reported as such.
- **Systems design:** the driving brain is a separate process behind a one-line-per-message JSON protocol, with tests
  that enforce the boundary.
- **Deployment thinking:** camera calibration, CAN decoding through opendbc, a per-stage latency budget, and a shadow mode
  that cannot actuate.

## How it works

The driving brain (`ProcessBrain`) runs as its own program. Each tick it gets one JSON line with what the four cameras can
see, and answers with one JSON line saying what to do. It cannot import the simulator.

**Status:** research code. It drives in its own simulator and replays recorded human drives in shadow mode. It has never
controlled a car, and there is no code here that can send a command to one.

![The live view: the car in a generated world, its four camera views and the 2nd Brain sidebar](docs/media/live-view.png)

## What is in it

- **Planner and safety layer:** predicts other road users, scores candidate paths, and checks every candidate for collision
  and stopping distance before one is chosen.
- **Perception:** a small detector (ONNX), tracker and map matcher that turn four rendered camera pictures into the same
  messages the brain gets from the simulator.
- **Learned parts:** a motion forecaster, a surprise model for odd behaviour, a handful of beliefs counted from
  experience, and practice on its own mistakes. Each one is measured by switching it off.
- **Simulator:** generated worlds (roads, biomes, weather, traffic), real cities from OpenStreetMap, state traffic laws,
  scripted hazards, replayed real crashes, and an independent crash judge.
- **Hardware path:** camera calibration, CAN decoding, shadow mode and a latency benchmark.

## Architecture: the brain and the world share nothing

```mermaid
flowchart LR
    subgraph SIM["Simulator process: may see everything"]
        W["World<br/>roads, traffic, weather"] --> R["4-camera rig<br/>field of view, range, occlusion"]
        J["Crash judge and laws engine"]
        V["3D viewer"]
        W --- J
        W --- V
    end
    subgraph BRAIN["ProcessBrain: python -m brain.service (import guard)"]
        T["Road picture and tracks"] --> F["Motion forecaster<br/>surprise model"] --> P["Planner"] --> S["Safety checks"]
    end
    R == "one JSON line: own car state + what the cameras see" ==> T
    S == "one JSON line: acceleration, steering, signals, reason" ==> W
    CAR["Recorded human drive<br/>CAN, radar, position (read-only)"] -. "same message format (shadow mode)" .-> T
```

[`tests/test_separation.py`](tests/test_separation.py) checks that neither side imports the other, that no project module
is loaded by both, that the brain in its own process drives exactly as it does in-process, and that only plain data crosses
the wire. At start the brain is also sent the lane-level map, as a navigation system would carry it.

## Results

Raw reports are in [`docs/benchmarks/`](docs/benchmarks/).

### Safety batteries (development sets)

| Battery | Planner crashes | Simple baseline (`NaiveDriver`) |
|---|---:|---:|
| 98 hazard scenarios × 10 draws ([report](docs/benchmarks/hazard_scenarios.md)) | **1 / 980** | 375 / 980 |
| 2,573 real NHTSA CISS crashes, replayed at recorded speeds ([report](docs/benchmarks/real_crashes.md)) | **0 / 2,573** | 340 / 2,573 |

These are not held-out scores: fixes were made by looking at these scenarios. The one hazard-battery crash is a
road-rage swerve that instant full braking does not avoid either.

### Generated worlds ([report](docs/benchmarks/worlds.md))

200 worlds from seeds no earlier run had used, each with its own roads, weather and traffic, up to 4 minutes each.

| | Planner | Simple baseline (`NaiveDriver`) |
|---|---:|---:|
| Worlds with a crash (95% CI) | **10, 5.0% (2.7–9.0)** | 86, 43.0% (36.3–49.9) |
| … caused by the driver itself | 2 | 73 |
| Crashes per 100 km | 3.9 | 31.1 |
| Missed turns | 9 | 49 |
| Traffic-law violations | 14 | 613 |
| Stood still over 75 s | 11 | 8 |

There was no world where only the planner crashed. It does get stuck for long stretches more often than the baseline.

### What seeing through cameras costs ([report](docs/benchmarks/perception_compare.md))

Same scenarios, same seeds, same brain. Only the eyes change.

| Eyes | Hazard runs: crashes (95% CI) | Real-crash runs: crashes (95% CI) | Median reaction |
|---|---:|---:|---:|
| Ground truth (no car has this) | 1 / 196, 0.5% (0.1–2.8) | 0 / 200 (0.0–1.9) | 0.10 s |
| Geometric cameras (what four cameras could see, exact positions) | 2 / 196, 1.0% (0.3–3.6) | 0 / 200 (0.0–1.9) | 0.15 s |
| **Pixel perception** (rendered pictures → detector → tracker) | **24 / 196, 12.2% (8.4–17.6)** | **15 / 200, 7.5% (4.6–12.0)** | **0.95 s** |

The live demo uses geometric cameras by default. Pixel perception is the weak link.

### What each learned part is worth ([report](docs/benchmarks/ablation.md))

Unseen drives with hazards composed at random (5 blocks × 24 drives, 1.5 minutes each, the same drives for every row).

| Switched off | Crashes per 100 drives (95% CI) | Change (paired, 95% CI) |
|---|---:|---:|
| nothing (everything on) | 29.2 (19.2–40.0) | |
| motion forecaster | 34.2 (23.3–45.0) | **+5.0 (+0.8 to +10.8)** |
| surprise model | 33.3 (22.5–45.0) | +4.2 (0.0 to +9.2) |
| beliefs | 29.2 (19.2–40.0) | 0.0 (0.0 to 0.0) |
| practice tuning | 29.2 (19.2–40.0) | 0.0 (−3.3 to +3.3) |
| everything learned | 36.7 (25.0–48.4) | **+7.5 (+2.5 to +13.3)** |

A [forgetting test](docs/benchmarks/forgetting.md) (learn on city streets, then on motorways in bad weather, then go back)
found no measurable forgetting, and no measurable gain from the learning either.

### Latency ([report](docs/benchmarks/latency.md))

Apple M5 Pro, ONNX on CPU with 4 threads, four pictures in memory to a command.

| Stage (ms) | p50 | p95 | p99 |
|---|---:|---:|---:|
| Perception (ONNX) | 32.8 | 38.1 | 39.7 |
| Tracking | 4.3 | 13.8 | 15.7 |
| Planner | 11.8 | 36.7 | 47.3 |
| Safety checks | 5.6 | 12.0 | 15.6 |
| **Pictures → command** | **60.7** | **83.2** | **90.7** |

Planning and end-to-end fit their budgets; perception plus tracking (54 ms p99) does not fit a 30 fps camera (33 ms).

### Shadow mode ([report](docs/benchmarks/shadow.md))

The planner rides along on recorded human highway and city driving ([comma2k19](https://github.com/commaai/comma2k19)),
39 scored minutes of 46. Nothing is sent to any car.

| | |
|---|---|
| Acceleration, RMS difference from the human | 0.86 m/s² |
| Within 1 m/s² of the human | 76% of the time |
| Steering wheel, RMS difference above 8 m/s | 3.0° |
| Sideways distance after 1 / 2 / 3 s, RMS | 0.06 / 0.08 / 0.09 m |
| Planner emergencies | 0 in 23,175 ticks |
| Planner brakes where the human does not | 16.1 times per 10 minutes |

## Honest limitations, and what actually learns

**What moves the needle**
- The **motion forecaster** makes a measurable difference. So does having the learned parts at all.
- The **surprise model** probably helps; its interval touches zero.

**What does not yet**
- The **beliefs** and the **practice tuning** made no measurable difference in the ablation.
- [`brain2/journal.py`](brain2/journal.py), the thoughts and concepts in the 2nd Brain, is an **audit log**. It records
  what the car decided and whether a crash followed. It does not change the driving.
- Nothing is learned online in the car. The forecaster and surprise model are trained offline and frozen.

**What the numbers do not show**
- The scripted batteries flatter the planner. On **unseen** exam drives it still crashes about **29 times per 100**
  hazard-packed drives.
- Everything except shadow mode is simulation.
- The brain is told its own position and lane exactly. There is no localisation here.
- The detector was trained on pictures from this repo's own renderer. It has never seen a real photograph.
- Shadow mode uses the recorded car's **radar** for other vehicles (forward only), not cameras, takes the lane from where
  the human drove, and does not know about lights or signs. It brakes far more often than the human did, and that is not
  explained away.
- Latency is measured on a laptop, not the edge box, and perception does not fit a 30 fps camera budget.
- No safety certification, no functional-safety process. Do not put this in a car.

![The 2nd Brain: crashes, lessons, beliefs and exam results as a linked graph](docs/media/brain.png)

## Quickstart

Needs [uv](https://docs.astral.sh/uv/), Python 3.13 (uv fetches it) and [pnpm](https://pnpm.io/) for the viewer.

```bash
git clone https://github.com/TanavG223/ml-learning-brain-autopilot && cd ml-learning-brain-autopilot
uv sync --group perception
(cd viz && pnpm install && pnpm build)
FSD_DEFAULT_MAP=osm:random PORT=8790 uv run python -m server.forever
```

Open <http://127.0.0.1:8790>. Generated worlds need no downloads.

**Trained weights and datasets are not in this repo.** A fresh clone drives without the motion forecaster and surprise
model (roughly the "everything learned" off row above), and pixel perception is unavailable until you train the detector.
Your numbers will therefore differ from the tables.

## Reproduce

```bash
uv run --group perception pytest -q                     # tests (those needing data or weights skip)

export PYTHONHASHSEED=0 FSD_BRAIN2_WRITE=0              # deterministic, and leave the brain's memory alone
uv run python -m eval.scenarios -n 10                   # hazard battery
uv run python -m eval.real_crashes run --per 10000      # real crashes (cases are in the repo)
uv run python -m eval.oversee --worlds 200 --seed0 12000 --profile mix --baselines naive --out runs/worlds.jsonl
uv run python -m eval.worlds_report runs/worlds.jsonl   # generated worlds against the baseline
uv run python -m eval.ablation                          # ablations (needs the trained models)
uv run python -m eval.forgetting                        # forgetting test
```

Training and the pieces that need it:

```bash
uv run python -m harness.camera_data --sets 2400                 # synthetic camera pictures
uv run --group learn python -m perception.net train --epochs 10  # detector
uv run --group learn python -m perception.net export
uv run --group learn python -m learn.extract                    # needs the datasets, see data/README.md
uv run --group learn python -m learn.train_predictor             # motion forecaster
uv run python -m learn.train_surprise                            # surprise model
uv run --group perception python -m eval.perception_compare
uv run --group perception python -m deploy.benchmark_edge
uv run --group learn --group hardware python -m control.shadow   # needs comma2k19
```

## Layout

| Folder | What |
|---|---|
| `brain/` `planner/` `safety/` `nav/` `control/` `perception/` `hardware/` | the brain side: nothing here may import the simulator |
| `sim/` `laws/` | the world, the camera rig, traffic law |
| `harness/` `server/` `viz/` | the plug between the two, the live server and the 3D viewer |
| `eval/` `tests/` `deploy/` | evaluations, tests, latency benchmark |
| `learn/` `brain2/` | training, practice, beliefs and the 2nd Brain |
| `data/` | download and convert scripts |

More: [camera rig](docs/hardware_cameras.md) · [shadow mode](docs/shadow_mode.md) · [maps](docs/osm_maps.md) ·
[real-crash taxonomy](docs/real_crash_taxonomy.md)

## Licence and data

Code is [MIT](LICENSE). The data it can use is not all free for any use:

- **Argoverse 2** motion forecasting data is **CC BY-NC-SA 4.0 (non-commercial)**. Weights trained on it, including the
  motion forecaster behind the numbers above, inherit that restriction.
- OpenStreetMap data is ODbL, © OpenStreetMap contributors.
- NHTSA (CISS) and FHWA (NGSIM, TGSIM) data are US government works; `eval/real_crash_cases.json` and
  `learn/calibration.json` are derived from them.
- comma2k19 is MIT.
