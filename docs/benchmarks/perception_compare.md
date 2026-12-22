# The same hazards, seen with different eyes

## Hazard scenarios (`eval/scenarios`)

| Eyes | Runs | Crashes | Crash rate (95%) | At fault | Near misses | Reaction, median | Age of what it sees | Seeing, p50 / p95 | Thinking, p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground truth | 196 | 1 | 0.5% (0.1–2.8) | 0 | 5 (2.6%) | 0.10 s | – | – / – ms | 2 / 5 ms |
| Geometric cameras | 196 | 2 | 1.0% (0.3–3.6) | 1 | 5 (2.6%) | 0.15 s | – | – / – ms | 2 / 5 ms |
| Pixel perception | 196 | 24 | 12.2% (8.4–17.6) | 15 | 2 (1.0%) | 0.95 s | 100 ms | 112 / 120 ms | 4 / 10 ms |

## Real crashes (`eval/real_crashes`)

| Eyes | Runs | Crashes | Crash rate (95%) | At fault | Near misses | Reaction, median | Age of what it sees | Seeing, p50 / p95 | Thinking, p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground truth | 200 | 0 | 0.0% (0.0–1.9) | 0 | 6 (3.0%) | 0.10 s | – | – / – ms | 2 / 3 ms |
| Geometric cameras | 200 | 0 | 0.0% (0.0–1.9) | 0 | 6 (3.0%) | 0.10 s | – | – / – ms | 2 / 4 ms |
| Pixel perception | 200 | 15 | 7.5% (4.6–12.0) | 7 | 9 (4.5%) | 0.90 s | 100 ms | 113 / 121 ms | 3 / 7 ms |

Near miss: bodies closer than 0.5 m without touching. Reaction: from the moment the hazard can be seen. Seeing and thinking times were taken with several drives running at once (load 7), so they are higher than on a free machine: see `deploy/LATENCY.md`.

Same scenarios, seeds and brain in every row. The pictures come from our own renderer and the detector was trained on synthetic pictures of the same kind (from other seeds). It has never seen a real photograph; these numbers say nothing about real cameras.
