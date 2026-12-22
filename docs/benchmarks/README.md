# Raw evidence

Reports as the evaluations wrote them, copied here because `runs/` is not in git. All were produced on an Apple M5 Pro
in December 2026 with `PYTHONHASHSEED=0`, with the trained models present.

| Report | Made by |
|---|---|
| [hazard_scenarios.md](hazard_scenarios.md) ([json](hazard_scenarios.json)) | `python -m eval.scenarios -n 10` |
| [real_crashes.md](real_crashes.md) | `python -m eval.real_crashes run --per 10000` |
| [worlds.md](worlds.md) | `python -m eval.oversee ... --baselines naive`, then `python -m eval.worlds_report` |
| [perception_compare.md](perception_compare.md) ([json](perception_compare.json)) | `python -m eval.perception_compare` |
| [ablation.md](ablation.md) ([json](ablation.json)) | `python -m eval.ablation` |
| [forgetting.md](forgetting.md) | `python -m eval.forgetting` |
| [latency.md](latency.md) | `python -m deploy.benchmark_edge` |
| [shadow.md](shadow.md) ([json](shadow.json)) | `python -m control.shadow` |

The hazard scenarios and real-crash replays are development sets. The ablation and forgetting drives are unseen: only
their totals are ever looked at.
