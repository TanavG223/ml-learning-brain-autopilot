# Random worlds: planner next to a simple baseline

200 generated worlds (seeds 12000–12199), each with its own roads, weather and traffic, driven for up to 4 minutes by both drivers. A drive ends early at a crash.

| | Planner | NaiveDriver (simple baseline) |
|---|---:|---:|
| Kilometres driven | 256 | 276 |
| Worlds with a crash (95% interval) | 10 (5.0%, 2.7–9.0) | 86 (43.0%, 36.3–49.9) |
| Crashes per 100 km | 3.9 | 31.1 |
| … first crash is `at_fault` | 2 | 73 |
| … first crash is `head_on_by_wrong_way` | 0 | 3 |
| … first crash is `hit_while_stopped` | 2 | 0 |
| … first crash is `rear_ended` | 6 | 6 |
| … first crash is `sideswiped_by_lane_changer` | 0 | 3 |
| … first crash is `struck_from_side` | 0 | 1 |
| Near misses | 16 | 138 |
| Missed turns | 9 | 49 |
| Stood still over 75 s | 11 | 8 |
| Traffic-law violations | 14 | 613 |

World by world: only the planner crashed in 0, only the baseline in 76, both in 10, neither in 114.

Crash categories come from the simulator's own judge (`at_fault` = the ego caused it). The other traffic is scripted and includes erratic and wrong-way drivers, so some crashes cannot be avoided.
