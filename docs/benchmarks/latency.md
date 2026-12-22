# Edge latency

Measured on **Apple M5 Pro** (15 cores, Darwin arm64), detector on `cpu` with 4 thread(s), everything else on one core. 345 planning ticks from 3 recorded drives, 40 road users tracked on average. System load was 4.5 when it started.

> This is **not** a Jetson. The target box is a Jetson AGX Orin with four cameras; nothing here has been measured on one. Run the same command there with `--provider tensorrt`.

| Stage | p50 ms | p95 ms | p99 ms | worst ms |
|---|---:|---:|---:|---:|
| perception | 32.8 | 38.1 | 39.7 | 40.4 |
| tracking | 4.3 | 13.8 | 15.7 | 17.7 |
| transport | 0.6 | 1.0 | 1.1 | 1.3 |
| brain/world | 0.2 | 0.3 | 0.4 | 0.4 |
| planner/ego | 11.8 | 36.7 | 47.3 | 49.1 |
| safety/checks | 5.6 | 12.0 | 15.6 | 21.5 |
| **end to end** | **60.7** | **83.2** | **90.7** | 95.9 |

| Budget | Limit | p50 | p95 | p99 | Met at p99 |
|---|---:|---:|---:|---:|---|
| Cameras at 30 fps: perception + tracking per picture | 33.3 ms | 37.5 | 49.8 | 53.6 | **no** |
| Planning at 10 Hz: transport + world + planner + checks | 100 ms | 20.3 | 42.1 | 54.2 | yes |
| Pictures in memory to command | 100 ms | 60.7 | 83.2 | 90.7 | yes |

Not included: camera exposure and transfer, and the car's own steering and brake delay.

Learned models on their own, 16 road users at once, one core:

| Model | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| predictor, numpy | 0.162 | 0.180 | 0.204 |
| surprise, numpy | 0.010 | 0.010 | 0.010 |
| predictor, ONNX | 0.195 | 0.467 | 0.571 |
| surprise, ONNX | 0.007 | 0.007 | 0.008 |

The messages rebuilt from the recorded pictures agreed with the recorded ones to within 0.001 on 100% of the ticks. Recordings are made with the detector on one thread; with more, the network adds up in a different order and the last digits move, so they agree but not bit for bit (with `--threads 1` they do).

Made by `python -m deploy.benchmark_edge --provider cpu --threads 4`.
