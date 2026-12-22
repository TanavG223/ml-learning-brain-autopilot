# learn/: components learned from real traffic

The first two pieces of the stack that come from data rather than hand tuning:

- **A. `LearnedPredictor`**: a multi-modal motion forecaster (6 modes, 5 s) trained on Argoverse 2,
  NGSIM and TGSIM. It runs on **numpy only**: about 0.6 ms for 40 agents.
- **B. `calibration.json`**: IDM car-following parameters, time headways, accepted lane-change gaps,
  and pedestrian and cyclist speeds measured from NGSIM, AV2 and TGSIM, plus a sampler for the simulator.

> **License:** Argoverse 2 is CC BY-NC-SA 4.0, so the predictor weights are for non-commercial research
> only (see `data/README.md`). NGSIM and TGSIM are US-government data.

## Reproduce

```bash
uv sync --group learn                                   # torch, pyarrow, scipy, pandas (training only)
uv run --group learn python -m learn.extract            # 20 s: Parquet -> runs/learn_cache/*.npz (1.9 GB; deleted after training to save disk, rebuild with this)
uv run --group learn python -m learn.train_predictor    # ~8 min on M5 Pro MPS (defaults = shipped v4 config)
uv run --group learn python -m learn.evaluate           # test split -> runs/predictor_eval/metrics.{md,json}
uv run --group learn python -m learn.calibrate          # ~3 min -> learn/calibration.json
uv run --group learn pytest tests/test_learn.py         # 10 tests incl. numpy/torch parity + 3 ms budget
```

`checkpoints/` and `runs/` are gitignored. Training writes `checkpoints/predictor.npz` (numpy inference)
and `checkpoints/predictor.pt` (the torch twin, used for the parity test). Plain `uv run pytest` works
without torch: the torch tests skip, and tests that need a missing checkpoint or json skip too.

| file | what |
|---|---|
| `predictor.py` | `LearnedPredictor` (numpy forward pass + world/agent frames), `HistoryBuffer`, `headings_from_xy`. No torch import (a test enforces this). |
| `model.py` | the torch twin used for training, with WTA loss and `.npz` export |
| `extract.py` | cuts agent-centric samples out of `datasets/processed/trajectories` |
| `train_predictor.py`, `evaluate.py`, `baselines.py` | training, metrics, CV/CA baselines |
| `calibrate.py` → `calibration.json`; `calibration.py` | Part B measurements and the sampler |
| `sim_check.py` | open-loop check of the predictor inside the simulator (reads `sim/`, changes nothing) |

## Data and splits

The data agent's conversion covered AV2 val (25 parts), NGSIM US-101 / I-80 / Lankershim and TGSIM
Foggy Bottom / I-395. **NGSIM Peachtree is not in the processed trajectories yet**, so the predictor
does not use it. Part B reads the raw NGSIM export (`datasets/ngsim/ngsim_raw.parquet`), which does
include Peachtree. AV2 train was not downloaded or converted, so the predictor is trained on a split
*of AV2 val*.

- **Split by scenario:** `crc32(scenario_id) % 100` gives 0-84 = train, 85-89 = val (model selection and
  early stopping), 90-99 = test (reported below, evaluated once per final model). NGSIM and TGSIM
  scenarios are 20 s non-overlapping windows. One vehicle can appear in neighbouring windows that fall
  in different splits, but no sample's future is shared across splits.
- **Samples:** one road user at an anchor time t0 in {2.0, 3.3, 4.6, 5.9 s} of each 11 s AV2 scenario
  (every 1.3 s for the 20 s NGSIM/TGSIM windows). Each needs the current point, at least 2 valid history
  points, and all 25 future points. Training keeps 15 % of vehicles that stay still over the whole 7 s
  window; val and test keep everything. `unknown` (static objects, background) is never a target or a
  neighbour.

| source | split | scenarios | samples | vehicle | bus/truck | cyclist | pedestrian | motorcycle |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AV2 val | train | 21,232 | 774,832 | 685,276 | 14,762 | 7,724 | 64,535 | 2,535 |
| | val | 1,241 | 68,790 | 63,072 | 997 | 443 | 4,107 | 171 |
| | test | 2,515 | 139,690 | 128,650 | 2,086 | 969 | 7,702 | 283 |
| NGSIM (US-101, I-80, Lankershim) | train / val / test | 334 / 19 / 38 | 387,572 / 22,869 / 47,943 | mostly vehicles | | 0 | 0 | |
| TGSIM (Foggy Bottom, I-395) | train / val / test | 617 / 38 / 62 | 213,036 / 14,137 / 23,721 | | | 80 / 3 / 13 | 12,140 / 824 / 1,177 | |

## Model

- **Input** per target: 2.0 s of history (21 points at 10 Hz) in the agent frame (origin at the current
  position, +x along the current heading), a validity mask, finite-difference velocities, and the type
  (vehicle, bus/truck, cyclist, pedestrian, motorcycle). It also gets the same features for the
  **4 nearest other road users within 50 m**, expressed in the target's frame. No map.
- **Network:** an MLP encoder for the target (384), a shared MLP for neighbours (192) followed by a max
  over neighbours, then an MLP decoder (1024, 1024). Two heads: 6 × 25 × 2 trajectory residuals added
  to a constant-velocity prior, and 6 mode logits. That is 2.2 M parameters (8.8 MB `.npz`).
- **Training:** winner-takes-all. Huber loss on the best mode by ADE, plus cross-entropy (×0.5) on
  choosing that mode. AdamW at 1e-3 with a cosine schedule, 80 epochs × 600k samples, batch 1024, and
  dropout 0.1 in the decoder (training only). Classes are re-weighted for sampling: bus/truck ×3,
  cyclist ×4, pedestrian ×3, motorcycle ×4; NGSIM ×0.5, TGSIM ×0.6. 30 % of samples are mirrored left
  to right. The checkpoint with the best validation score is kept. The score is the mean minFDE6 over
  vehicle, pedestrian and cyclist.

Model selection (validation only; the test split was not used to choose a model):

| run | change | best val score (minFDE6, class mean) |
|---|---|---:|
| v0 | 256/128/512, no dropout, cyclist ×8, 40 ep | 1.119 |
| v1 | 384/192/1024, otherwise v0, 60 ep | 1.134 (cyclists overfit) |
| v2 | + dropout 0.1, cyclist ×4, 40 ep | 1.056 |
| v3 | + 30 % left/right mirroring | 1.048 |
| **v4 (shipped)** | v3 for 80 epochs | **1.040** (the v3/v4 difference is within cyclist noise) |

## Results: test split

The metrics are minADE6 / minFDE6 over 5 s (25 points at 0.2 s), in metres. minADE is measured on the
minFDE mode, as in AV2. MR6 is the share of samples whose best endpoint is more than 2 m off. CV
(constant velocity from the last 0.5 s) and CA (least-squares constant acceleration over 2 s, which
stops the agent rather than reversing it) make one guess each, so their min-of-6 is just their ADE/FDE.
**The fair single-guess comparison is the model's top-1 (most probable mode) against CV.** "Moving"
means the agent really travels at least 2 m in the 5 s.

**AV2 test, all samples**

| class | n | minADE6 | minFDE6 | MR6 | top-1 ADE / FDE | CV ADE / FDE / MR | CA ADE / FDE / MR | minFDE6 − CV FDE (95 % CI, scenario bootstrap) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vehicle | 128,650 | 0.57 | 1.04 | 0.138 | 1.21 / 2.92 | 1.97 / 4.60 / 0.440 | 4.10 / 10.80 / 0.574 | −3.67 .. −3.48 |
| bus/truck | 2,086 | 1.08 | 1.75 | 0.260 | 2.32 / 5.03 | 3.27 / 7.03 / 0.705 | 7.41 / 18.49 / 0.806 | −5.68 .. −4.95 |
| cyclist | 969 | 0.67 | 1.28 | 0.178 | 1.20 / 2.71 | 1.40 / 3.07 / 0.444 | 3.82 / 9.97 / 0.770 | −2.04 .. −1.52 |
| pedestrian | 7,702 | 0.35 | 0.63 | 0.045 | 0.59 / 1.24 | 0.72 / 1.50 / 0.230 | 2.06 / 5.31 / 0.621 | −0.91 .. −0.82 |
| motorcycle | 283 | 1.09 | 2.21 | 0.343 | 2.24 / 5.63 | 3.19 / 7.59 / 0.689 | 6.53 / 17.42 / 0.809 | −6.48 .. −4.33 |

**AV2 test, moving agents only** (the harder and more relevant subset)

| class | n | minADE6 | minFDE6 | MR6 | top-1 ADE / FDE | CV ADE / FDE / MR | CA ADE / FDE / MR |
|---|---:|---:|---:|---:|---:|---:|---:|
| vehicle | 51,410 | 1.11 | 2.15 | 0.343 | 2.61 / 6.56 | 3.95 / 9.62 / 0.866 | 7.35 / 19.76 / 0.917 |
| bus/truck | 1,359 | 1.43 | 2.40 | 0.393 | 3.23 / 7.21 | 4.10 / 9.07 / 0.884 | 8.67 / 21.72 / 0.949 |
| cyclist | 714 | 0.81 | 1.58 | 0.235 | 1.49 / 3.42 | 1.65 / 3.66 / 0.543 | 4.53 / 11.93 / 0.870 |
| pedestrian | 4,602 | 0.44 | 0.81 | 0.069 | 0.76 / 1.65 | 0.85 / 1.81 / 0.290 | 2.47 / 6.43 / 0.740 |
| motorcycle | 207 | 1.41 | 2.92 | 0.469 | 2.98 / 7.55 | 4.16 / 9.99 / 0.908 | 8.32 / 22.28 / 0.957 |

**AV2 test, focal (scored) agents:** vehicles 1.09 / 2.29 / MR 0.358 (top-1 FDE 6.70 vs CV 9.64).
Pedestrians 0.33 / 0.63 / 0.045 (top-1 FDE 1.30 vs CV 1.35). Cyclists 0.70 / 1.51 / 0.188
(top-1 FDE 3.56 vs CV 3.63, n = 128).

**Other sources, test split** (minADE6 / minFDE6 / MR6; top-1 FDE vs CV FDE)

| source, class | n | model | top-1 FDE | CV FDE | CA FDE |
|---|---:|---|---:|---:|---:|
| NGSIM vehicle (freeway + Lankershim) | 46,291 | 0.82 / 1.40 / 0.169 | 4.76 | 5.52 | 9.11 |
| NGSIM truck | 1,425 | 0.69 / 1.17 / 0.112 | 3.79 | 4.22 | 7.56 |
| TGSIM vehicle (Foggy Bottom + I-395) | 21,810 | 0.38 / 0.82 / 0.065 | 2.70 | 4.78 | 4.13 |
| TGSIM pedestrian (Foggy Bottom) | 1,177 | 0.31 / 0.64 / 0.041 | 1.30 | 1.52 | 2.70 |
| TGSIM cyclist | 13 | 0.55 / 1.10 / 0.154 | 1.33 | 2.64 | 4.20 |

The full tables (all, moving, stationary and focal, for every source) are in
`runs/predictor_eval/metrics.md` after `learn.evaluate`.

**Where it does not clearly win (honest reading):**
- **Cyclists, top-1:** best-of-6 is much better than CV (CI −2.04 .. −1.52 m on AV2), but the single most
  likely mode is only slightly better than CV (moving: 3.42 vs 3.66 m FDE). On AV2 focal cyclists it is
  a tie (3.56 vs 3.63, n = 128). The mode probabilities for cyclists are weak. Train only has about 7.8k
  cyclist samples and the val/test sets have about 1k, so cyclist numbers carry about ±0.3 m of noise.
- **Pedestrians, top-1** gains over CV are small (moving 1.65 vs 1.81 m). Most of the benefit is in
  covering alternatives (MR6 0.069 vs CV 0.290).
- **Stationary agents in TGSIM:** CV is as good as or slightly better than the model for stationary
  bus/truck and cyclist (tiny n, differences under 0.1 m).
- **CA is worse than CV everywhere at 5 s.** That is expected: fitted acceleration noise blows up
  quadratically. CA is reported as asked, not as a strong baseline.
- These are not official AV2 leaderboard numbers: the history is 2 s instead of 5 s, the horizon 5 s
  instead of 6 s, the anchors and splits are our own, and there is no map. Don't compare them with
  published AV2 results.

### Inference

The numpy `predict()` for N = 40 agents, including the neighbour search and frame transforms, takes
**0.60 ms median and 0.93 ms p95** on this M5 Pro's CPU (Accelerate BLAS), measured while about 19 other
processes were loading the machine. The budget is 3 ms. Accuracy parity with torch: the maximum
trajectory difference is under 2e-3 m for the trained checkpoint (`test_trained_checkpoint_parity_and_speed`)
and under 1e-4 for random weights (`test_torch_numpy_parity`).

### Check inside the simulator (`uv run python -m learn.sim_check`)

This drives the integration path below (`HistoryBuffer` → `predict`) for 30 s of sim time per map, seed
1, without feeding the predictions back into the sim. It scores each prediction against where the sim
agents really are 5 s later. The samples are small and come from one seed.

| map | agents scored | speed median | minFDE6 median / mean | MR6 | top-1 FDE mean | CV FDE mean / MR | predict() median |
|---|---:|---:|---|---:|---:|---|---:|
| city | 107 | 1.5 m/s | 0.26 / 0.54 m | 0.047 | 1.26 m | 1.71 m / 0.206 | 0.5 ms |
| highway | 34 | 27 m/s | 3.88 / 4.13 m | **0.912** | 5.37 m | 8.09 m / 1.000 | 0.4 ms |

City traffic transfers well. **On the highway the model beats CV but rarely lands within 2 m.** Only
about 0.15 % of training samples move faster than 25 m/s: NGSIM is congested and AV2 is urban, so
TGSIM I-395 is nearly all of them. On real held-out data faster than 22 m/s (n = 667) it gets minFDE6
1.87 m against CV's 7.31 m, so this is partly a sim-versus-real behaviour gap and partly thin data.
Until highD/exiD or TGSIM I-90/94 are added, **above about 22 m/s use the learned modes only next to
the lane-following hypotheses, not instead of them.** Also note that a sim agent standing perfectly
still is predicted with about 0.3-0.5 m of drift by the top-1 mode, while CV is exact there. Real
sensors are never that clean, but in the sim CV wins on stopped agents.

## How the planner should call it

```python
import numpy as np
from learn.predictor import LearnedPredictor, HistoryBuffer, headings_from_xy

pred = LearnedPredictor.load()        # None if checkpoints/predictor.npz is missing: keep the rule-based path
hist = HistoryBuffer()                # one per world

# every sim step (any dt <= 0.1 s), for every live agent including the ego:
hist.push(world.t, [o.id for o in objs], [(o.x, o.y) for o in objs])
hist.forget([o.id for o in objs])     # occasionally, to drop dead agents

# when predicting the agents near the ego:
others = [o for o in objs if o is not ego]
H, V = hist.get([o.id for o in others], world.t)          # (N,21,2), (N,21) bool; H[:, -1] = current pose
EH, EV = hist.get([ego.id], world.t)
fut, probs = pred.predict(H, V, [o.kind for o in others], np.array([o.h for o in others]),
                          context_xy=EH, context_valid=EV, context_kinds=["car"])   # the ego as a neighbour
# fut (N, 6, 25, 2) world xy at t = 0.2 .. 5.0 s, the same as planner.predict.TIMES; probs (N, 6)
heads = headings_from_xy(fut, H[:, -1], np.array([o.h for o in others]))          # (N, 6, 25)
```

- **Kinds:** `car | truck | bus | bike | ped` (`motorcycle` also works). Unknown kinds fall back to "car".
  An agent seen for only one tick still works: velocity is treated as 0 and the CV prior is "stand still".
- **`Hyp` mapping:** one `Hyp` per mode, with `x, y = fut[i, m, :, 0/1]`, `h = heads[i, m]`,
  `valid = np.ones(25, bool)`, `label = f"learned{m}"`, and the probability stored alongside (for
  example in `risk_note`, or a new field). Modes with `probs < ~0.05` can be dropped to save collision
  checks. Keep the rule-aware hypotheses (red-light stop, crosswalk start) as well: the learned model
  has **no map and no signal state**. It reproduces typical motion, not traffic rules.
- Each call to `predict` is independent (stateless). Call it at the planner rate; the history must be
  sampled at 10 Hz, which is what `HistoryBuffer` does.

## Part B: calibration summary (`learn/calibration.json`)

Distributions are stored as `{n, mean, median, iqr: [q25, q75], quantiles: {0.01 … 0.99}}`.
The IDM fits also include bound hits, a Spearman correlation matrix, and up to 400 **joint** parameter
rows, so sampling keeps the correlations between parameters.

**IDM (per car-following segment, the longest same-leader same-lane run per follower).** The task asked
for least squares on acceleration, and that is reported. NGSIM accelerations are noisy (second
derivatives of 0.1 s positions even after a 2.1 s Savitzky-Golay filter), so that estimator piles up at
the parameter bounds (freeway: b at 6 m/s² for 72 %, s0 at 8 m for 49 %) and replays the gaps poorly. A
second estimator re-fits each segment by least squares on the **gap obtained by replaying IDM behind the
recorded leader**, starting from the acceleration fit. Its parameters are plausible, so it is marked
`recommended`. A fit is kept only when acceleration RMSE < 1.5 m/s², replayed-gap NRMSE < 0.3, and the
replay has no collision.

| facility (data) | estimator | kept / fitted | v0 m/s | T s | s0 m | a m/s² | b m/s² | gap NRMSE (median) |
|---|---|---:|---|---|---|---|---|---:|
| freeway (NGSIM US-101 + I-80) | **gap replay** | 871 / 1500 | 21.9 [14.8, 45*] | 0.97 [0.53, 1.45] | 4.0 [1.5, 7.8] | 0.95 [0.63, 1.52] | 2.5 [0.7, 6.0*] | 0.07 |
| | accel LS | 563 / 1500 | 45* [18.7, 45*] | 0.89 [0.42, 1.36] | 7.8 [4.0, 8*] | 0.58 [0.39, 0.82] | 6.0* | 0.16 |
| arterial (NGSIM Lankershim + Peachtree) | **gap replay** | 801 / 1500 | 14.0 [9.5, 45*] | 0.83 [0.37, 1.49] | 3.2 [2.3, 4.8] | 1.90 [0.93, 3.34] | 1.4 [0.5, 5.9] | 0.03 |
| | accel LS | 1028 / 1500 | 45* [12.4, 45*] | 0.98 [0.41, 1.91] | 3.0 [2.0, 4.6] | 0.61 [0.18, 1.34] | 2.6 [1.2, 6.0*] | 0.10 |
| urban (AV2, geometric leader, nominal sizes) | accel LS only | 6327 / 6799 | 25.4 [10.4, 45*] | 0.91 [0.18, 1.90] | 5.3 [1.9, 8*] | 1.09 [0.42, 1.77] | 6.0* [1.1, 6*] | n/a |

Values are median [IQR]; `*` marks the fit bound (v0 ≤ 45, s0 ≤ 8, b ≤ 6). NGSIM traffic is mostly
congested, so **v0 is weakly identified**: 40 % of freeway and 35 % of arterial gap-replay fits sit at
the v0 bound. In the sim, set v0 from the speed limit for free-flow traffic and use T, s0, a and b
from the fits. The AV2 urban fits come from short (6-11 s) segments with imputed lengths: treat them as
rough.

**Time headway in steady following** (|Δv| < 1 m/s, |a| < 0.5 m/s², one median per follower/leader pair):

| facility | net time gap s (bumper to bumper / v) | headway s (front to front) | pairs |
|---|---|---|---:|
| freeway (v > 5 m/s) | 1.63 [1.20, 2.25] | 2.19 [1.71, 2.85] | 18,727 |
| arterial (v > 3 m/s) | 1.75 [1.13, 3.10] | 2.28 [1.59, 3.62] | 3,639 |
| urban AV2 (all following, v > 3 m/s) | 2.21 [1.54, 3.01] | n/a | 3,534 |

**Accepted lane-change gaps, NGSIM freeways** (measured at the first frame in the new lane; speed at
the change is a median of 9.1 m/s, so this is congested traffic):

| type | events | front gap m | rear gap m | front gap s | rear gap s |
|---|---:|---|---|---|---|
| mainline lane change | 3,447 | 8.1 [4.8, 14.8] | 12.0 [7.6, 18.5] | 0.97 [0.63, 1.54] | 1.42 [0.95, 2.12] |
| merge from on-ramp or auxiliary lane | 1,036 | 6.0 [3.2, 10.4] | 7.5 [3.8, 12.9] | 0.93 [0.56, 1.49] | 1.21 [0.75, 2.14] |

**Vulnerable road users** (median moving speed per agent; moving means > 0.5 m/s for pedestrians and
> 1 m/s for cyclists, sustained for at least 2 s):

| | AV2 (6 US cities) | TGSIM Foggy Bottom (DC) |
|---|---|---|
| pedestrian walking speed m/s | 1.30 [1.10, 1.47], n = 49,656; share of time stationary per ped: median 0.26 | 1.72 [1.46, 1.95], n = 10,533 |
| cyclist speed m/s | 3.09 [1.73, 4.64], n = 5,369 | 4.34 [3.43, 5.51], n = 187 (includes e-scooters) |

The AV2 pedestrian figure matches the usual 1.2-1.4 m/s. TGSIM pedestrians are about 30 % faster and
never stationary. That could be the population (commuters near GWU), the way the tracks were cut, or
the coordinate scale; it has not been resolved. **Use the AV2 numbers** (which is what
`Calibration.sample` does). AV2 cyclist speeds are low because many of the tracks are slow riders at
intersections.

### Sampling in the sim

```python
from sim.calibration import Calibration
cal = Calibration.load()                         # None if calibration.json is missing
rng = np.random.default_rng(seed)
for k, v in cal.sample_idm(rng, "freeway").items():  # v0, T, s0, amax, bcomf (one joint row, ±5 %, clipped)
    setattr(veh, k, v)
veh.v0 = speed_limit * rng.uniform(0.95, 1.15)        # recommended: v0 from the road, not from congested NGSIM
ped_speed = cal.sample("pedestrian_speed", rng)       # inverse CDF over the quantiles
gap_ok = front_gap > cal.sample("lane_change_front_gap_m", rng)   # a per-driver acceptance threshold for MOBIL
```

Other keys for `sample`: `cyclist_speed`, `freeway_time_gap_s`, `arterial_time_gap_s`,
`lane_change_rear_gap_m`, `lane_change_front_gap_s`, `lane_change_rear_gap_s`.

## Limitations

- **No map, no signals, no route.** The forecaster learns typical motion from 2 s of history and 4
  neighbours. It can't know that a light is red or that a lane ends. Keep the rule-aware hypotheses next
  to it, and let the safety layer treat its probabilities as soft.
- **Training data is AV2 *val*** (AV2 train was not downloaded), plus NGSIM and TGSIM. More data, AV2
  train in particular, is the obvious next step. NGSIM Peachtree is not in the converted trajectories
  yet. TGSIM I-90/94 was not converted.
- **Domain shift to the sim:** sim agents follow lane centrelines perfectly and their headings match
  their motion. Real tracks are noisier. Only the open-loop sim check above has been run; nothing has
  been evaluated closed-loop.
- **High speed:** training data above 25 m/s is about 0.15 % of samples, which is why the highway
  results above are weak.
- Cyclist and motorcycle classes are small: about 1k and 0.3k test samples, wide CIs. The mode
  probabilities are not calibrated (no temperature fit).
- NGSIM and TGSIM test windows are next to train windows in time (different 20 s windows of the same
  recordings), which is easier than a different site would be.
- Part B: the NGSIM data is from 2005-2006, mostly congested, and its positions are noisy. The IDM
  parameters are identifiable only in the regimes the data covers. Lane-change gaps are censored at the
  study-area edges (about 2 % of events have no leader or follower in view). The AV2 urban fits use a
  geometric leader and nominal vehicle lengths.
