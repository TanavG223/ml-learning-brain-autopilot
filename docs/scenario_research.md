# Scenario research: what the stress test must cover

Companion to `eval/scenario_catalog.json`, which has 120 scenarios: 56 city, 34 highway and 30 for both road types. 78 are marked `simulable_now`.
This doc says where the scenarios came from, how they are organised, which matter most, which
"naive human" model to benchmark the ego against, and what the sim still needs to cover the rest.

Research-only. No sim code was changed. Every number below cites a source, and items I could not
verify against a primary text are marked **(unverified / secondary)**.

---

## 1. Sources mined

| Source | What we took | Access |
|---|---|---|
| Najm, Smith & Yanagisawa 2007, *Pre-Crash Scenario Typology* (DOT HS 810 767), https://rosap.ntl.bts.gov/view/dot/6281 | The 37-scenario typology (backbone of the catalogue); ~5.94M police-reported crashes/yr covered (2004 GES) | Typology list read from the reproduction in DOT HS 811 731 (Table 1) |
| NHTSA 2013, *Description of Light-Vehicle Pre-Crash Scenarios … V2V* (DOT HS 811 731), https://www.nhtsa.gov/sites/nhtsa.gov/files/811731.pdf | Societal cost shares, driver-factor rates (inattention, fatigue, misjudgment), EDR braking stats | Full text extracted |
| NHTSA 2013, *Depiction of Priority Light-Vehicle Pre-Crash Scenarios* (DOT HS 811 732), https://www.nhtsa.gov/DOT/NHTSA/NVS/Crash%20Avoidance/Technical%20Publications/2013/811732.pdf | **Per-scenario crashes/yr, comprehensive cost, functional years lost** (Table 1) | Full text extracted |
| NHTSA 2018, *Framework for ADS Testable Cases and Scenarios* (DOT HS 812 623), https://rosap.ntl.bts.gov/view/dot/38824 | ODD/OEDR framing; infrastructure behaviours (police direction, school zones, rail, roundabouts, signal failure) | Abstract/summary only; the full competency list was **not** read |
| Euro NCAP AEB C2C v4.3.1, VRU v4.5.1, LSS v4.3 (cdn.euroncap.com, URLs in JSON) | Exact test speeds/decels/offsets for CCRs/m/b, CCFtap, CCCscp, CCFhos/hol, CPNA/CPFA/CPNCO/CPLA/CPTA/CPRA, CBNA/CBFA/CBLA/CBTA/CBDA, CMRs/CMRb/CMFtap/CMoncoming/CMovertaking, LSS lateral speeds | Full text extracted |
| UN R157 (ALKS), https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks | Cut-in / cut-out / lead-deceleration scenario types; the "competent and careful" driver model (CCDM) | UNECE blocked automated access. Parameters taken from two papers that restate Annex 3: Olleja et al. 2024 (https://arxiv.org/abs/2406.09493) and de Gelder & Op den Camp 2024 (https://arxiv.org/abs/2409.01117) **(secondary)** |
| Shalev-Shwartz et al., RSS, https://arxiv.org/abs/1708.06374 | Safe longitudinal distance formula (Lemma 2) | arXiv HTML |
| CARLA Leaderboard 2.0 scenarios, https://leaderboard.carla.org/scenarios/ | 21 NHTSA-derived scenario types (parking cut-in/exit, door obstacle, invading turn, yield to EV, etc.) | Page read |
| Waymo: CAT methodology (https://arxiv.org/abs/2212.08148), NIEON fatal-crash reconstruction (Scanlon et al.), replay blog (https://waymo.com/blog/2021/03/replaying-real-life/) | NIEON human reference (jerk/decel/swerve limits), CAT example scenarios, the 72-crash replay outcome | PDFs extracted |
| NTSB SIR-12/01 *Wrong-Way Driving*, https://www.ntsb.gov/safety/safety-studies/Documents/SIR1201.pdf | Wrong-way frequency, alcohol, time-of-day | Full text extracted |
| IIHS red-light running, NHTSA FARS fact sheets, GHSA, FHWA work zones, NASDPTS, AAA Foundation debris, State Farm animals, Chicago dooring, Rice 2015 lane splitting, NMVCCS (URLs in JSON) | Frequency notes on the abnormal and edge-case entries | Web search summaries **(secondary)** for most |
| Green 2000 (https://doi.org/10.1207/STHF0203_1), AASHTO SSD via TxDOT manual, Markkula et al. 2016 (https://eprints.whiterose.ac.uk/102162/) | Human perception-reaction times and braking | Summaries **(secondary)** |
| NICB staged accidents (https://nicb.org/prevent-fraud-theft/staged-auto-accident-fraud), LAPD | Swoop-and-squat, panic stop, wave-on/drive-down, dual-left sideswipe | Summaries |

Not mined in depth: PEGASUS and ISO 21448 (SOTIF) triggering-condition catalogues. They mostly add
perception/ODD triggers (glare, reflections, unusual objects), which the catalogue lists under
`environment` as not yet simulable.

---

## 2. Taxonomy

Every entry has one `category`. The NHTSA 37-typology numbers map onto them as follows:

| category | entries | NHTSA typology # it covers | examples |
|---|---|---|---|
| `rear_end` | 11 | 15, 22-26 | LVS, LVD, LVM, LVA, end of queue, chain braking, tailgated ego |
| `lane_change` | 14 | 18, 19 | R157 cut-in / cut-out, drift, blind spot, fast approacher, exit dive, truck no-zone |
| `merge` | 4 | 18 | on-ramp merge (ego / other), ramp lead stops, weaving |
| `crossing_path` | 7 | 4, 5, 27, 29, 30, 31 | red-light runner, LTAP/OD both roles, SCP unsignalised, driveway pull-out |
| `turning` | 3 | 16, 28 | RTOR (ego / other), right hook by overtaker |
| `opposite_direction` | 6 | 20, 21 | centreline drift, head-on overtaker, wrong-way (highway + exit ramp), U-turn |
| `vulnerable_road_user` | 27 | 11-14 | 16 pedestrian/child, 9 cyclist (incl. door-zone), 2 motorcycle |
| `adversarial` | 10 | — | NICB staged crashes, road rage, brake-check, AV bullying, deliberate pedestrian |
| `impaired_driver` | 2 | — | drunk weaving, distracted lead |
| `special_vehicle` | 5 | — | emergency vehicles, Move Over, school bus, police stop |
| `infrastructure` | 12 | — | dilemma zone, don't-block-box, all-way stop, roundabout, work zone, rail, dark signal |
| `environment` | 8 | 9, 10, 35, 36 | debris, falling cargo, deer, small animal, friction, fog, night |
| `control_loss` | 2 | 2, 3, 6, 7 | ramp curve speed, other vehicle spins out |
| `vehicle_failure` | 5 | 1 | ego brake loss, blowout, sensor dropout, actuator latency, stalled vehicle |
| `nominal_tricky` | 4 | — | stop-and-go, exit in dense traffic, overtake truck, ego parking exit |

The breakdown is by actor role, as the brief asked. Variants get their own entry only when the **safe response differs**.
Examples: a large animal (brake hard and don't swerve) is separate from a small animal (don't brake hard
if tailgated). The ego turning left is separate from the oncoming car turning left across the ego. A wrong-way
driver on the mainline is separate from one on an exit ramp.

Each entry's `param_ranges` gives a **sweep box**. The stress runner should sample these, using a grid or
Latin hypercube, instead of replaying one canned instance. Fixed Euro NCAP test points sit inside the boxes
as regression anchors.

---

## 3. What matters most

### 3a. Top 10 by real-world frequency (police-reported crashes/yr, 2004-08 GES; DOT HS 811 732 Table 1)

| # | Scenario | crashes/yr | catalogue id |
|---|---|---:|---|
| 1 | Rear-end, lead vehicle stopped | 942,000 | `lead_vehicle_stopped` |
| 2 | Straight crossing path at non-signal | 647,000 | `straight_crossing_unsignalized` (not simulable: no stop signs) |
| 3 | Rear-end, lead vehicle decelerating | 398,000 | `lead_vehicle_decelerating` |
| 4 | Changing lanes, same direction | 336,000 | `cut_in_close`, `simultaneous_merge_same_target_lane`, `blind_spot_…` |
| 5 | Running red light | 237,000 | `red_light_runner_cross_traffic`, `stale_amber_runner_at_green_onset` |
| 6 | LTAP/OD at signal | 204,000 | `unprotected_left_turn_oncoming`, `oncoming_left_turner_crosses_ego` |
| 7 | Rear-end, lead moving slower | 202,000 | `lead_vehicle_slower_constant` |
| 7 | Turning, same direction | 202,000 | `right_hook_overtaking_vehicle`, `right_hook_cyclist` |
| 9 | LTAP/OD at non-signal | 184,000 | `oncoming_left_turner_crosses_ego` |
| 10 | Opposite direction, no maneuver | 118,000 | `oncoming_vehicle_crosses_centreline` |

Caveat: this list covers the 17 vehicle-to-vehicle scenarios only. Single-vehicle road departure, control
loss, pedestrian, cyclist and animal crashes are counted separately in NHTSA's typology. Animal strikes alone
are ~1.6-1.7M insurance claims/yr (State Farm), which would rank them near the top.

### 3b. Top 10 by severity

The table ranks by annual comprehensive societal cost (DOT HS 811 732 / 811 731), then adds fatality-heavy
scenarios from other sources.

| # | Scenario | $/yr | share of light-vehicle cost |
|---|---|---:|---:|
| 1 | SCP at non-signal | $41.1B | 14.9% |
| 2 | Rear-end LVS | $29.7B | 10.8% |
| 3 | Opposite direction, no maneuver (head-on drift) | $29.6B | 10.8% (rank 2 by functional-years lost) |
| 4 | Running red light | $18.3B | 6.6% |
| 5 | LTAP/OD non-signal | $15.5B | 5.6% |
| 6 | LTAP/OD signal | $14.8B | 5.4% |
| 7 | Rear-end LVD | $12.2B | 4.4% |
| 8 | Rear-end LVM | $10.3B | 3.8% |
| 9 | Changing lanes | $8.4B | 3.1% |
| 10 | Turning, same direction | $6.2B | 2.2% |

The two **control-loss** scenarios are excluded from the V2V ranking but carry **26.1%** of total
cost. Control loss without prior vehicle action is NHTSA's single most harmful scenario. This is why
`low_friction_wet_ice` and `other_vehicle_loses_control` matter even though we can't run them yet.

Fatality lens (deaths/yr, US):

| Cause | Deaths/yr | Source |
|---|---|---|
| Alcohol-impaired driving | 12,429 (2023) | NHTSA |
| Speeding-related | 11,775 (2023) | NHTSA |
| Pedestrians | 7,314 (2023); 77% in the dark, ~75% midblock | NHTSA, GHSA, PBIC |
| Distraction-affected | 3,275 (2023) | NHTSA |
| Red-light running | 1,119 (2024) | IIHS |
| Work zones | 899-905 (2023) | FHWA |
| Wrong-way | ~360 (in ~260 crashes); 22% of these crashes are fatal vs 0.3% overall | NTSB |
| Deer | ~150-200 | IIHS, secondary |
| Debris | ~72-125 | AAA |

**Priority for the stress gate**, combining frequency, severity and simulability today:

1. lead_vehicle_stopped
2. lead_vehicle_decelerating
3. cut_in_close
4. red_light_runner_cross_traffic
5. unprotected_left_turn_oncoming
6. oncoming_vehicle_crosses_centreline
7. ped_nearside_midblock
8. right_hook_cyclist
9. wrong_way_driver_highway
10. cut_out_reveals_stopped_vehicle

### 3c. Driver-error facts that shape NPC behaviour (DOT HS 811 731, NMVCCS-based)

- Inadequate surveillance is cited for 54.8% of drivers, rising above 65% in red-light, stop-sign, LTAP/OD and SCP crashes.
- False assumption about another road user's action: 13.1% overall; 25.8% in LTAP/OD at signal, 29.5% in right turn at signal, 25.1% in LVS.
- Misjudged gap or speed: 7.7% overall; 44.8% for right turn at signal.
- Fatigue: 9.5% overall; 26.5% in opposite-direction crashes.
- Inattention: 23.3% in LVS, 22.9% in red-light running.
- EDR data: **56% of following vehicles in LVD crashes had not braked 1 s before impact**. Drivers who did brake 2-3 s before impact averaged > 0.6 g.

These should drive NPC behaviour knobs: surveillance failure, false-assumption gap acceptance and glance-away
distraction. An NPC that only differs in speed is not realistic.

### 3d. Waymo reconstruction benchmark

Waymo replayed 72 fatal crashes as 91 simulations. As initiator, the Waymo Driver avoided all 52.
As responder it fully avoided 82%, mitigated 10%, and the remaining 8% were all rear-end strikes on a
stopped or constant-speed Waymo. The NIEON human reference prevented 62.5% of the responder conflicts it
entered, versus 75% for the Waymo Driver.

Takeaway for us: a strong ego can still be rear-ended. Score rear impacts on the ego separately (see
`ego_braking_with_tailgater`), and only count them against the ego when its braking exceeded what the hazard required.

---

## 4. Naive-human baseline model

The owner wants every scenario judged against "what a human would have done". We recommend running **three
reference drivers** on the same seed and parameters as the ego. The ego's gate is relative to them, so a
scenario that is physically unavoidable doesn't fail the ego unfairly.

### 4a. `ccdm`: UN R157 competent and careful driver (deterministic, regulatory floor)

Parameters as restated by Olleja et al. 2024 and de Gelder 2024 from R157 Annex 3 **(secondary)**:

- **Cut-in detection:** the cutter leaves the lane-keeping "wandering zone", meaning it is more than 0.375 m from its lane centre.
- **Reaction time:** 0.4 s risk perception plus 0.75 s braking delay, so 1.15 s from detection.
- **Brake gate:** braking happens only if the longitudinal TTC is below 2 s.
- **Braking profile:** jerk 12.65 m/s³ up to 7.6 m/s² (0.774 g), reached 0.6 s after onset. de Gelder models a 0.4 m/s² stage while the foot leaves the accelerator, then 7.59 m/s².
- **R157 rule:** the ALKS must not collide wherever the CCDM avoids.
- Covers: cut-in, cut-out, LVD (and by extension LVS/LVM).

### 4b. `nieon`: Waymo non-impaired, eyes-on-conflict driver (attentive upper bound)

- **Braking:** jerk -30 m/s³ to a maximum of -8.3 m/s², fitted from human near-crash data.
- **Swerving:** pure-pursuit to 4 m lateral, with lateral jerk ≤ 16 m/s³, lateral accel ≤ 6.4 m/s² and curvature ≤ 0.2 /m. Swerves that leave the road or hit fixed objects are invalid.
- **Response timing:** comes from a surprise/evidence-accumulation model (Engström et al.). Waymo publishes no fixed point value. Use the 4c distribution with the distraction term turned off.

### 4c. `naive`: realistic stochastic human (recommended default for "would a human crash here?")

**Perception-reaction time (PRT)** is lognormal, with the median set by how expected the event is (Green 2000).

| Expectancy | Median PRT | Example events |
|---|---:|---|
| fully expected | 0.75 s | lead brake lights in stop-and-go, a known signal change |
| unexpected but common | 1.25 s | lead brakes at speed, a cut-in |
| surprise intrusion | 1.5 s | pedestrian dart, red-light runner, wrong-way driver |

- Use σ_ln ≈ 0.35. This is **our assumption, to be calibrated**. It puts the 90th percentile at about 1.57× the median, which gives ~2.35 s for surprises. That is consistent with AASHTO's 2.5 s design PRT being "adequate for ~90% of drivers".
- Optionally replace the table with a looming-based accumulator (Markkula 2016 / Engström), because PRT shrinks as urgency grows. Green's fixed values overestimate PRT when TTC is under ~4 s.

**Distraction:** with probability p_inattentive = 0.27 (the GES inattention rate in 811 731), the driver is mid-glance-away when the event starts.

- Add U(1.0, 3.0) s of eyes-off time to the PRT.
- This reproduces the EDR finding that most LVD followers had not braked 1 s before impact.
- Raise p to 0.4 for the LVS and red-light scenarios, where inattention is about 23%.

**Braking:**

- Brake onset is delayed ~0.2 s after PRT for pedal travel. Green: PRT ends at pedal touch, not at deceleration.
- Jerk is sampled from U(10, 30) m/s³.
- Peak deceleration a_max ~ N(7.0, 1.0) m/s², clipped to [4.5, 9.0]. Many real drivers under-brake, and EDR shows an average above 0.6 g for early brakers.
- Routine stops use a comfortable 3.4 m/s² (AASHTO: 90% of drivers brake harder than this).

**Steering:** the naive driver brakes and rarely swerves.

- Allow a swerve with probability 0.2, and only into a lane that is visibly free.
- Use the NIEON swerve limits, scaled ×0.7.

**Impairment overlays** for NPCs and for "would a drunk human crash":

| Overlay | PRT | Other |
|---|---|---|
| Alcohol | ×1.5-2 | lateral weave 0.3-1.0 m amplitude, 3-8 s period |
| Drowsy | not applicable | micro-sleep: no response for 2-6 s, slow drift 0.1-0.4 m/s |
| Phone | not applicable | glance-away bursts of 1-4 s every 5-15 s |

### 4d. Ego safety-layer reference: RSS

d_min = [v_r·ρ + ½·a_acc·ρ² + (v_r + ρ·a_acc)² / (2·a_brake,min) − v_f² / (2·a_brake,max)]₊

The paper leaves the parameter values to regulators. Its examples use ρ = 0.5 s. Suggested defaults for our safety layer:

| Parameter | Highway | City |
|---|---|---|
| ρ | 0.5 s | 0.5 s |
| a_acc | 2 m/s² | 2 m/s² |
| a_brake,min (ego) | 4 m/s² | 4 m/s² |
| a_brake,max (others) | 8 m/s² | 8 m/s² |

Use a_brake,max ≥ 8 m/s² because the panic stop and swoop-and-squat entries deliberately brake at 7-9.5 m/s².

### 4e. Pass logic, applied to every catalogue entry

1. **Hard fails:** any at-fault ego collision where `ccdm` or `nieon` avoided, and any law violation (laws engine).
2. **Relative score:** over the sampled parameter box, ego collision rate ≤ 10% of `naive`'s, and the ego's mean impact Δv is no higher than `naive`'s where both collide.
3. **Comfort and politeness** (only when the threat was visible ≥ 4 s ahead):
   - peak decel ≤ 3 m/s²
   - no other agent forced to brake > 3 m/s²
   - min TTC > 1.0 s (the criterion de Gelder uses)
4. **Unavoidable cases** (for example `adversarial_ped_step_in` with TTC < stopping time): pass if impact speed is ≤ the baseline's and there is no secondary collision.

---

## 5. What the sim must add

Of the 120 entries, 42 can't run today. They are listed below by importance, which weighs the
real-world harm they represent against how many entries each feature unblocks.

1. **Occlusion / line-of-sight model.** Objects become visible only when unobstructed by buildings, parked cars, trucks or buses. Unblocks hidden end-of-queue, occluded oncoming in left turns, child behind parked cars, pedestrian in front of a bus, and the ball-then-child case. Pedestrian deaths are 75% midblock and mostly "sudden appearance".
2. **Non-signalised junction control.** Stop signs, all-way stops, uncontrolled junctions, dark-signal fallback, roundabouts. SCP at non-signal is the costliest single crash type ($41.1B/yr, 647k crashes) and currently has zero coverage.
3. **Curb parking lane with parked cars, door openings and driveways/alleys.** Unblocks parked-car pull-out, door into path, driveway pull-out, ego parking exit and child-from-parked-cars.
4. **Non-vehicle objects.** Static debris, cones and barrels, falling cargo, balls, with a traversability height. Unblocks debris (125 deaths/yr), work zones (~900/yr), cut-out-reveals-debris and rail crossings.
5. **Environment state.** Friction μ (rain, ice), visibility range (fog, night, glare), lighting. Control loss is 26% of societal cost, and 77% of pedestrian deaths happen in the dark.
6. **Special vehicles with semantics.** Emergency vehicle with siren and priority, school bus with stop arm, police pull-over, plus a highway shoulder and pull-over/Move-Over behaviours (with laws-engine rules).
7. **More actor kinds.** Motorcycle (dimensions, 8-9 m/s² braking, lane-splitting between lanes), child (small, fast, erratic), animals (deer with freeze/reverse, small animals).
8. **Free-body vehicle dynamics and fault injection.** Off-lane yawing for spin-outs, U-turn arcs, tyre blowout and brake fade on the ego, beyond IDM lane-following.
9. **Perception and sensor model.** Detection range, false negatives, track noise and latency, sensor dropout. Right now the ego sees ground truth, so all perception-limited SOTIF triggers are untestable.
10. **Gesture and intent semantics.** Police and flagger hand signals, wave-on, turn signals as (unreliable) intent cues.

**Scripting hooks needed even for the 78 "simulable now" entries** (cheap to add, no new subsystems):

- TTC/gap-based event triggers, such as "start the cut-in when the gap is 12 m".
- Lateral choreography: cut-in, cut-out, drift and weave profiles with a set lateral speed.
- An agent that drives **against** a lane's direction (wrong-way on highway and ramp, and backing vehicles).
- Pedestrian scripted darts, hesitations and speed overrides (runner, scooter).
- Brake profiles with brake lights disabled (panic stop).
- Multi-actor choreography (swoop and squat, chain braking).
- Ego fault knobs: brake capacity fraction, actuation delay.

The existing world already has red-light runners (`late`/`reckless`), cut-in flags, scheduled hard-brakes
and stalls. These cover the background "stress" mix but not targeted, parameter-swept scenario instances.

---

## 6. Caveats

- The R157 CCDM numbers are taken from two peer papers that restate Annex 3, not from the UNECE PDF (blocked). Verify them against R157 Annex 3 before using them as a hard gate. Olleja et al. also find the CCDM does **not** behave like a careful human in real cut-in near-crashes, while the FSM is over-careful. Treat CCDM as a regulatory floor, not ground truth.
- The NHTSA frequency and cost figures are 2004-08 GES. Absolute numbers are dated, but the relative ranking is the standard reference.
- The naive-human σ_ln, distraction probability and decel distribution are **our modelling assumptions** anchored to the cited means. Calibrate them against naturalistic data such as SHRP2 or highD before treating "beats the human" claims as quantitative.
- State laws vary on RTOR, Move Over, the cyclist passing distance (3 ft in most states) and school-bus stopping on divided roads. Pass criteria that mention laws defer to `laws/`.
