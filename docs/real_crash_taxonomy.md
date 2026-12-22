# Real-world crash taxonomy (summary)

Machine-readable spec: [`real_crash_taxonomy.json`](real_crash_taxonomy.json). It has 37 crash types, each with sources, frequency, road, actors, description, kinematic ranges, `kinematics_basis` and ego role.

## Frequency table

**S19** is NHTSA DOT HS 812 745 (Swanson et al. 2019, 2011–2015 FARS/GES annual average). Its percentages come from the "light vehicle in critical event" column of App. B Tables 10–11. **N07** is NHTSA DOT HS 810 767 (Najm et al. 2007, 2004 GES, Table 13). The DoTA counts are for the whole category, as ego-involved / non-ego clips (4,677 total).

| id | S19 % crashes | S19 % fatal | N07 % crashes | DoTA cat (ego/non-ego) | ego role |
|---|---|---|---|---|---|
| rear_end_lead_stopped | 18.6 | 2.5 | 16.41 | AH 417/246, ST 44/51 | striking |
| road_departure | 8.3 | **24.0** | 5.62 | OO 323/409 | striking |
| scp_unsignalized (all SCP in S19) | 7.7 | 8.4 | 4.44 | TC 951/745 | either |
| rear_end_lead_decelerating | 7.3 | 0.7 | 7.20 | AH | striking |
| ego_control_loss_low_friction | 7.1 | **15.7** | 8.90 | OO | striking |
| cut_in_lane_change | 6.2 | 1.4 | 5.69 | LA 478/248 | either |
| ltap_opposite_direction | 5.8 | 4.6 | 6.90 (3.71 sig + 3.19 non-sig) | TC | struck |
| animal_crossing | 5.2 | 0.4 | 5.13 | — | striking |
| rear_end_lead_slower | 3.8 | 2.5 | 3.53 | AH | striking |
| turning_same_direction | 3.4 | 0.8 | 3.73 | TC | either |
| ltap_lateral_direction | 3.4 | 2.1 | (in 7.32 "turning at non-sig.") | TC | either |
| turn_into_path_lateral (RTIP+LTIP) | 3.0 | 0.4 | (in 7.32) | TC | either |
| sideswipe_drift_same_direction | 2.1 | 0.7 | 1.65 | LA | either |
| backing_into_vehicle | 2.0 | 0.1 | 2.20 | — | either |
| head_on_oncoming_drift | 1.7 | **11.4** | 2.08 | OC 371/107 | struck |
| object_debris_in_lane | 1.4 | 0.6 | 0.92 | VO 48/47 | striking |
| other_vehicle_evasive_swerve | 1.4 | 0.5 | 0.95 | LA/OC | struck |
| pedestrian_crossing_midblock | 0.7 | **13.0** | 0.66 | VP 44/56 | striking |
| pull_out_from_parking | 0.6 | 0.4 | 0.81 | — | either |
| pedestrian_ego_turning | 0.5 | 1.2 | 0.29 | VP | striking |
| cyclist_crossing | 0.5 | 1.7 | 0.41 | — | striking |
| rear_end_lead_accelerating_then_stops | 0.4 | 0.1 | 0.32 | ST | striking |
| cyclist_ego_turning_right_hook | 0.4 | 0.2 | 0.31 | — | striking |
| head_on_overtaking | 0.1 | 1.2 | 0.26 | OC | struck |
| red_light_runner_crossing | null (inside SCP) | null | 4.27 | TC | struck |
| ltap_ego_turning_left | null (same crash as LTAP/OD) | null | — | TC | striking |
| rear_end_struck_from_behind, cut_out_reveals_stopped_vehicle, highway_merge_conflict, door_opening, u_turn_across_path, wrong_way_driver, oncoming_loss_of_control_crossover, pedestrian_dart_out_occluded, pedestrian_along_road, cyclist_same_direction, chain_pileup | null | null | — | various | various |

The non-null S19 shares do not overlap. Together they cover 91.6% of crashes and 94.6% of fatal crashes. The `null` types are real and common in dashcam footage, but NHTSA either does not separate them or codes them inside a parent scenario. I named the parent in each entry's `frequency.basis` and did not estimate a share.

## Key notes

- **Frequency is not the same as lethality.** Rear-end/LVS crashes are 18.6% of crashes but 2.5% of deaths. Road departure, control loss, head-on (drift), pedestrian (no maneuver) and SCP crashes are 25.5% of crashes but 72.5% of deaths. Pedestrian/no-maneuver crashes have 80 fatal per 1,000 crashes and opposite-direction/maneuver crashes 58.6 per 1,000, against 4.6 overall (S19 Table 12). A sampling weight should mix both measures.
- **Dashcam data is skewed toward intersections.** In DoTA, turning/crossing (TC) is the largest category (951 ego-involved clips), followed by lateral (478), ahead (417) and oncoming (371). Ego-involved pedestrian clips number only 44. YouTube crash compilations over-represent spectacular junction crashes and under-represent pedestrian, animal and rear-end crashes relative to police data.
- **Dataset coverage.** DADA-2000 has 2,000 clips in 54 categories; its graph is in the JSON as category ids, and the per-category counts are only published as a bar chart. "Ego-car hitting car" is its largest category. CCD has 1,500 crash clips with free-text reasons and no per-type counts. DAD has 620 crash clips from Taiwan. Nexar has 1,500 clips with no type labels.
- **Onset timing.** The Nexar dataset reports a mean alert-to-accident interval of 1.6 s, with a maximum of 4.5 s. FMVSS 127 starts its tests at TTC 5.0 s (vehicles) and 4.0 s (pedestrians). Most types therefore use `onset_ttc_s` of about [1.0, 4–5].
- **Sourced kinematics** (each entry's `kinematics_basis` names its source):
  - FMVSS 127: LVS ego speed 10–100 km/h. LVD at 50 or 80 km/h, headway 12–40 m, lead deceleration 0.3–0.5 g within 1.5 s. LVM ego speed 40–100 km/h against a lead at 20 km/h. Pedestrians walk at 5 km/h from 4 m right or run at 8 km/h from 6 m left; the child mannequin moves at 5 km/h from behind 2 parked cars spaced 1 m apart, with ego at 10–50 km/h.
  - UN R157 Annex 3: wander threshold 0.375 m, 0.4 s risk perception, 0.75 s to brake, 0.774 g with 0.6 s jerk, cut-in danger below TTC 2 s, deceleration above 5 m/s² counts as "sudden". R157 §5.2.5.2 sets the cut-in avoidance bound TTC > v_rel/(2·6) + 0.35 s.
  - Euro NCAP dooring test: cyclist at 15 km/h, 1 m from the car.
  - Left-turn gap acceptance: 6.2–7.5 s.
  - Scanlon 2021 (Waymo): LTAP impact speeds 39–51 mph. An "urgent evasive" manoeuvre is braking above 0.5 g or yaw above 8.3°/s.
  - All other ranges are marked **design assumption** in `kinematics_basis`; I found no authoritative source for them.
- **Avoidability by role** (Scanlon 2021, 72 Chandler fatal crashes): when Waymo replaced the *initiator*, it avoided 100% of crashes by following rules and selecting gaps. As *responder* it avoided 82% and mitigated 10%. The remaining 8% were all ego struck from behind, so a planner should be scored differently on `struck` scenarios.
- Related: [`scenario_research.md`](scenario_research.md) flagged its R157 CCDM numbers as unverified because they came from secondary papers. The same values (0.375 m, 0.4 s + 0.75 s, 0.774 g at 0.6 s) appear in the R157 Amend.4 Annex 3 text, now confirmed against the primary source.
