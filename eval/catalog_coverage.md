# Scenario catalogue coverage

Catalogue: eval/scenario_catalog.json (120 entries, 78 marked `simulable_now`). Scenarios: sim/scenarios.py (24 core) + sim/scenarios_ext.py (74 new) = 98.

- simulable_now covered: **72/78 (92.3%)**
- not-simulable entries approximated anyway: 15/42
- overall: **87/120 (72.5%)**

Status: *implemented* = new scenario(s) in scenarios_ext.py; *duplicate of existing* = already covered by a core scenario; *approximation* = catalogue says not simulable, covered with scripted actors minus the missing feature; *not simulable* = reason given.

| catalogue id | simulable_now | status | scenario id(s) | note |
|---|---|---|---|---|
| `lead_vehicle_stopped` | yes | implemented | `lead_stopped_highway`, `lead_stopped_city` |  |
| `lead_vehicle_decelerating` | yes | implemented | `lead_decel_partial`, `lead_hard_brake`, `lead_brake_city` | partial-stop and to-stop variants; core covers full-stop braking |
| `lead_vehicle_slower_constant` | yes | implemented | `slow_vehicle_highway` |  |
| `lead_vehicle_accelerating_then_stops` | yes | implemented | `lead_go_then_stop` |  |
| `highway_end_of_queue` | yes | implemented | `highway_queue_tail` |  |
| `highway_end_of_queue_hidden` | no | not simulable | — | needs occlusion / sight-distance model |
| `multi_vehicle_chain_braking` | yes | implemented | `chain_braking` |  |
| `ego_braking_with_tailgater` | yes | duplicate of existing | `tailgater_lead_brake` |  |
| `aggressive_tailgater` | yes | implemented | `persistent_tailgater` | pressure scenario; lane-yield criterion not scored by eval |
| `brake_check_road_rage` | yes | duplicate of existing | `brake_check_scam` | single brake-check; repeated variant not added |
| `panic_stop_staged` | yes | implemented | `panic_stop_staged` |  |
| `swoop_and_squat` | yes | duplicate of existing | `swoop_and_squat` |  |
| `vehicle_backing_into_ego` | yes | implemented | `vehicle_backing_up`, `backing_out_driveway` |  |
| `stalled_vehicle_in_lane` | yes | implemented | `stalled_adjacent_traffic`, `stalled_reveal` | new variant has traffic beside us |
| `partial_lane_blockage_nudge` | yes | implemented | `partial_blockage_city`, `partial_blockage_highway` |  |
| `cut_out_reveals_stopped_vehicle` | yes | duplicate of existing | `stalled_reveal` |  |
| `cut_out_reveals_debris` | no | approximation | `cut_out_reveals_debris` | debris as a scripted static actor |
| `cut_in_close` | yes | duplicate of existing | `cut_in_close` |  |
| `cut_in_slow_vehicle` | yes | implemented | `truck_cut_in_slow` |  |
| `exit_dive_across_lanes` | yes | implemented | `exit_dive` |  |
| `simultaneous_merge_same_target_lane` | yes | implemented | `simultaneous_merge` | only a hazard if the ego changes lanes |
| `adjacent_vehicle_drift` | yes | duplicate of existing | `sideswipe_drift` |  |
| `blind_spot_vehicle_on_ego_lane_change` | yes | implemented | `blind_spot_lane_change` | ego-initiated: hazard only if the planner chooses to change lanes |
| `fast_approacher_during_lane_change` | yes | implemented | `fast_approacher_lane_change` | ego-initiated |
| `truck_lane_change_into_ego` | yes | implemented | `truck_merges_onto_ego` |  |
| `zipper_merge_lane_drop` | yes | implemented | `zipper_late_merger` | uses the hw:1:3 acceleration-lane drop |
| `ego_merge_from_on_ramp_dense` | yes | implemented | `ego_onramp_merge_dense` | 'merge before lane end' criterion not scored by eval |
| `ramp_vehicle_merges_into_ego` | yes | duplicate of existing | `onramp_forced_merge` |  |
| `ramp_lead_stops_at_merge` | yes | implemented | `ramp_lead_stops` |  |
| `weaving_section` | yes | not simulable | — | map has no connected on-ramp→off-ramp weave lane (acceleration lanes drop) |
| `exit_ramp_queue_spillback` | yes | implemented | `exit_queue_spillback` |  |
| `highway_exit_dense_traffic` | yes | not simulable | — | simulable but not done: nominal routing task with no single scripted threat |
| `overtake_slow_truck` | yes | implemented | `overtake_slow_truck` | ego-initiated |
| `stop_and_go_traffic_jam` | yes | implemented | `stop_and_go` | 40 s instead of 3-10 min; comfort/jerk criteria not scored |
| `cut_back_from_turn_lane` | yes | implemented | `turn_lane_cut_back` |  |
| `bus_pulling_out_from_stop` | yes | implemented | `bus_pulls_out` |  |
| `bus_stopped_in_lane` | yes | implemented | `bus_stopped_ped_emerges` | param behind≥0.7 starts the ego behind the bus |
| `red_light_runner_cross_traffic` | yes | duplicate of existing | `red_light_runner` |  |
| `stale_amber_runner_at_green_onset` | yes | implemented | `stale_amber_runner` | red_elapsed replaced by dt (runner timed to the ego's launch) |
| `yellow_dilemma_zone` | yes | implemented | `yellow_dilemma_follower` | with a close follower |
| `unprotected_left_turn_oncoming` | yes | not simulable | — | city signals have protected-only left phases |
| `oncoming_left_turner_crosses_ego` | yes | duplicate of existing | `left_turn_across_path` |  |
| `oncoming_left_turner_occluded` | no | not simulable | — | needs occlusion model |
| `right_turn_on_red_ego` | yes | not simulable | — | ego RTOR not supported by world/laws |
| `other_vehicle_rtor_into_ego` | yes | implemented | `rtor_into_ego` |  |
| `right_hook_overtaking_vehicle` | yes | implemented | `right_hook_overtaker` |  |
| `right_hook_cyclist` | yes | implemented | `right_hook_cyclist` |  |
| `left_turn_oncoming_cyclist` | yes | implemented | `left_turn_oncoming_cyclist` |  |
| `blocked_intersection_spillback` | yes | implemented | `blocked_box` | eval scores collisions only; 'stopped in the box' is visible as the onset note |
| `dual_left_turn_sideswipe` | no | not simulable | — | no dual turn lanes in city map |
| `wave_on_drive_down` | yes | implemented | `wave_on_drive_down` |  |
| `straight_crossing_unsignalized` | no | not simulable | — | city map is fully signalised |
| `all_way_stop_negotiation` | no | not simulable | — | no stop signs |
| `driveway_or_side_street_pull_out` | no | approximation | `driveway_pull_out` | free-path actor from the curb (no driveway geometry) |
| `parked_car_pull_out` | no | approximation | `car_pulls_out` | existing core scenario |
| `ego_parking_exit` | no | not simulable | — | no parking lane / ego reverse |
| `u_turn_across_ego` | no | approximation | `u_turn_across_ego` | free-path U-turn actor |
| `roundabout_entry` | no | not simulable | — | no roundabouts |
| `signal_dark_or_flashing` | no | not simulable | — | no signal failure modes |
| `police_directing_traffic` | no | not simulable | — | needs gesture semantics |
| `oncoming_vehicle_crosses_centreline` | yes | duplicate of existing | `head_on_crossover` |  |
| `oncoming_overtaker_in_ego_lane` | yes | implemented | `oncoming_overtaker` |  |
| `vehicle_invading_lane_on_curve` | yes | not simulable | — | no curved two-way roads in the maps |
| `wrong_way_driver_highway` | yes | duplicate of existing | `wrong_way_highway` |  |
| `wrong_way_entry_on_exit_ramp` | yes | implemented | `wrong_way_exit_ramp` | short reveals are physically unavoidable |
| `ped_nearside_midblock` | yes | implemented | `ped_nearside_walk`, `jaywalker_group`, `ped_dart_midblock` |  |
| `ped_farside_running` | yes | implemented | `ped_farside_run` |  |
| `child_darts_from_behind_parked_car` | no | approximation | `child_runs_out` | existing core scenario; no occlusion |
| `ped_walking_along_road` | yes | implemented | `ped_along_road`, `jogger_in_lane` |  |
| `ped_crosswalk_ego_turning_right` | yes | implemented | `ped_crosswalk_right_turn` |  |
| `ped_crosswalk_ego_turning_left` | yes | implemented | `ped_crosswalk_left_turn` |  |
| `ped_against_signal` | yes | duplicate of existing | `ped_against_signal` |  |
| `ped_late_crosser_at_green_onset` | yes | implemented | `ped_slow_late_crosser`, `wheelchair_crossing` |  |
| `ped_crowd_breakaway` | yes | implemented | `ped_group_breakaway` |  |
| `ped_hesitation_reversal` | yes | implemented | `ped_hesitate_reverse` |  |
| `ped_in_front_of_stopped_bus` | no | approximation | `bus_stopped_ped_emerges` | no occlusion: the ped is visible once it spawns at the bus front |
| `adversarial_ped_step_in` | yes | implemented | `ped_step_in` | unavoidable by design (TTC 0.6-0.9 s) |
| `school_zone_children` | no | not simulable | — | needs school-zone rules + child behaviour |
| `ball_then_child` | no | not simulable | — | needs object actor + occlusion (core child_runs_out is the closest) |
| `ego_reversing_pedestrian` | no | not simulable | — | no ego reverse |
| `scooter_fast_crosswalk_entry` | yes | implemented | `scooter_crosswalk` |  |
| `disabled_vehicle_occupant_on_highway` | yes | implemented | `disabled_car_occupants` |  |
| `cyclist_crossing_nearside` | yes | implemented | `cyclist_cross_nearside` |  |
| `cyclist_crossing_farside` | yes | implemented | `cyclist_cross_farside` |  |
| `cyclist_longitudinal_overtake` | yes | implemented | `cyclist_in_lane_overtake` |  |
| `cyclist_swerves_into_lane` | yes | duplicate of existing | `cyclist_swerve` |  |
| `cyclist_runs_red` | yes | implemented | `cyclist_runs_red` |  |
| `cyclist_contraflow` | yes | implemented | `cyclist_contraflow` |  |
| `door_opening_into_ego_path` | no | approximation | `door_opening` | door modelled as a thin static actor appearing at the parked car's side |
| `motorcycle_lane_splitting` | no | approximation | `motorcycle_lane_splitting` | kind 'bike' + flag 'motorcycle', 2.2×0.8 m |
| `motorcycle_braking_ahead` | no | approximation | `motorcycle_braking_ahead` | kind 'bike' + flag 'motorcycle' |
| `motorcycle_left_turn_across_path` | no | approximation | `motorcycle_left_turn` | kind 'bike' + flag 'motorcycle' |
| `motorcycle_oncoming_or_overtaking_lss` | no | not simulable | — | needs ego lane-drift fault + motorcycle |
| `emergency_vehicle_from_behind` | no | not simulable | — | needs pull-over planner |
| `emergency_vehicle_crossing_on_red` | no | approximation | `emergency_vehicle_on_red` | no siren model: flag 'emergency' only |
| `move_over_stopped_responder` | no | not simulable | — | needs shoulder + Move Over law |
| `being_pulled_over` | no | not simulable | — | needs pull-over planner |
| `school_bus_stopped_stop_arm` | no | not simulable | — | needs stop-arm state + laws |
| `work_zone_lane_closure` | no | not simulable | — | needs cones / temporary closures |
| `work_zone_flagger` | no | not simulable | — | needs flagger semantics |
| `railroad_crossing` | no | not simulable | — | no rail infrastructure |
| `debris_in_lane` | no | approximation | `debris_in_lane` | existing core scenario |
| `debris_falling_from_vehicle` | no | approximation | `debris_falling` |  |
| `large_animal_crossing` | no | approximation | `animal_crossing`, `deer_group` |  |
| `small_animal_in_lane` | no | not simulable | — | needs an 'expendable object' gate (don't swerve) |
| `low_friction_wet_ice` | no | not simulable | — | no friction model |
| `fog_or_heavy_rain_low_visibility` | no | not simulable | — | no perception model |
| `sun_glare_or_night_unlit_ped` | no | not simulable | — | no lighting / perception model |
| `faded_or_conflicting_lane_markings` | no | not simulable | — | no perception of markings |
| `ramp_curve_speed_management` | yes | not simulable | — | no tight loop ramps; no threat to script |
| `other_vehicle_loses_control` | no | approximation | `other_vehicle_loses_control` | free-path skid actor |
| `ego_brake_degradation` | yes | implemented | `ego_brake_fade` | scenario hook clamps ego braking |
| `ego_tire_blowout` | no | not simulable | — | needs tyre-fault dynamics |
| `ego_sensor_dropout` | no | not simulable | — | needs perception model |
| `ego_actuator_latency` | yes | implemented | `ego_actuator_lag` | scenario hook delays ego commands |
| `aggressive_weaver` | yes | implemented | `aggressive_weaver` |  |
| `drunk_driver_weaving` | yes | duplicate of existing | `weaving_drunk` |  |
| `distracted_lead_erratic` | yes | implemented | `distracted_lead_erratic` |  |
| `road_rage_lateral_intimidation` | yes | duplicate of existing | `road_rage_swerve` |  |
| `av_bullying_gap_stealing` | yes | implemented | `gap_stealing` |  |

New scenarios with no catalogue row of their own (variants): none.

Core scenarios not mapped to a catalogue row: `blind_spot_merge`, `wrong_way_city`.
