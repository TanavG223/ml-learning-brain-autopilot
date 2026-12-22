# State traffic-law packs (50 states + DC)

`laws/states/<XX>.json` holds one machine-readable rule pack per jurisdiction. `laws/state_rules.py`
loads and validates them, and `LawMonitor(world, state="XX")` applies them at runtime. With no
`state`, `LawMonitor(world)` keeps the US-generic Phase-0 behaviour unchanged. A test checks that.

> **Not legal advice; research-grade data.** Each value carries a citation in `sources` and a
> per-field `confidence`. A value we could not verify is `null`, never a guess. Re-check values
> against the statute before relying on them for anything beyond simulation. Snapshot date:
> 2026-12-16.

## Files and API

```python
from laws.state_rules import load_state, list_states
ca = load_state("CA")              # validated StateRules (cached); KeyError for unknown codes
ca.right_on_red_allowed()          # True
ca.right_on_red_exceptions()       # ["No turn on a steady red ARROW (§21453(c))", ...]
ca.left_on_red_one_way_allowed()   # True
ca.yellow_rule()                   # "permissive" | "restrictive" | None
ca.default_limit_mps("residential")  # 11.18 (25 mph); classes: residential, business_district,
                                     # rural_undivided_highway, interstate_rural, interstate_urban, school_zone
ca.bike_pass_min_m()               # 0.9144 (3 ft); None where the statute says only "safe distance"
ca.crosswalk_mode()                # "yield" | "stop" | None
ca.crosswalk_conflict_radius_m(3.5)  # lane rule -> metres from ego that still oblige a yield/stop
ca.keep_right_rule()               # "required" | "slower traffic keep right" | None
ca.move_over_applies_to(), ca.move_over_slow_down(), ca.school_bus_stop_divided()
ca.cite("right_on_red")            # "CVC §21453(b)"
ca.confidence("bicycle_passing")   # "high" | "medium" | "low" | None (= not verified)
ca.ruleset_label                   # HUD label used by LawMonitor.ruleset
list_states()                      # 51 codes
```

JSON fields, per jurisdiction: `state`, `name`, `code_name`, `sources[] {field, cite, url}`,
`right_on_red {allowed, after_stop, exceptions[]}`, `left_on_red_one_way_to_one_way {allowed, notes}`,
`yellow {permissive_or_restrictive, notes}`, `default_speed_limits_mph {residential, business_district,
rural_undivided_highway, interstate_rural, interstate_urban, school_zone, notes}`, `speeding_tolerance`
(always `null`, by design), `basic_speed_law`, `following_distance {rule}`, `crosswalk {yield_or_stop,
lane_rule, unmarked_crosswalks_exist}`, `bicycle_passing {min_ft, may_cross_double_yellow_to_pass}`,
`move_over {applies_to[], slow_down_mph_below_limit}`, `school_bus {stop_both_directions_divided_highway,
notes}`, `handheld_phone_ban`, `texting_ban`, `keep_right_except_to_pass {rule,
left_lane_camping_ticketable}`, `u_turn {rule}`, `headlights {wipers_on_rule}`, `quirks[]`, `confidence{}`.
Any rule object may carry free-text `notes`. `validate()` in `state_rules.py` is the schema, written as a
minimal hand-rolled validator with no new dependencies.

**Confidence levels.** `high` means the section text was read, either on the official site or on a
public.law/FindLaw mirror of it. `medium` means it came from a secondary aggregate (IIHS speed table,
GHSA distracted driving, NCSL bike passing, NCHRP Report 731 yellow-law appendix, PBIC 2013 yielding
laws, AAA/KY move-over charts) or partial statute text. `low` means a single secondary source or
general knowledge of the Uniform Vehicle Code. No entry means the field is not verified and its value
is `null`.

Statute-level checks were done for the 10 most populous states plus the real-map locations: **CA, TX,
FL, NY, PA, IL, OH, GA, NC, MI, MA, AZ, DC**. `tests/test_laws.py` asserts that each of these cites a
statute for right-on-red, default speeds, crosswalk and bicycle passing.

## What the monitor does with a state pack

| Check | US-generic (`state=None`) | With `state="XX"` |
|---|---|---|
| Ruleset label | "US-generic (…)" | e.g. "California: California Vehicle Code (CVC §21453(b) · CVC §21760(c),(d) … · CVC §21950(a),(c) …)" |
| Red light | entering on red is a violation | same, **except** a right turn into the intersection after a full stop within 8 m of the line, where `right_on_red_allowed()` (event logged with the cite) |
| Crosswalk | pedestrian on the same crosswalk within 5 m while ego moves on it | radius from the lane rule: "half of roadway"/"within one lane" ≈ 1.5 lane widths; "any/entire" ≈ whole crossing (≥ 12 m); unknown stays 5 m. The check is named "Pedestrian stop" in stop states |
| Cyclist clearance | 0.91 m (3 ft) | state `min_ft` (PA/NJ/MA 4 ft, NC 2 ft, SD speed-dependent base 3 ft); `null` ("safe distance" states such as NY/TX) falls back to 3 ft |
| Keep right (**new**, state mode only) | — | leftmost highway lane, > 15 mph, not overtaking anything in the lane to the right for > 30 s. Fails the check; logs a `keep-right` violation only where `left_lane_camping_ticketable` |

Speed checks still use the map's posted `lane.speed_limit`. Every sim lane is "posted", so the
state's unposted defaults are exposed for the planner and map builder but do not override the sim.

## How a planner should use these

- **Right on red.** All 51 jurisdictions allow it after a complete stop, unless signed. Exceptions:
  **New York City** (no RTOR unless a sign permits it) and the many signed NO TURN ON RED intersections
  in DC. Today `planner/` never turns on red. To enable it: stop fully at the line, then creep and turn
  only if `right_on_red_allowed()`, no NO-TURN-ON-RED sign, the signal is not a red *arrow*, the
  locality is not NYC, the crosswalk being crossed is clear and the gap in cross traffic is acceptable.
  The monitor already credits such turns in state mode.
- **Left on red** (one-way → one-way): allowed in most states. **Not** allowed in CT, ME, NH, NC, NJ, MO,
  RI, SD, DC; VA is unknown. MI, ID, OR, WA (and reportedly AK) also allow two-way → one-way. Keep it
  disabled until the map encodes one-way streets.
- **Yellow.** In *restrictive* states (MI, MA, NJ, VA, CT, IA, LA, MS, NE, OR, RI, TN, WI, WV, DC), a
  vehicle must stop if it safely can. The stop/go dilemma-zone threshold should lean to "stop" there.
  In permissive states, entering on yellow is legal.
- **Unposted speed.** Use `default_limit_mps(road_class)` only when the map has no posted limit. It is
  often `null` outside the 13 priority states. Fall back to the conservative generic value (25 mph urban).
  NY has no residential tier (55 mph statewide unposted); NYC is 25 mph.
- **Crosswalks.** In "stop" states (TX, IL, GA, DC, NJ-marked, MD, MN, LA, HI, NE, OR, VA, WA), come to a
  full stop and stay stopped while the pedestrian is in the conflict zone. Size that zone with
  `crosswalk_conflict_radius_m()`: GA requires all lanes in the direction of travel, DC the lane plus one
  adjacent lane. Most priority states also forbid passing a vehicle stopped at a crosswalk.
- **Cyclists.** Lateral clearance must be at least `bike_pass_min_m()`; use 1.2 m (4 ft) as a
  conservative default everywhere. Crossing a double yellow to pass a cyclist is legal only where
  `may_cross_double_yellow_for_bike()` is True (FL, IL, PA, MA, MI, NC, KY, MD, NV, OK, SD per sources).
  Elsewhere, follow behind.
- **Lane use.** On highways, plan a return to the right lane after passing. Where `keep_right_rule() ==
  "required"` (e.g. IL interstates, MA, NJ, PA limited-access, FL left-lane law), treat left-lane
  cruising as a cost. The new monitor check gives a training signal.
- **Move-over.** When a stopped emergency, tow or maintenance vehicle (and in many states *any*
  hazard-flashing vehicle) is on the shoulder, change lanes away from it if safe. Otherwise slow by
  `move_over_slow_down()`: TX/FL/PA 20 mph below the limit, MI and WA 10, OR 5. Elsewhere "safe speed",
  so use at least 10 mph below the limit.
- **School bus.** Always stop for a stopped bus with red lights on undivided roads. Opposite-direction
  traffic on a divided highway must also stop in **NY** (and per low-confidence sources WV). Several
  states treat a two-way left-turn lane as *not* a divide: AZ, MI and GA require a physical separation.
- **Expect local behaviour (`quirks`).** Motorcycles lane splitting in CA and lane filtering in UT, AZ
  and MT. Idaho-stop cyclists in ID, DE, OR, WA and AR. NJ jughandles, Michigan lefts, MA rotaries.
  The "Pittsburgh left" is **not** legal in PA, and the AV must yield.

## Summary table

Legend: Y/N/— (— = not verified, `null`). RTOR `Y*` = city exception (NYC). "Res / Bus / Rural" =
statutory *unposted* defaults. "Rural IS max" = IIHS maximum posted rural-interstate limit.
"Move-over" = numeric slow-down below the limit, or "lane/slow" if the statute gives no number.
"Low-conf fields" lists the fields rated `low`. `u_turn` is verified only for CA, NY, TX, FL, IL, PA,
OH, GA and DC.

| St | RTOR | LOR 1w→1w | Yellow | Res / Bus / Rural (mph) | Rural IS max | School | Crosswalk | Bike ft (cross dbl-yellow) | Move-over | Bus: divided opp. stops | Handheld ban | Keep right (camping ticketable) | Lights w/ wipers | Low-conf fields |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AK | Y | Y | perm | — / — / — | 65 | — | yield | — (N) | — | N | N | slower→right (—) | N | basic_speed_law, bicycle_passing, following_distance, headlights, left_on_red, move_over, school_bus |
| AL | Y | Y | perm | — / — / — | 70 | — | yield | 3 (—) | — | N | Y | slower→right (—) | Y | basic_speed_law, following_distance, left_on_red, move_over, school_bus |
| AR | Y | Y | perm | — / — / — | 75 | — | yield | 3 (—) | — | — | N | — (Y) | Y | basic_speed_law, following_distance, left_on_red, move_over |
| AZ | Y | Y | perm | 25 / 25 / 65 | 75 | 15 | yield | 3 (—) | lane/slow | N | Y | slower→right (—) | N | headlights |
| CA | Y | Y | perm | 25 / 25 / 55 | 70 | 25 | yield | 3 (—) | lane/slow | N | Y | slower→right (Y) | Y | — |
| CO | Y | Y | perm | — / — / — | 75 | — | yield | 3 (—) | — | N | Y | slower→right (Y) | N | basic_speed_law, following_distance, headlights, school_bus |
| CT | Y | N | rest | — / — / — | 65 | — | yield | 3 (—) | — | N | Y | required (Y) | — | basic_speed_law, following_distance, headlights, move_over, school_bus |
| DC | Y | N | rest | 20 / 20 / — | — | 15 | stop | 3 (—) | lane/slow | N | Y | slower→right (—) | Y | — |
| DE | Y | Y | perm | — / — / — | 65 | — | yield | 3 (—) | — | N | Y | slower→right (—) | Y | basic_speed_law, following_distance, left_on_red, move_over, school_bus |
| FL | Y | Y | perm | 30 / 30 / 55 | 70 | — | yield | 3 (Y) | 20 mph below | N | N | required (Y) | N | — |
| GA | Y | Y | perm | 30 / — / 55 | 70 | — | stop | 3 (—) | lane/slow | N | Y | slower→right (Y) | N | — |
| HI | Y | Y | perm | — / — / — | 60 | — | stop | 3 (—) | — | N | Y | slower→right (—) | N | basic_speed_law, following_distance, headlights, left_on_red, move_over, school_bus |
| IA | Y | Y | rest | — / — / — | 70 | — | yield | — (N) | — | N | Y | slower→right (—) | N | basic_speed_law, bicycle_passing, following_distance, headlights, left_on_red, school_bus |
| ID | Y | Y | perm | — / — / — | 75 | — | yield | — (N) | lane/slow | N | Y | slower→right (—) | N | basic_speed_law, bicycle_passing, following_distance, headlights |
| IL | Y | Y | perm | 30 / 30 / 55 | 70 | 20 | stop | 3 (Y) | lane/slow | N | Y | required (Y) | Y | — |
| IN | Y | Y | perm | — / — / — | 70 | — | yield | — (N) | — | N | Y | — (—) | — | basic_speed_law, bicycle_passing, following_distance, headlights, keep_right, left_on_red, move_over, school_bus |
| KS | Y | Y | perm | — / — / — | 75 | — | yield | 3 (—) | — | N | N | required (Y) | Y | basic_speed_law, following_distance, move_over, school_bus |
| KY | Y | Y | perm | — / — / — | 65 | — | yield | 3 (Y) | — | N | N | required (Y) | Y | basic_speed_law, following_distance, left_on_red, move_over |
| LA | Y | Y | rest | — / — / — | 75 | — | stop | 3 (—) | — | N | Y | required (Y) | Y | basic_speed_law, following_distance, left_on_red, move_over, school_bus |
| MA | Y | Y | rest | 30 / 30 / 40 | 65 | 20 | yield | 4 (Y) | lane/slow | N | Y | required (Y) | Y | — |
| MD | Y | Y | perm | — / — / — | 70 | — | stop | 3 (Y) | — | N | Y | slower→right (—) | Y | basic_speed_law, following_distance, move_over, school_bus |
| ME | Y | N | perm | — / — / — | 75 | — | yield | 3 (—) | lane/slow | N | Y | required (Y) | Y | basic_speed_law, following_distance, school_bus |
| MI | Y | Y | rest | 25 / 25 / 55 | 70 | — | — | 3 (Y) | 10 mph below | N | Y | required (—) | N | crosswalk, headlights |
| MN | Y | Y | perm | — / — / — | 70 | — | stop | 3 (—) | — | N | Y | slower→right (—) | — | basic_speed_law, bicycle_passing, following_distance, headlights, move_over, school_bus |
| MO | Y | N | perm | — / — / — | 75 | — | yield | — (—) | — | N | Y | — (—) | Y | basic_speed_law, crosswalk, following_distance, keep_right, left_on_red, move_over, school_bus |
| MS | Y | Y | rest | — / — / — | 70 | — | yield | 3 (—) | — | — | N | slower→right (—) | N | basic_speed_law, following_distance, headlights, left_on_red, move_over, school_bus |
| MT | Y | Y | perm | — / — / — | 80 | — | yield | — (—) | 20 mph below | N | N | — (—) | N | basic_speed_law, following_distance, headlights, keep_right, left_on_red, school_bus |
| NC | Y | N | perm | 35 / 35 / 55 | 70 | — | yield | 2 (Y) | lane/slow | N | N | slower→right (Y) | Y | — |
| ND | Y | Y | perm | — / — / — | 80 | — | yield | 3 (—) | — | N | N | slower→right (—) | N | basic_speed_law, following_distance, headlights, left_on_red, school_bus |
| NE | Y | Y | rest | — / — / — | 75 | — | stop | 3 (—) | — | N | N | slower→right (—) | — | basic_speed_law, following_distance, headlights, left_on_red, move_over, school_bus |
| NH | Y | N | perm | — / — / — | 65 | — | yield | 3 (—) | — | N | Y | slower→right (—) | — | basic_speed_law, following_distance, headlights, move_over, school_bus |
| NJ | Y | N | rest | — / — / — | 65 | — | stop | 4 (—) | — | N | Y | required (Y) | Y | basic_speed_law, following_distance, left_on_red, move_over, school_bus |
| NM | Y | Y | perm | — / — / — | 75 | — | yield | — (N) | — | N | N | slower→right (—) | N | basic_speed_law, bicycle_passing, following_distance, headlights, left_on_red, move_over, school_bus |
| NV | Y | Y | perm | — / — / — | 80 | — | yield | 3 (Y) | lane/slow | N | Y | slower→right (Y) | N | basic_speed_law, following_distance, headlights, school_bus |
| NY | Y* | Y | perm | — / — / 55 | 65 | — | yield | — (—) | lane/slow | Y | Y | slower→right (Y) | Y | — |
| OH | Y | Y | perm | 25 / 25 / 55 | 70 | 20 | yield | 3 (—) | lane/slow | N | Y | slower→right (Y) | Y | — |
| OK | Y | Y | perm | — / — / — | 75 | — | yield | 3 (Y) | — | N | N | slower→right (—) | Y | basic_speed_law, following_distance, left_on_red, move_over, school_bus |
| OR | Y | Y | rest | — / — / — | 65 | — | stop | — (—) | 5 mph below | N | Y | slower→right (—) | — | basic_speed_law, following_distance, headlights, school_bus |
| PA | Y | Y | perm | 25 / 35 / 55 | 70 | 15 | yield | 4 (Y) | 20 mph below | N | Y | required (Y) | Y | — |
| RI | Y | N | rest | — / — / — | 65 | — | yield | — (—) | — | N | Y | slower→right (—) | Y | basic_speed_law, bicycle_passing, following_distance, left_on_red, move_over, school_bus |
| SC | Y | Y | perm | — / — / — | 70 | — | yield | — (—) | — | N | Y | slower→right (—) | Y | basic_speed_law, following_distance, move_over, school_bus |
| SD | Y | N | perm | — / — / — | 80 | — | yield | 3 (Y) | — | N | N | slower→right (—) | N | basic_speed_law, following_distance, headlights, left_on_red, school_bus |
| TN | Y | Y | rest | — / — / — | 70 | — | yield | 3 (—) | — | N | Y | slower→right (—) | Y | basic_speed_law, following_distance, left_on_red, move_over, school_bus |
| TX | Y | Y | perm | 30 / 30 / 70 | 75 | — | stop | — (—) | 20 mph below | N | N | slower→right (Y) | N | — |
| UT | Y | Y | perm | — / — / — | 75 | — | yield | 3 (—) | lane/slow | N | N | slower→right (—) | N | basic_speed_law, following_distance, headlights, left_on_red, school_bus |
| VA | Y | — | rest | — / — / — | 70 | — | stop | 3 (—) | lane/slow | N | Y | slower→right (Y) | Y | basic_speed_law, following_distance, left_on_red, school_bus |
| VT | Y | Y | perm | — / — / — | 65 | — | yield | — (—) | — | N | Y | slower→right (—) | — | basic_speed_law, following_distance, headlights, move_over, school_bus |
| WA | Y | Y | perm | — / — / — | 70 | — | stop | 3 (—) | 10 mph below | N | Y | required (Y) | N | basic_speed_law, following_distance |
| WI | Y | Y | rest | — / — / — | 70 | — | yield | 3 (—) | — | N | N | slower→right (—) | N | basic_speed_law, following_distance, headlights, left_on_red, move_over, school_bus |
| WV | Y | Y | rest | — / — / — | 70 | — | yield | 3 (—) | — | Y | Y | slower→right (—) | — | basic_speed_law, following_distance, headlights, move_over, school_bus |
| WY | Y | Y | perm | — / — / — | 75 | — | yield | 3 (—) | 20 mph below | N | N | slower→right (—) | N | basic_speed_law, following_distance, headlights, left_on_red, school_bus |

## Gaps and TODO

**Data gaps**
- Unposted residential, business and rural defaults are `null` for the 38 non-priority states. Only
  the IIHS maximums are filled. School-zone speeds are mostly set locally and `null`.
- `u_turn` is `null` for 42 jurisdictions. `basic_speed_law` and `following_distance` for
  non-priority states are filled from UVC §11-801/§11-310 wording and marked `low`. Every state has
  these rules in some form, but the sections were not read.
- Left-on-red for 24 states rests on absence from Wikipedia's prohibition list (`low`). The
  yellow-law classification is NCHRP 731 (2012) data, re-read only for about 12 states.
- Move-over covered-vehicle lists for 25 states and school-bus rules for 34 states are `low`. Their
  statute numbers come from a 2024 KY legislative chart. Headlights-with-wipers is `low` for 24 states
  because the secondary lists conflict.
- Handheld bans change fast (IA, MO, PA, SC and others in 2025; KY and NC should be re-checked). The
  data is GHSA as of research time.
- **DC right on red:** D.C. Code §50-2201.04e is marked *[Repealed]* by D.C. Law 26-189 §7224
  (Oct 2, 2026). The citywide ban was never implemented. The text of §7224 itself was not read
  (`medium`).
- Local ordinances are out of scope: Chicago, NYC traffic rules, city handheld bans in TX, city speed
  limits. The only city-level rule encoded is NYC's statutory RTOR exception.
- `speeding_tolerance` is always `null`. No state grants a legal tolerance, and enforcement practice is
  not law.

**Monitor TODO, not yet computable from what the sim exposes**
- **Move-over:** the sim has no shoulder or emergency, tow or utility vehicles. Stalled cars are
  in-lane hazards, not move-over targets. This needs an actor type plus a shoulder lane.
- **Left on red:** the maps have no one-way streets, so turns are never credited.
- **Restrictive yellow:** needs the yellow-onset time and stopping-distance feasibility at onset. Right
  now only red entry is judged.
- **NYC and other local exceptions:** `LawMonitor` does not know the locality. A `locality` argument
  plus map-level `no_turn_on_red` sign data would close this gap.
- **School bus, bike double-yellow crossing, U-turn legality:** these need bus stop-arm state,
  lane-marking types and U-turn movements, none of which exist in the sim yet.
- **Unposted default limits:** not applied, because every sim lane carries a posted limit. Use them
  when importing OSM ways without `maxspeed`.
- **State-line switching** (PLAN §Phase 2: GPS-driven active rulebook): construct a new `LawMonitor`
  with the new state, or add a `set_state()` method.

**Regenerating:** the packs were merged from research JSON by a one-off script that is not in the
repo. To edit them, change the JSON directly. `uv run pytest tests/test_laws.py` re-validates them.
