# Real US locations from OpenStreetMap

`sim/maps/osm.py` turns an OpenStreetMap extract into a lane-level `RoadMap` that the world, planner,
router, law monitor and visualizer use unchanged. Any registered location runs as a map:

```python
from sim.session import Session
s = Session(map_name="osm:chicago_loop", stress="normal", seed=1)   # or World("osm:…")

from sim.maps.osm import LOCATIONS, available, build_osm
m = build_osm("plano_preston")          # RoadMap (subclass OSMRoadMap)
m.osm_meta                              # counts + build time
```

Extracts live in `datasets/osm/<name>.osm` (gitignored). `available()` lists the locations whose file is
present. The tests in `tests/test_osm.py` cover every available location.

## Locations

Each sim map is a square of about 1.2 × 1.2 km (≤ 1.5 km²) cut out of the extract (`LOCATIONS[name]["bbox"]`, S/W/N/E).

| name | place | what it exercises |
|---|---|---|
| `boston_downtown` | Boston, MA | irregular colonial street pattern, many one-ways, odd-angle junctions |
| `chicago_loop` | Chicago, IL | dense signalised grid of one-way streets, Congress/Eisenhower interchange |
| `dc_downtown` | Washington, DC | grid cut by diagonal avenues, wide multi-leg junctions |
| `la_downtown` | Los Angeles, CA | rotated grid of wide multi-lane arterials, freeway ramps |
| `manhattan_lower_midtown` | New York, NY | one-way avenues and cross streets, Broadway diagonal, Herald Sq |
| `miami_downtown` | Miami, FL | grid with one-way pairs, Biscayne Blvd |
| `ngsim_lankershim` | Universal City (LA), CA | the NGSIM Lankershim Blvd study corridor, a suburban arterial |
| `ngsim_peachtree` | Atlanta, GA | the NGSIM Peachtree St study corridor (10th–14th St) |
| `philly_center_city` | Philadelphia, PA | Penn's grid of narrow one-way streets around City Hall |
| `phoenix_downtown` | Phoenix, AZ | wide Sun Belt grid with a light-rail couplet |
| `pittsburgh_downtown` | Pittsburgh, PA | two skewed grids meeting at odd angles |
| `seattle_downtown` | Seattle, WA | one-way grid, two grids meeting along Pine/Stewart |
| `sf_downtown` | San Francisco, CA | Market St splitting two grids at 36° |
| `plano_preston` | Plano, TX | suburban arterials (3+3 lanes, 40–45 mph), free-right slip lanes |
| `irvine_jamboree` | Irvine, CA | suburban business district, wide divided arterials |
| `seattle_capitol_hill` | Seattle, WA | hillside residential grid (elevation is ignored) with Broadway / Pike–Pine |
| `slc_downtown` | Salt Lake City, UT | 200 m blocks and extra-wide (132 ft) streets |
| `marfa_tx` | Marfa, TX | rural West Texas: US-90 / US-67 two-lane highways through a small town grid |

The last five were fetched for this module from the Overpass API:

```
[out:xml][timeout:90];
( way["highway"](S,W,N,E);
  node["highway"~"traffic_signals|crossing|stop"](S,W,N,E);
  nwr["name"]["amenity"](S,W,N,E); nwr["name"]["shop"](S,W,N,E);
  nwr["name"]["tourism"](S,W,N,E); nwr["name"]["leisure"](S,W,N,E); );
(._;>;); out body;
```

To add a place, save the query result as `datasets/osm/<name>.osm` and add a `LOCATIONS` entry with
`file`, `state`, `city`, `bbox` (use `_bbox(lat, lon)` for a ±600 m square) and `desc`.

## Pipeline

1. **Parse.** `xml.etree.iterparse` streams the file and caches the result per file. The parser keeps
   node coordinates, `highway=traffic_signals` nodes, named places (`tourism`, `amenity`, `shop`,
   `leisure`, `historic` and `office`, minus parking, benches and similar), and the drivable ways:
   `motorway`, `trunk`, `primary`, `secondary`, `tertiary`, `residential`, `unclassified` and their `*_link`
   variants. It drops ways tagged `area=yes`, `access=no/private` or `motor_vehicle=no/private`.
   `service` roads (driveways, parking aisles, alleys) are not driven.
2. **Project and clip.** A local equirectangular projection centred on the bbox maps degrees to
   metres, with +x east and +y north. Each way is clipped to the bbox with Liang–Barsky. Every boundary
   crossing becomes a synthetic node, and that node is the map's entry or exit point.
3. **Edges.** Ways are split at every node shared with another way. A degree-2 node is merged away when
   both sides have the same one-way flag, lanes per direction, lane width and speed limit. Merged edges
   are resampled every 2 m and smoothed (Laplacian smoothing, endpoints fixed).
4. **Intersections.** Junction nodes joined by edges shorter than 22 m are clustered (union-find, ≤ 60 m
   across). That turns dual carriageways and offset T-junctions into one intersection. Each leg is trimmed
   back from the cluster centre by a setback derived from the crossing roads' half-widths and the angle
   between legs. Where a piece of road would be shorter than 8 m after trimming, its two clusters merge
   (≤ 70 m across); past that cap, both setbacks shrink instead. Cluster kinds:
   - `junction`: 3 or more legs, with real turns.
   - `split`: a diverge, merge or start of a median where every movement stays within 50° of straight.
     It gets a small 6 m setback and never merges into a neighbour, which keeps free-right slip lanes
     separate from the junction they bypass.
   - `transition`: 2 legs, for a lane-count or speed change.
   - `deadend`: 1 leg.
5. **Lanes.** Lane counts come from `oneway` (including `-1` and the implied one-way of `motorway` and
   roundabouts), `lanes`, `lanes:forward` and `lanes:backward`, capped at 6 per direction:
   - Two-way roads with only `lanes=N` get N//2 lanes each way. An odd extra lane is usually a centre
     turn lane.
   - Defaults per direction when untagged: two-way roads get 2 lanes on motorway, trunk and primary, else 1.
     One-way roads get 2 lanes on motorway through tertiary, else 1. Links get 1.
   - Lane width: 3.65 m on motorway and trunk, 3.5 m on primary and secondary, 3.4 m otherwise.
   - Right-hand traffic. Lane 0 is the leftmost lane in the direction of travel. On two-way roads,
     lane k sits (k + ½)·w to the right of the way centreline. One-way roads are centred on the
     centreline. Folded points on tight bends are dropped.
   - Lane-change neighbours (`left`/`right`) run within one direction. Ids are `w<way>_<piece><f|b>:<k>`.
   - `lc_ok_until` is the lane length minus 25 m before a junction, minus 10 m before a split or
     transition, and minus 5 m before the map edge.
   - Speed comes from `maxspeed`: values in mph, km/h converted, unitless values ≤ 85 read as mph. Defaults
     when untagged (mph): motorway 55, trunk 45, primary 35, secondary and tertiary 30, residential and
     unclassified 25, motorway_link 35, trunk_link 30, other links 25.
6. **Connectors** (`kind="connector"`, id `"<in>~<out>"`, `movement`, `node`, `lc_ok_until=-1`) are cubic
   Béziers from lane end to lane start, with handles along both headings.
   - **Movement** comes from the heading change: ≤ 35° is straight, 35–160° is left or right, and more
     than 160° is a U-turn, used only when an approach has no other way out. At splits and transitions,
     every movement counts as straight.
   - **Straight-ish lane mapping** is by lateral position. Each approach lane connects to the nearest
     departure lane, and every departure lane gets the nearest feeder. That handles lane drops and adds,
     diverges and merges.
   - **Turn pockets.** At junctions, an approach lane that has no matching through lane becomes a turn
     pocket.
   - **Turns.** Left turns leave from the leftmost lane into the leftmost lane. Right turns leave from the
     rightmost lane into the rightmost lane.
   - **Leftover lanes.** Any approach lane still without a connector takes the nearest sensible movement,
     so no lane dead-ends at a junction.
   - **Dead ends.** Two-way dead-end streets get a turnaround loop.
7. **Pruning.** Lanes that dead-end inside the map are removed first. These are one-ways that end at an
   excluded service road, or OSM tagging errors. The pruner then finds the largest strongly connected
   component of the lane graph. Its edges are successors, plus lane changes on lanes with at least 2 m of
   lane-change room. The map keeps that core, every lane that feeds it, and every lane reachable from
   those. Kept lanes therefore end only at the map edge. Destinations and ego starts sit on the core, so
   every destination is reachable from every ego start.
8. **Signals.** A junction is signalised when it contains a `highway=traffic_signals` node, or one lies
   within its setback plus 12 m. Signals on approaches and on dual carriageways are often tagged a little
   before the junction.
   - **Groups.** The junction's principal axis is the doubled-angle mean of its leg bearings. Approaches
     along it form one group and the rest form the other. The group closer to north–south is named `ns`.
   - **Phases.** Same `SignalPlan` format as the procedural city. A left turn gets its own protected
     `*_left` phase only when there is oncoming traffic in its group. Left turns from one-way streets or
     T-junction stems go with the through phase. Left phases that no movement uses are dropped, which
     shortens the cycle. Offsets are random per seed.
   - **Heads and stop lines.** One head per approach, on the far side, with a stop line across the
     approach lanes.
9. **Crosswalks and pedestrians.**
   - Every leg of a signalised junction gets a crosswalk just inside the stop line, except
     motorway and trunk-link legs. Crosswalks are generated: OSM `crossing` nodes are not used yet.
   - Adjacent crosswalk ends within 25 m share a corner node, which works like the city grid's corners.
   - `walk_group` is the group of the cross street: pedestrians walk parallel to the traffic that has green.
   - Sidewalk walk edges (with `opp` for jaywalking) join corners along every road that directly connects
     two signalised junctions.
10. **Destinations.** Up to 8 named OSM places, ranked tourism/historic/leisure first, then civic
    amenities, then the rest. They are picked spread out by farthest-point sampling and snapped to the
    nearest right-hand lane on the core, giving names like "Blackwell School (West Waco Street)". When
    fewer than 6 places exist, named street corners fill in, for example "Arch Street at Franklin Street".
    Destinations don't depend on the seed.
11. **Spawns and render.**
    - **Traffic entry.** `spawn_lanes` are the lanes entering from the bbox boundary.
    - **Ego starts.** `m.ego_spawn_lanes` holds core right-hand lanes at least 40 m long, 80 m or more
      inside the bbox, that continue into the core without a lane change.
    - **Render layers.** Grass, sidewalks along every non-motorway road, a road ribbon per way piece, and
      a junction box (convex hull of the lane ends). Markings: double yellow centre line on two-way roads,
      yellow left edge on one-ways, dashed white lane lines, solid white edges. Stop lines and street-name
      labels (deduplicated within 160 m) complete the layers.
    - **Spatial queries.** `OSMRoadMap` overrides `nearest_lane` with `argpartition`, which keeps large
      maps fast.

### World integration (`sim/world.py`)

There are three small hooks and nothing else in `world.py` changed:

- `map_name.startswith("osm:")` builds through `build_osm`. The import is lazy, so other maps never parse XML.
- OSM maps use `STRESS["city"]` traffic and vulnerable-road-user mixes.
- `_spawn_ego` uses `map.ego_spawn_lanes` when a map provides it. Without this hook, non-city maps
  hard-code the highway lane `hw:0:1`.

## Assumptions and limitations

- **No stop or yield signs yet.** Only signalised junctions have any control. Unsignalised junctions are
  uncontrolled: NPCs don't yield to crossing traffic there, so NPC–NPC collisions occur at a low rate. The
  ego relies on its predictor and corridor checks. Mapping `highway=stop` and `give_way` nodes and
  all-way stops to a new control needs an engine change, such as a stop-control field on connectors, and
  that was out of scope here.
- **Turn restrictions** (relations) and `turn:lanes` are ignored, so lane-to-movement assignment is
  heuristic. U-turns are only generated as a last resort.
- **Signal timing is generic.** Every plan is 26 s green, 3.5 s yellow and 1.5 s all-red per group, with
  7 s protected lefts when opposed. There are no actuated, split or leading-pedestrian phases. Mid-block
  pedestrian signals are ignored. Junctions with 5 or more legs still get two groups.
- **Crosswalks are generated**, not taken from the OSM `crossing` geometry, and exist only at signalised
  junctions. Pedestrians never visit unsignalised areas.
- **Flat world.** Elevation, bridges and tunnels are flattened. Grade-separated roads don't share nodes,
  so they don't connect, but their surfaces overlap in the render. Seattle's hills are flat.
- **Lane geometry assumes the OSM way is the road centreline**, and `placement=*`, `width=*`, parking and
  bike lanes are ignored. Very sharp corners inside a way are smoothed, so a lane can cut a corner by a
  few metres.
- **Roads only meet where OSM ways share a node.** Big suburban junctions with free-right slip lanes are
  modelled as one junction box plus separate diverges and merges.
- **The map is a 1.2 km square.** Traffic enters and leaves at the edges, and roads clipped by a corner of
  the bbox stay as pass-through stubs.
- **Laws** are the US-generic set (`LawMonitor`). Per-state packs are still Phase 2.
- **Routing caveat (router, not map).** `nav/router.py` computes cost-to-go with chained lane changes.
  `Route.wanted_lane_change` and `Route.walk` only look one lane over, though, so on roads with 3 or more
  lanes a trip that needs two lane changes before a turn can circle the block instead of changing lanes.
  With the current maps, `Route.walk` reaches the destination for about 86% of (ego start, destination)
  pairs. A walk that follows the router's own cost-to-go field with chained lane changes reaches 100%.

## Validation

`uv run pytest tests/test_osm.py` checks:

- **Registry:** the location registry is valid and every bbox is ≤ 1.5 km².
- **Build:** every available location builds, with at least 100 drive lanes and 100 connectors, at least 6
  destinations, spawn lanes, sane speed limits and widths, and a JSON payload that serialises.
- **Lane graph:** successor and predecessor links are symmetric with no dangling ids, connected lanes
  meet within 0.5 m, and left/right neighbours are symmetric. Connector phases exist in their signal plan.
  Crosswalks, the pedestrian graph and destinations are consistent. No lane dead-ends inside the map.
- **Routing:** every destination is reachable from every ego start. From a boundary spawn lane, at least 3
  destinations are reachable and `Route.walk` arrives at at least 3 of them.
- **Episodes:** a 60 s planner-driven `Session("osm:<name>", "normal")` episode runs without exceptions on
  every location (run in parallel), and traffic keeps flowing in from the edges.

## Results snapshot (2026-12-16)

Build counts and times use seed 0 on Apple Silicon. XML parse time comes on top; it's cached per process,
at 0.01–0.6 s and 1.0 s for Manhattan's 23 MB extract. Drive runs are 3 seeds × 120 s at `normal` stress
with the planner driving (`eval.stress.run_episode`). The planner was being edited concurrently, so treat
the drive numbers as a snapshot.

| location | drive lanes | connectors | junctions | signals | crosswalks | build s | km (3×120 s) | avg mph | ego collisions | violations |
|---|---|---|---|---|---|---|---|---|---|---|
| boston_downtown | 671 | 933 | 160 | 63 | 246 | 0.70 | 0.86 | 5.3 | 0 | 0 |
| chicago_loop | 890 | 1164 | 91 | 75 | 342 | 0.81 | 1.02 | 6.3 | 0 | 0 |
| dc_downtown | 930 | 1392 | 80 | 70 | 324 | 0.71 | 0.99 | 6.2 | 0 | 0 |
| la_downtown | 691 | 885 | 67 | 61 | 236 | 0.62 | 1.25 | 7.7 | 0 | 1 (red light) |
| manhattan_lower_midtown | 538 | 655 | 73 | 73 | 281 | 0.57 | 1.12 | 6.9 | 0 | 1 (red light) |
| miami_downtown | 560 | 800 | 84 | 62 | 251 | 0.62 | 2.19 | 13.5 | 0 | 0 |
| ngsim_lankershim | 385 | 539 | 40 | 10 | 43 | 0.35 | 2.07 | 12.8 | 0 | 0 |
| ngsim_peachtree | 370 | 571 | 59 | 29 | 119 | 0.39 | 0.76 | 4.7 | 0 | 0 |
| philly_center_city | 731 | 978 | 157 | 82 | 334 | 0.75 | 0.79 | 4.9 | 0 | 0 |
| phoenix_downtown | 534 | 833 | 64 | 41 | 184 | 0.59 | 1.23 | 7.6 | 0 | 0 |
| pittsburgh_downtown | 714 | 1130 | 119 | 85 | 345 | 0.87 | 0.49 | 3.0 | 0 | 0 |
| seattle_downtown | 839 | 1181 | 121 | 98 | 383 | 0.84 | 1.76 | 10.9 | 0 | 0 |
| sf_downtown | 760 | 1014 | 106 | 73 | 286 | 0.73 | 1.24 | 7.7 | 0 | 0 |
| plano_preston | 342 | 409 | 30 | 6 | 32 | 0.41 | 2.61 | 16.2 | 0 | 0 |
| irvine_jamboree | 359 | 443 | 20 | 8 | 48 | 0.38 | 1.42 | 8.8 | 0 | 0 |
| seattle_capitol_hill | 659 | 1418 | 124 | 35 | 142 | 0.83 | 0.80 | 5.0 | 0 | 1 (crosswalk) |
| slc_downtown | 602 | 820 | 56 | 34 | 179 | 0.66 | 0.88 | 5.5 | 0 | 1 (red light) |
| marfa_tx | 407 | 995 | 100 | 0 | 0 | 0.60 | 2.06 | 12.7 | 0 | 0 |

For reference, the procedural `city` map covers 1.40 km at 8.6 mph over the same 3 × 120 s.

**`extreme` stress** (2 seeds × 120 s): Chicago, Manhattan, Plano and Marfa had 0 ego collisions and
0 violations.

**NPC–NPC collisions** run higher than on the procedural city: 4–48 per 3 × 120 s, against 3 for the city.
That comes from the uncontrolled unsignalised junctions. The worst cases are arterials with many minor
side streets: Lankershim at `normal`, and Plano at `extreme` with 55.

**Planner failures observed** (none caused by map geometry; reported, not fixed):

- `osm:la_downtown`, normal, seed 13, t ≈ 109–111 s. The planner was already braking for a red light with
  20 s left. It triggered "EMERGENCY SWERVE RIGHT" 11 m before the stop line, past `lc_ok_until`. While
  "completing lane change fast" it accelerated at +1.5 m/s² through the red (`signal`, West 9th Street).
  This reproduces with the current planner.
- `osm:seattle_capitol_hill`, normal, seed 12, t ≈ 26.5 s. The ego creeps through a green connector at
  1–2 m/s with pedestrian #77 on the crosswalk, and its reason stays "Cruising" (`crosswalk`). This
  reproduces.
- `osm:manhattan_lower_midtown` seed 13 (t ≈ 101 s, 8th Avenue) and `osm:slc_downtown` seed 13 (t ≈ 75 s,
  200 West) logged red-light entries. Neither reproduces after `planner/ego.py` changed during the run.
- Routing: `Route.walk` and `Route.wanted_lane_change` don't chain lane changes (see above), so roaming
  trips on 3+ lane roads can circle a block.
