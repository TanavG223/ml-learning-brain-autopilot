# viz/: live 3D visualizer and control panel

A browser view in the style of an FSD in-car display. It shows the ego car, the traffic around it, lane geometry, live signals, the chosen path, candidate and predicted trajectories, and a "thinking" panel. A control bar and keyboard shortcuts drive the sim.

Stack: Vite 8, TypeScript 7 and Three.js 0.187 (exact versions are pinned in `package.json`), managed with pnpm.
It implements [`server/PROTOCOL.md`](../server/PROTOCOL.md) v1 plus the v1.1 additions (every v1.1 field is optional, so a v1 server still works).

## Run

```bash
cd viz
pnpm install

# 1) a sim on :8765, either the real one or the mock:
pnpm mock                  # node mock/mock-server.mjs  (ws://localhost:8765/ws)

# 2) the dev server (proxies /ws -> ws://localhost:8765)
pnpm dev                   # http://localhost:5173
```

- `SIM_URL=ws://host:port pnpm dev` points the dev proxy at a different sim.
- The mock listens on `MOCK_PORT` (or `PORT`, default 8765), e.g. `MOCK_PORT=8799 pnpm mock` with `SIM_URL=ws://localhost:8799 pnpm exec vite --port 5181`.
- `MOCK_JITTER=1 pnpm mock` makes the mock send frames the way the real server does under load: 35–85 ms apart, with occasional 120–180 ms stalls, and each frame carrying however many 0.05 s ticks have accrued. Use it to check playback smoothness.
- `?ws=ws://host:port/ws` in the page URL overrides the socket URL at runtime.
- By default the client connects to `ws(s)://<same host>/ws` and reconnects automatically with backoff (0.4 s, doubling up to 5 s).

## Build

```bash
pnpm build                 # tsc typecheck + vite build -> viz/dist/
pnpm preview               # serve dist/ locally (also proxies /ws)
```

`dist/` uses relative asset paths. The Python server can mount it at `/`, for example with
`StaticFiles(directory="viz/dist", html=True)`, next to its `/ws` endpoint.

## Mock server

`mock/mock-server.mjs` is a self-contained Node WebSocket server. It sends fake but plausible data and responds to every command.

- **city**: a 2×2 grid of signalized intersections with 2 lanes each way, bike lanes, raised sidewalks, zebra crosswalks and stop lines. Signals cycle through protected-left, through and walk phases. Cars, trucks and buses use IDM car-following, queue at red lights and change lanes around blockages. Pedestrians cross on WALK and bikes use the bike lanes. The ego car loops the centre block with right turns, stops for lights, passes a stalled car and returns right before each turn. There are 4 destinations.
- **highway**: a 3+3 lane interstate with Exit 41 and Exit 42. The ego keeps right, passes slower cars, moves right ahead of its exit and takes the ramp. Traffic is recycled in a window around the ego.
- **stress**: `off` is calm. `normal` adds a stalled car, jaywalkers and cut-ins. `extreme` adds about 200 agents, red-light runners and frequent jaywalkers and cut-ins; use it to check rendering performance.
- **events**: lane change start, complete and rejected (with the RSS gap reason), red-light and speeding violations, collisions with an at-fault flag, takeover, arrival and reset.
- **v1.1**: `hello.scenarios`, `metro` in the map list (in the mock it is the city grid under the name `metro`, and it is the default), and `state.profile`, `speed_offset`, `tour`, `ego_signal` (city only, with `time_left` from the phase table), `scenario` and `route.roam`. It also reports a `crashed` agent flag.
- **scenarios**: `lead_brake` (highway: the car 38 m ahead brakes at 7.5 m/s² to a stop) and `ped_dart` (city: a pedestrian runs into the road). `driver: "naive"` ignores the scripted hazard, so it crashes; `"planner"` brakes and the scenario reports `avoided` after 10 s. `"oracle"` is accepted and behaves like the planner.
- **v1.2 (camera-only perception)**: `map.cameras` carries the same 4-camera rig as the real server (front 120° / 165 m, rear 100° / 149 m, two 190° fisheye sides / 52 m). `state.perception` is computed per frame: an agent is `visible` to a camera when it is inside that camera's HFOV and its per-class range, and the 2D ray from the camera to it is not blocked by a car, truck or bus (cars cannot hide tall targets). Agents seen within the last 1 s stay `tracked` (coasting). Agents within 80 m that no camera sees are `occluded`. `{"cmd":"perception","value":"truth"}` makes everything visible. Scenarios carry `road`, `desc` and `nhtsa`. Two extra scenarios: `ped_behind_bus` (a stalled bus 30 m ahead with a pedestrian waiting behind it, occluded, who steps out after 4.5 s) and `zoo`, a render test with debris, a child, a deer-like animal, a wrong-way car and an erratic/impaired driver.

## Controls

| Action | UI | Key |
|---|---|---|
| Lane change left / right | ◀ Lane / Lane ▶ | ← / → |
| Take over / re-engage | Take over | T |
| Throttle / brake (manual only, hold) | ▲ / ▼ | ↑ / ↓ |
| Pause / resume | Pause | Space |
| Step one tick (paused) | Step | . |
| Sim speed | 1× 2× 4× 8× | n/a |
| Cycle camera (chase → top-down → orbit) | camera button | C |
| Destination | dropdown, or click the minimap (nearest destination) | n/a |
| Take / skip next exit | buttons (highway and metro maps) | n/a |
| Auto-tour across city and highway | Tour toggle (follows `state.tour`) | n/a |
| Scripted crash scenario | Scenarios menu + Planner (ours) / Naive driver + Run; the banner has "Replay with other driver", "Replay" and "Exit" | n/a |
| Profile, speed offset (±20 %) | segmented buttons, slider (double-click resets it) | n/a |
| Map, stress, seed, reset | bottom-left group | n/a |
| Show candidates / predictions | checkboxes | n/a |
| Camera strip on / off | Cameras checkbox | V |
| Make a camera the main view | click its tile (click again, or C, to go back) | C exits |
| Camera coverage wedges | Coverage checkbox (off by default) | n/a |
| Perception: cameras / ground truth | segmented control (sends `perception`; shown when `hello.perception` offers both) | n/a |

In top-down view the mouse wheel zooms. Orbit mode uses OrbitControls, and its target follows the ego.

## Code map

```
src/
  types.ts          protocol types (mirror of PROTOCOL.md) + helpers
  net.ts            WebSocket client, auto-reconnect
  frames.ts         Timeline: jitter buffer keyed on sim time t (adaptive delay, pause / speed / reset), pooled agent records
  main.ts           wiring + render loop
  scene/
    world.ts        renderer, lights, fog, per-frame update
    map.ts          static map -> a few merged meshes (surfaces, curbs, paint, zebras, labels)
    signals.ts      mast-arm signals: poles/arms/housings merged, lamps + halos instanced, lit from state.signals
    fx.ts           collision marker (pulse rings, ground glow, light column)
    models.ts       low-poly car/truck/bus/bike/ped geometry (merged, vertex colours)
    agents.ts       InstancedMesh per kind + instanced brake lights, focus/warn rings, blob shadows, id tags
    ego.ts          ego car (brake lights, blinkers, under-glow)
    overlays.ts     soft ribbons: plan path (glow), candidates, predictions, route (allocation-free rebuilds)
    camera.ts       chase / top-down / orbit rig
    cams.ts         one ego camera view: render target, mount pose, perspective or fisheye, world -> pixel projection
    camsys.ts       the rig: round-robin strip refresh, camera-as-main-view, compositing into the main canvas
    coverage.ts     per-camera FOV wedges on the ground (vehicle range + dashed pedestrian arc)
    layers.ts       render layers: 0 both, 1 main view only (labels, rings, ghosts), 2 ego cameras only
    sky.ts          gradient sky dome (fog colour = horizon colour)
    textures.ts     procedural tileable textures: asphalt, concrete, grass, facades, light pools (mipmapped, anisotropic)
    geom.ts, palette.ts
  ui/
    hud.ts          speed, limit sign, autopilot state, blinkers, maneuver + ETA cards, "Seeing N · Hidden M" chip
    camstrip.ts     camera tile strip: layout, headers (name · resolution · range), 2D boxes from per_cam
    thinking.ts     reason, candidates, law checks, metrics, event log
    controls.ts     control bar + keyboard
    minimap.ts      2D canvas minimap (click -> nearest destination)
    status.ts       connection pill + empty state
mock/mock-server.mjs
```

Performance: each agent kind is one instanced draw, and the static map (roads, sidewalks, curbs, paint, buildings, trees, streetlights) is merged into one mesh per material. No shadow maps are used (blob shadows only). Per frame the loop does no allocation in steady state: agent records, perception sets, ribbon buffers and camera boxes are pooled. HUD text is only written when it changes, candidate rows are patched in place, and the route ribbon is rebuilt only when its points change. On the real server (metro, 209 agents, steady 20 Hz, 1280×800 at dpr 2, M5 Pro) with the camera strip on: 120 fps, frame time p50 8.3 ms / p95 9.1 ms / p99 9.3 ms, loop CPU p95 1.1 ms, no frames over 20 ms and no long tasks. With the coverage overlay on as well: p95 9.3 ms, CPU p95 1.5 ms. Building the metro map (about 1,700 buildings, 1,800 trees, 900 streetlights, 8,700 curb pieces) takes about 0.3 s.

### Ego cameras

- **Rig**: one view per `map.cameras` entry, placed at the camera's `(x, y)` and `yaw_deg` on the ego, with a mount height and slight down-pitch per position (front 1.4 m / −2°, rear 0.85 m / −9°, sides 1.05 m / −14°).
- **Strip**: tiles in the order left · front · right · rear, with the front tile wider. Each tile shows name, sensor resolution and vehicle range, and its tooltip gives the model, lens, ranges and rendering method. Views render into small MSAA half-float targets (tile size × dpr, not the sensor resolution). At most one strip view is refreshed per animation frame, each at up to 20 Hz, so the strip costs about one small render per frame. The main window never waits for it.
- **Fisheye**: the 190° side cameras use a true equidistant projection (r = f·θ) applied as a post-pass. Each side camera renders two perspective faces yawed ±hfov/4. A fullscreen shader maps every output pixel to a ray and samples whichever face contains it; rays beyond 95° go black, which gives the circular fisheye edge. Rectilinear cameras are plain perspective cameras with the given HFOV.
- **Boxes**: 2D boxes and `kind distance` labels come from `perception.per_cam[name]` only (8 box corners projected with the same projection as the view, perspective or fisheye). Hidden agents are never boxed. Boxes are coloured by kind; wrong-way is red and erratic is orange.
- **Main view**: clicking a tile renders that camera full-window (at ≤ 1.5 dpr) with its boxes; click again or press C to return.
- **Layers**: labels, rings, ghosts and the dashed outlines exist only in the main view (layer 1). The camera views see untracked agents as normal opaque bodies (layer 2), because the cameras show the world, not the planner's belief. Overlays, the ego and coverage are hidden during camera passes.

### Perception styling

- Agents not in `perception.tracked` are drawn as grey translucent ghosts with a dashed footprint outline. Those in `occluded` get a grey `#id · occluded` tag (tags use leftover label slots, focus and warnings come first).
- Tracked-but-not-visible agents (coasting) are slightly faded.
- The HUD chip shows the mode (CAMERAS / GROUND TRUTH) and "Seeing N · Hidden M" (`visible` / `occluded` counts).
- Missing `perception`, or `mode: "truth"`, renders everything as tracked.

### Map look

- Roads, intersections and ramps share one asphalt material (world-space UVs, so pieces join without seams). They write stencil 1. The server's sidewalk polygons are corridors that also cover the road, so the raised sidewalk/median tops (14 cm) draw only where the stencil is not 1. Curb walls are generated only where a raised surface meets a road or bike lane, and outer drop walls only where it meets open ground.
- Lane paint sits 2 cm up with a polygon offset and a lower render order, so it never z-fights; textures are mipmapped with anisotropic filtering against distance shimmer.
- Low-poly buildings fill the gaps between roads (packed on a rasterised occupancy grid, muted colours, a few lit windows). Trees line the curbs, streetlights every ~34 m with soft additive light pools. The sky is a gradient dome and the fog colour matches its horizon.
- Ground-hugging overlays (plan ribbons) use a strong polygon offset. Coverage wedges are drawn without depth test so they stay readable through buildings.

## How the client reads the protocol (what the server should match)

1. **Agent `id`** may be a number or a string. The client normalises ids (numbers, and digit-only strings, become numbers; anything else stays a string), and `plan.focus` is matched the same way.
2. **Agent pose** `(x, y)` is the centre of the `l × w` footprint (not the rear axle), and `h` is the yaw of the long axis. The same applies to `ego`.
3. **`flags`** is a comma-separated string. Whitespace is trimmed and unknown flags are ignored. Agents only get brake lights from the `brake` flag (agent tuples carry no `a`). The ego uses `ego.a < -1`.
4. **Unknown agent `kind`** renders as a car. Pedestrian and bike `l` and `w` are ignored (fixed-size models). Car, truck and bus models are scaled to `l` and `w`.
5. **`ego.blinker`**: JSON `null` and the string `"null"` both mean off.
6. **`state.signals`** is expected to hold the full dictionary every frame. A missing signal id keeps its last drawn state. For a head with group `g`, the ball shows `signals[id][g]` and the left arrow shows `signals[id][g + "_left"]`. `walk_ns` and `walk_ew` are not drawn. The mock treats `walk_ns` as pedestrians walking parallel to NS traffic, which means crossing the EW street.
7. **Signal heads** are drawn exactly at `(x, y)`, centred 5.5 m up and facing `heading`. Each head has a 3-ball housing, a left-arrow section on the driver's left, visors, and a backplate with a yellow border on the front face. Lit lamps are emissive and have additive halos. Pole placement is not in the protocol. Starting from each head, the client searches toward the approaching traffic's right side (up to 18 m) for the first point inside a `sidewalk` surface. It puts the pole about 0.9 m into that sidewalk and runs a mast arm from the pole out past the head. If no sidewalk is found, the pole goes 6.5 m to the right. The server should place each head over the lanes it controls, on the far side of the intersection (US style).
8. **Surfaces** are drawn in this z-order: ground, grass, road/intersection/ramp (same material), bike (green tint), sidewalk/median tops (14 cm, stencil-masked so they never cover a road). Polygons may be concave and either winding. A closing duplicate point is fine. Pedestrians standing on a sidewalk are lifted onto it.
9. **Marks** must be sent as continuous polylines. The client applies the dash pattern itself (3 m dash, 6 m gap), so the server should not send pre-dashed segments. `double` is drawn as two 0.12 m lines centred 0.34 m apart. Lines are 0.14 m wide.
10. **Crosswalk `poly`** is a 4-point rectangle. The long edge is the crossing direction. The client draws 0.6 m bars every 1.2 m along it, each bar spanning the short edge.
11. **Stop lines** are drawn 0.5 m wide between the 2 points of `pts`.
12. **Label `heading`** is the text baseline direction. The client flips it by π if needed so text is never upside-down in a north-up view.
13. **`route`**: `pts` should start near the ego. If `next` is non-null the maneuver card is shown. Its icon is picked by keyword in `next.text` (left, right, exit/ramp, arrive/destination, u-turn, otherwise straight), and `dist` is shown in ft or mi. `dest`, `eta_s` and `remaining_m` drive the destination card. The client syncs the destination dropdown by matching `route.dest` against `map.destinations[].name`, so `route.dest` should equal a destination's `name`.
14. **`law.speed_limit`** is in m/s. It is displayed rounded to the nearest 5 mph, and `null` hides the sign.
15. **`metrics.min_ttc`** is shown as-is: `null` or a value ≥ 99 shows "—", and a value under 1.5 s is highlighted. The mock reports the episode minimum, not the instantaneous value.
16. **`events`** are deltas. The client appends every frame's events, so the server must not resend old ones. `collision` and `violation` show in red and `warn` in amber.
17. **Optional fields**: `plan`, `route`, `law`, `metrics` and `events` may each be missing or `null`, and the UI degrades gracefully. A `state` that arrives before any `map` is dropped. Message order between `hello` and `map` does not matter.
18. **Frame timing / playback** (`frames.ts`): frames go into a ring buffer keyed on sim time `t`. Every animation frame renders at `renderT`. That clock advances at the measured sim rate (the nominal `sim_speed`, unless the server is clearly not keeping up) and is steered toward `latest_t + elapsed·rate − delay·rate`. `delay` is about 1.25 frame intervals plus 3σ of arrival jitter, with a floor of 0.12 s and a cap of 0.4 s. Small drift is trimmed gently inside a dead band. Larger drift, such as after a speed change, re-syncs smoothly over about 0.3 s. Only a hopeless gap (more than max(3 s, 2·rate) of sim time, e.g. after a hidden tab) jumps. Positions and headings (shortest arc) are interpolated between the two frames that bracket `renderT`. If the buffer runs dry the client extrapolates for up to about 0.15 s of wall time, then holds. When paused, `t` stops and the clock glides onto the held frame. Each `step` glides forward one tick. On resume the clock waits about one delay so playback restarts at full speed. If `t` goes backwards (a reset) the buffer is cleared. Ego, agents, camera, plan/route overlays, signals, HUD and minimap all use the same instant. Overlays, signals and HUD come from the frame nearest `renderT`. Events and control toggles are applied on arrival. The server should keep sending while paused (repeating `t`). The client shows a "no frames for N s" warning after 1.5 s of silence. Poses that jump more than 40 m between frames snap instead of interpolating.
19. **After `reset`** the server should send a new `map`. The client then clears agents and overlays and puts a divider in the event log.
20. **Toggles follow server state**: pause comes from `state.paused`, takeover from `ego.mode`, and sim speed from `state.sim_speed`. The client sends `{"cmd":"takeover","on":!manual}` and `{"cmd":"pause","on":!paused}`. Since v1.1, `state.profile`, `state.speed_offset` and `state.tour` drive the profile buttons, the speed slider and the Tour toggle. A local change wins for 0.8 s and while the slider is being dragged.
21. **`manual`** is sent at 10 Hz while ↑/↓ (or ▲/▼) is held, with `throttle` ±1, followed by a final `throttle: 0` on release. It is only sent while in manual mode. The server can either hold the last value or decay it. The mock decays to 0 after 400 ms without a message.
22. **`exit`** buttons are enabled only when `map.name` is `"highway"` or `"metro"`. On other maps the mock replies with a `warn` event.
23. **`reset.seed`**: an empty seed field sends `null` (random seed), otherwise a non-negative integer. `map` and `stress` come from the `hello` lists.
24. **`set_destination`** with `id: null` clears the destination. A minimap click sends the destination nearest the click.
25. **`ego_signal`** (v1.1) drives the traffic-light widget at the top of the HUD. It shows the colour as a lit lamp; when `arrow` is true the lit lamp becomes an arrow (pointing right when `movement` is `right`, otherwise left). It also shows the movement, the distance in ft/mi ("at the line" under 3 m) and a countdown when `time_left` is present. The widget pulses when the light is red or yellow and closer than 45 m. `null` hides it.
26. **`scenario`** (v1.1) drives the banner under the navigation cards. It shows the name, the driver (`planner` → "Planner (ours)", `naive` → "Naive driver"), the status (RUNNING / AVOIDED in green / COLLISION in red), `t` and `note`. "Replay with …" resends `{"cmd":"scenario","id","driver":<other>}`. "Exit" sends a `reset` with the map, stress and seed selected in the control bar. `null` hides the banner. The Scenarios menu is built from `hello.scenarios` and hidden if there are none.
27. **Collisions**: an agent whose flags contain `crashed` is tinted red and gets a pulsing red ring and a "crashed" tag. The first frame it appears in spawns a marker (expanding red rings, ground glow and a light column) at the contact point between the ego and that agent, and flashes the screen edges red. A `collision` event with no `crashed` agent marks the agent nearest the ego when playback reaches the event's `t`.
28. **`route.roam`** true adds "(free roam)" next to the destination, or shows "Free roam" when there is no destination.
29. **`map.cameras`** (v1.2) builds the camera strip, the camera views and the coverage wedges. Missing or empty hides the strip. `res`, `ranges_m`, `model` and `lens` are only displayed. `hfov_deg` over 180 uses the fisheye path.
30. **`state.perception`** (v1.2): `visible`, `tracked`, `occluded` and `per_cam` hold agent ids (matched like `plan.focus`). If `tracked` is missing it defaults to `visible`. `per_cam` keys are camera names.
31. **`hello.perception`** shows the Cameras / Ground truth control when it lists both; the control follows `state.perception.mode` (local change wins for 0.8 s). **`hello.drivers`** decides which driver buttons show (Planner / Naive / Oracle).
32. **Scenarios** are grouped in the menu by `road`, with `desc`, `nhtsa` and the map in the tooltip. Maps named `osm:<name>` are listed under "Real cities" with a prettified name.
33. **Agent kinds and flags** (v1.2): `debris` is a low dark box. `ped` + `child` is a smaller pedestrian, `ped` + `animal` a low, long deer-like shape. `wrongway` shows a red "wrong-way" tag; `erratic`, `aggressive`, `hostile`, `distracted` and `impaired` show an orange tag (the most specific one wins).
