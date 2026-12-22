# Sim ⇄ Visualizer protocol (v1)

Transport: JSON text frames over WebSocket at `/ws` (server: FastAPI on `localhost:8765`).
Units: meters, seconds, radians. Map frame: **x = east, y = north**, heading `h` is CCW from +x.
Three.js mapping: map `(x, y)` → world `(x, 0, -y)`; heading `h` → `rotation.y = h`.

## Server → client

### `hello` (once, on connect)
```json
{"type": "hello", "version": 1, "maps": ["city", "highway"], "stress_levels": ["off", "normal", "extreme"]}
```

### `map` (on connect and after every reset)
```jsonc
{
  "type": "map",
  "map": {
    "name": "city",                       // or "highway"
    "bounds": [xmin, ymin, xmax, ymax],
    "surfaces": [ {"kind": "road|intersection|sidewalk|bike|ramp|median|grass", "poly": [[x,y], ...]} ],
    "marks":    [ {"pts": [[x,y], ...], "color": "white|yellow", "style": "solid|dashed|double"} ],
    "crosswalks": [ {"id": "cw_3_2_e", "poly": [[x,y],[x,y],[x,y],[x,y]]} ],   // rectangle; client draws zebra bars
    "stoplines":  [ {"pts": [[x,y],[x,y]]} ],
    "signals":  [ {"id": "sig_2_3", "heads": [ {"x": 0, "y": 0, "heading": 0.0, "group": "ns|ew"} ]} ],
    "lanes":    [ {"id": "L12", "pts": [[x,y], ...], "width": 3.5, "kind": "drive|bike|connector|ramp", "road": "Oak Ave"} ],
    "destinations": [ {"id": "d_city_hall", "name": "City Hall (Oak Ave & 2nd St)", "x": 0, "y": 0} ],
    "labels":   [ {"text": "Oak Ave", "x": 0, "y": 0, "heading": 0.0} ]
  }
}
```
A signal head's `heading` is the direction the head faces (toward approaching traffic). `group` says which
phase group controls it: a head with group `ns` shows `ns` (through ball) and `ns_left` (left arrow).

### `state` (~20 Hz)
```jsonc
{
  "type": "state",
  "t": 12.35, "paused": false, "sim_speed": 1.0,
  "ego": {"x": 0, "y": 0, "h": 0, "v": 11.2, "a": -0.4, "l": 4.7, "w": 1.9,
          "mode": "auto|manual", "blinker": "left|right|null", "lane": "L12"},
  "agents": [ [id, "car|truck|bus|bike|ped", x, y, h, v, l, w, "flags"], ... ],
      // flags: "" or comma list of: brake, runner (red-light runner), jaywalk, cutin, stalled
  "signals": { "sig_2_3": {"ns": "G|Y|R", "ns_left": "G|Y|R", "ew": "G|Y|R", "ew_left": "G|Y|R",
                           "walk_ns": "WALK|FDW|DW", "walk_ew": "WALK|FDW|DW"} },
  "plan": {
    "path": [[x,y], ...],                       // chosen trajectory (next ~4 s)
    "candidates": [ {"name": "Keep lane · +0.8 m/s²", "ok": true, "score": 3.2, "why": "", "pts": [[x,y], ...]} ],
         // rejected ones: ok=false, score=null, why="collision with ped #45 in 2.2 s"
    "reason": "Yielding to pedestrian #45 in crosswalk",
    "predictions": [ {"id": 45, "pts": [[x,y], ...], "risk": true} ],
    "focus": [45]                               // agent ids constraining the plan (highlight these)
  },
  "route": {"pts": [[x,y], ...], "dest": "City Hall (Oak Ave & 2nd St)",
            "next": {"text": "Turn left onto Oak Ave", "dist": 120.0},
            "eta_s": 95.0, "remaining_m": 640.0},
      // all of dest/next/eta_s/remaining_m may be null when no destination is set
  "law": {"ruleset": "US-generic (sim)", "speed_limit": 11.18,
          "checks": [ {"name": "Traffic signal", "ok": true, "detail": "Green"} ]},
  "metrics": {"distance_m": 1200.0, "collisions": 0, "at_fault": 0, "violations": 0,
              "min_ttc": 3.4, "interventions": 0},
  "events": [ {"t": 12.3, "kind": "info|warn|collision|violation", "text": "Lane change left complete"} ]
      // only events new since the previous frame
}
```

## Client → server
```jsonc
{"cmd": "set_destination", "id": "d_city_hall"}       // id=null clears
{"cmd": "lane_change", "dir": "left|right"}
{"cmd": "exit", "action": "take|skip"}                 // highway: take next exit / skip it
{"cmd": "profile", "value": "chill|normal|assertive"}
{"cmd": "speed_offset", "value": 0.1}                  // fraction of limit, -0.2 .. +0.2
{"cmd": "takeover", "on": true}                        // manual mode (lane-bound in sim)
{"cmd": "manual", "throttle": 0.5}                     // -1 (full brake) .. 1 (full throttle), manual mode only
{"cmd": "pause", "on": true}
{"cmd": "step"}                                        // advance one planner tick while paused
{"cmd": "sim_speed", "value": 2.0}                     // 0.25 .. 8
{"cmd": "reset", "map": "city|highway", "stress": "off|normal|extreme", "seed": 7}   // seed may be null
```

---

## v1.1 additions (2026-12-16)

### `hello`
```jsonc
{"type": "hello", "version": 1.1,
 "maps": ["metro", "city", "highway"],          // metro = city grid + highway connected by ramps (default)
 "stress_levels": ["off", "normal", "extreme"],
 "scenarios": [ {"id": "lead_brake", "name": "Lead car slams brakes", "description": "…", "map": "highway"} ]}
```

### `state` new fields
```jsonc
{
  "profile": "normal", "speed_offset": 0.0,      // echo of current settings
  "tour": true,                                  // auto-tour: picks destinations across city + highway
  "ego_signal": {"color": "G|Y|R", "arrow": false, "movement": "straight|left|right", "dist": 42.0,
                 "time_left": 6.5} ,             // the signal controlling the ego's next movement; null if none ahead (<150 m)
  "scenario": {"id": "lead_brake", "name": "Lead car slams brakes", "driver": "planner|naive",
               "status": "running|avoided|collision", "note": "…", "t": 4.2} ,   // null when not in a scenario
  "route": { …, "roam": false }                  // route.dest is now exactly a destinations[].name
}
```
`t` is simulation time and increases by exactly 0.05 s per tick; frames are emitted every 50 ms of *wall* time
and may contain several ticks (sim speed > 1) or repeat `t` (paused). Clients should interpolate on `t`.

### Client → server
```jsonc
{"cmd": "tour", "on": true}                                   // auto-tour on/off
{"cmd": "scenario", "id": "lead_brake", "driver": "planner"}  // load a scripted crash scenario; driver "naive" = no prediction/safety layer
```


## v1.2 additions (camera perception, scenarios, drivers)

- **hello** adds:
  - `scenarios[]`: `{id, name, road, map, desc, nhtsa}`
  - `drivers`: `["planner", "naive", "oracle"]`
  - `perception`: `["cameras", "degraded", "pixels", "truth"]`
  - `maps` may contain `"osm:<name>"` real-city maps.
- **map** adds `map.cameras[]`: `{name, x, y, yaw_deg, hfov_deg, res: [w, h], ranges_m: {vehicle, pedestrian, cyclist}, model, lens}`.
- **state** adds:
  - `perception`: `{mode, visible[], tracked[], occluded[], per_cam: {front, rear, left, right}}`
  - `driver`
  - `scenario`: `{id, name, driver, status, note, t, reaction_s, min_gap_m}`
- **agents**:
  - New kind `debris`.
  - New flags: `wrongway`, `erratic`, `aggressive`, `hostile`, `distracted`, `impaired`, `child`, `animal`, `unscripted-path`.
- **commands**:
  - `{"cmd": "perception", "value": "cameras" | "degraded" | "pixels" | "truth"}`
  - `{"cmd": "scenario", "id", "driver", "seed"?}`
  - `{"cmd": "reset", ..., "tour": true}`
- **Stream timing:** the server runs the sim in its own thread and sends a snapshot every 50 ms of wall time, also while paused. `t` advances by exactly 0.05 per sim tick.
