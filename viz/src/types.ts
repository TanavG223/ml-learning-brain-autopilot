// Mirrors server/PROTOCOL.md (v1 + v1.1 additions). Units: metres, seconds, radians.
// Map frame: x = east, y = north, heading CCW from +x. Three.js: (x, y) -> (x, 0, -y), h -> rotation.y.

/** map-frame point; an optional 3rd value is the rendered height (bridges / ramps) */
export type XY = [number, number, number?];
export type AgentId = number | string;

// ───────── server → client ─────────

export interface ScenarioDef {
  id: string;
  name: string;
  description?: string;
  /** v1.2: short description (tooltip) */
  desc?: string | null;
  /** v1.2: road type used to group the menu ("highway" | "city" | …) */
  road?: string | null;
  map?: string;
  /** v1.2: NHTSA pre-crash typology reference */
  nhtsa?: string | null;
}

export interface HelloMsg {
  type: 'hello';
  version: number;
  maps: string[];
  stress_levels: string[];
  /** what the live session starts as (keeps the menus in sync) */
  live?: { map?: string; stress?: string; weather?: string };
  /** v1.4: weather presets */
  weathers?: string[];
  /** v1.1 */
  scenarios?: ScenarioDef[];
  /** v1.2: available drivers, e.g. ["planner","naive","oracle"] */
  drivers?: string[];
  /** v1.2: perception modes, e.g. ["cameras","truth"] */
  perception?: string[];
  /** v1.3: state law packs, e.g. ["AK","AL",...] */
  states?: string[];
}

export type SurfaceKind = 'road' | 'intersection' | 'sidewalk' | 'bike' | 'ramp' | 'median' | 'grass';

export interface Surface {
  kind: SurfaceKind | string;
  poly: XY[];
  /** per-vertex height (m): on a flat map only bridge decks / ramps have it, on a terrain map every surface */
  z?: number[];
  /** index where the ribbon's second side starts */
  split?: number;
}

/** edge of a structure (bridge, viaduct, ramp on structure): fascia below + parapet above */
export interface Deck {
  pts: XY[];
  z: number[];
  /** terrain maps: ground height under each point (the gap is closed to it where the deck is low: abutments) */
  g?: number[];
}

/**
 * Ground heights of a map with real terrain: a regular grid, height (m) at (x0 + i*step, y0 + j*step) is
 * z[j*nx + i]. Already pressed ~0.25 m below every paved surface; runs underneath bridges.
 */
export interface TerrainGrid {
  x0: number;
  y0: number;
  step: number;
  nx: number;
  ny: number;
  z: number[];
}

export interface Mark {
  pts: XY[];
  color: 'white' | 'yellow' | string;
  style: 'solid' | 'dashed' | 'double' | string;
  z?: number[];
}

export interface Crosswalk {
  id: string;
  poly: XY[];
  z?: number;
  /** false = a legal but unpainted crossing (stop-sign / residential corner) */
  marked?: boolean;
}

export interface StopLine {
  pts: XY[];
  z?: number;
}

export type SignalGroup = 'ns' | 'ew';

export interface SignalHead {
  x: number;
  y: number;
  /** direction the head faces (toward approaching traffic) */
  heading: number;
  group: SignalGroup | string;
}

export interface SignalDef {
  id: string;
  heads: SignalHead[];
  z?: number;
}

export interface Lane {
  id: string;
  pts: XY[];
  width: number;
  kind: 'drive' | 'bike' | 'connector' | 'ramp' | string;
  road?: string | null;
  z?: number[];
}

export interface Destination {
  id: string;
  name: string;
  x: number;
  y: number;
}

export interface Label {
  text: string;
  x: number;
  y: number;
  heading: number;
  z?: number;
}

/** v1.2: a camera of the ego's vision rig (mount in vehicle frame: x forward, y left, from the vehicle centre) */
export interface CameraDef {
  name: 'front' | 'rear' | 'left' | 'right' | string;
  x: number;
  y: number;
  /** 0 = forward, + = left */
  yaw_deg: number;
  hfov_deg: number;
  res?: [number, number];
  ranges_m?: { vehicle?: number; pedestrian?: number; cyclist?: number };
  model?: string;
  lens?: string;
}

export interface WorldEnv {
  biome: string;
  time: string;
  layout?: string;
  city?: string;
  state?: string;
  seed?: number;
}

export interface MapData {
  name: string;
  bounds: [number, number, number, number];
  surfaces: Surface[];
  /** ground cover that nothing drives or walks on: lakes and parks (flat maps) */
  areas?: { kind: 'water' | 'park' | string; poly: XY[] }[];
  marks: Mark[];
  crosswalks: Crosswalk[];
  stoplines: StopLine[];
  /** stop / all-way stop / yield signs at junctions without signals: position, travel heading, height */
  signs?: { x: number; y: number; h: number; kind: string; z?: number }[];
  signals: SignalDef[];
  lanes: Lane[];
  destinations: Destination[];
  labels: Label[];
  /** bridge piers [x, y, deck z, deck width, heading, ground z (terrain maps; absent = 0)] */
  piers?: number[][];
  decks?: Deck[];
  /** real building footprints: [height, x0, y0, x1, y1, ...] (metres) */
  buildings?: number[][];
  /** terrain maps: base height of buildings[i] (walls run from it to base + height) */
  building_z?: number[];
  /** real ground heights; absent = a flat world at height 0 */
  terrain?: TerrainGrid | null;
  /** generated worlds: what kind of place this is and the time of day (looks only) */
  env?: WorldEnv | null;
  /** v1.2: the ego's camera rig */
  cameras?: CameraDef[] | null;
}

export interface MapMsg {
  type: 'map';
  map: MapData;
}

export type Blinker = 'left' | 'right' | null;

export interface Ego {
  x: number;
  y: number;
  h: number;
  v: number;
  a: number;
  l: number;
  w: number;
  mode: 'auto' | 'manual' | string;
  blinker: Blinker | 'null';
  /** rendered height (on a bridge / ramp) */
  z?: number;
  lane?: string | null;
}

export type AgentKind = 'car' | 'truck' | 'bus' | 'bike' | 'ped' | 'debris';

/**
 * [id, kind, x, y, h, v, l, w, flags] — flags: "" or comma list of brake, runner, jaywalk, cutin, stalled, crashed,
 * and (v1.2) wrongway, erratic, aggressive, hostile, distracted, impaired, child, animal, unscripted-path
 */
export type AgentTuple = [AgentId, AgentKind | string, number, number, number, number, number, number, string, number?];

export type Light = 'G' | 'Y' | 'R' | 'FY';
export type Walk = 'WALK' | 'FDW' | 'DW';

export interface SignalState {
  ns?: Light;
  ns_left?: Light;
  ew?: Light;
  ew_left?: Light;
  walk_ns?: Walk;
  walk_ew?: Walk;
  [phase: string]: string | undefined;
}

export interface Candidate {
  name: string;
  ok: boolean;
  score: number | null;
  why: string;
  pts: XY[];
}

export interface Prediction {
  id: AgentId;
  pts: XY[];
  risk: boolean;
}

export interface Plan {
  path: XY[];
  candidates: Candidate[];
  reason: string;
  predictions: Prediction[];
  focus: AgentId[];
  watch?: { id: number; kind: string; risk: number; weave: number; hard_brakes: number; excursions: number; why: string }[];
}

export interface Maneuver {
  text: string;
  dist: number;
}

export interface Route {
  pts: XY[];
  z?: number[];
  dest: string | null;
  next: Maneuver | null;
  eta_s: number | null;
  remaining_m: number | null;
  /** v1.1: driving without a destination */
  roam?: boolean;
}

export interface LawCheck {
  name: string;
  ok: boolean;
  detail: string;
}

export interface Law {
  ruleset: string;
  /** v1.3: 2-letter state code of the active law pack, or null for US generic */
  state?: string | null;
  speed_limit: number | null;
  checks: LawCheck[];
}

export interface Metrics {
  distance_m: number;
  collisions: number;
  at_fault: number;
  violations: number;
  min_ttc: number | null;
  interventions: number;
}

export type EventKind = 'info' | 'warn' | 'collision' | 'violation';

export interface SimEvent {
  t: number;
  kind: EventKind | string;
  text: string;
}

/** v1.1: the signal controlling the ego's next movement */
export interface EgoSignal {
  color: Light | string;
  arrow?: boolean;
  movement?: 'straight' | 'left' | 'right' | string;
  dist?: number | null;
  time_left?: number | null;
}

export type ScenarioDriver = 'planner' | 'naive' | 'oracle';

/** v1.2: what the car perceives this frame (ids are agent ids) */
export interface Perception {
  mode: 'cameras' | 'truth' | string;
  /** seen by at least one camera this frame */
  visible?: AgentId[];
  /** visible + coasting (last seen ≤ 1 s ago) */
  tracked?: AgentId[];
  /** agents within ~80 m that no camera can see */
  occluded?: AgentId[];
  /** per camera name: the ids that camera detects */
  per_cam?: Record<string, AgentId[]>;
}

/** v1.1: active scripted scenario */
export interface ScenarioState {
  id: string;
  name: string;
  driver: ScenarioDriver | string;
  status: 'running' | 'avoided' | 'collision' | string;
  note?: string | null;
  t?: number | null;
}

export type Profile = 'chill' | 'normal' | 'hurry' | 'madmax';

export interface StateMsg {
  type: 'state';
  t: number;
  paused: boolean;
  sim_speed: number;
  ego: Ego;
  agents: AgentTuple[];
  signals: Record<string, SignalState>;
  plan?: Plan | null;
  route?: Route | null;
  law?: Law | null;
  metrics?: Metrics | null;
  events?: SimEvent[] | null;
  // v1.1 (all optional until every server sends them)
  profile?: Profile | string | null;
  speed_offset?: number | null;
  tour?: boolean | null;
  ego_signal?: EgoSignal | null;
  scenario?: ScenarioState | null;
  // v1.2
  perception?: Perception | null;
  driver?: string | null;
  // v1.3: server-side crash watchdog for this session
  watchdog?: { counts: Record<string, number>; min_gap_m: number | null; max_pen_m: number } | null;
  // v1.4: true weather (sim) + what the brain believes from its cameras and tyres
  weather?: WeatherState | null;
}

export interface WeatherState {
  name: string;
  phase: string;
  label: string;
  mu: number;
  vis: number;
  rain: number;
  fog: number;
  snow: number;
  /** ego-local grip under the car (patches: puddles / ice) */
  mu_here?: number;
  brain?: { cue: string; mu: number; mu_safe: number; brake_max: number; vis: number; v_vis: number; noise: number } | null;
}

export type ServerMsg = HelloMsg | MapMsg | StateMsg;

// ───────── client → server ─────────

export type Command =
  | { cmd: 'replay'; job: unknown; t: number; lead?: number; speed?: number }
  | { cmd: 'set_destination'; id: string | null }
  | { cmd: 'lane_change'; dir: 'left' | 'right' }
  | { cmd: 'exit'; action: 'take' | 'skip' }
  | { cmd: 'profile'; value: Profile }
  | { cmd: 'speed_offset'; value: number }
  | { cmd: 'takeover'; on: boolean }
  | { cmd: 'manual'; throttle: number }
  | { cmd: 'pause'; on: boolean }
  | { cmd: 'watching'; on: boolean }
  | { cmd: 'step' }
  | { cmd: 'sim_speed'; value: number }
  | { cmd: 'reset'; map: string; stress: string; seed: number | null; weather?: string }
  | { cmd: 'weather'; value: string }
  | { cmd: 'tour'; on: boolean }
  | { cmd: 'scenario'; id: string; driver: ScenarioDriver }
  | { cmd: 'perception'; value: 'cameras' | 'truth' }
  | { cmd: 'state'; value: string | null };

// ───────── helpers ─────────

export const AGENT = { id: 0, kind: 1, x: 2, y: 3, h: 4, v: 5, l: 6, w: 7, flags: 8 } as const;

export function parseFlags(f: string | null | undefined): Set<string> {
  const out = new Set<string>();
  if (!f) return out;
  for (const p of f.split(',')) {
    const t = p.trim();
    if (t) out.add(t);
  }
  return out;
}

export function blinkerOf(e: Ego | null | undefined): Blinker {
  const b = e?.blinker;
  return b === 'left' || b === 'right' ? b : null;
}
