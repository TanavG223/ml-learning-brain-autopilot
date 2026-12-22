import type { AgentId, StateMsg } from './types';

// ───────── agent records (parsed once per received frame, pooled) ─────────

/** render kinds: the protocol kinds plus derived ones (child = ped+child, animal = ped+animal) */
export const KINDS = ['car', 'truck', 'bus', 'bike', 'ped', 'debris', 'child', 'animal'] as const;
export type Kind = (typeof KINDS)[number];
export const K_CAR = 0;
export const K_BIKE = 3;
export const K_PED = 4;
export const K_DEBRIS = 5;
export const K_CHILD = 6;
export const K_ANIMAL = 7;
/** pedestrian-like kinds (fixed-size models, ped ring/label) */
export const isPedKind = (k: number): boolean => k === K_PED || k === K_CHILD || k === K_ANIMAL;

export const F_BRAKE = 1;
export const F_RUNNER = 2;
export const F_JAYWALK = 4;
export const F_CUTIN = 8;
export const F_STALLED = 16;
export const F_CRASHED = 32;
// v1.2 behaviour flags
export const F_WRONGWAY = 64;
export const F_ERRATIC = 128;
export const F_AGGRESSIVE = 256;
export const F_HOSTILE = 512;
export const F_DISTRACTED = 1024;
export const F_IMPAIRED = 2048;
export const F_CHILD = 4096;
export const F_ANIMAL = 8192;
export const F_BLINK_L = 16384;
export const F_BLINK_R = 32768;
/** erratic-family flags: orange tag */
export const F_ERRATIC_ANY = F_ERRATIC | F_AGGRESSIVE | F_HOSTILE | F_DISTRACTED | F_IMPAIRED;
export const F_WARN = F_RUNNER | F_JAYWALK | F_CUTIN | F_STALLED | F_WRONGWAY;
/** tag priority (first match is shown) */
export const WARN_NAMES: [number, string][] = [
  [F_CRASHED, 'crashed'],
  [F_WRONGWAY, 'wrong-way'],
  [F_RUNNER, 'runner'],
  [F_HOSTILE, 'hostile'],
  [F_AGGRESSIVE, 'aggressive'],
  [F_IMPAIRED, 'impaired'],
  [F_DISTRACTED, 'distracted'],
  [F_ERRATIC, 'erratic'],
  [F_JAYWALK, 'jaywalk'],
  [F_CUTIN, 'cutin'],
  [F_STALLED, 'stalled'],
];

export interface AgentRec {
  /** normalized id (number when the id is numeric) */
  key: AgentId;
  kind: number;
  x: number;
  y: number;
  /** rendered height (bridge deck / ramp), 0 on the ground */
  z: number;
  h: number;
  v: number;
  l: number;
  w: number;
  flags: number;
}

/** numeric ids stay numbers, digit-only strings become numbers, anything else stays a string */
export function normId(v: unknown): AgentId {
  if (typeof v === 'number') return v;
  const s = String(v);
  const n = Number(s);
  return s !== '' && Number.isInteger(n) && String(n) === s ? n : s;
}

function flagBits(f: unknown): number {
  if (typeof f !== 'string' || f.length === 0) return 0;
  let b = 0;
  if (f.includes('brake')) b |= F_BRAKE;
  if (f.includes('runner')) b |= F_RUNNER;
  if (f.includes('jaywalk')) b |= F_JAYWALK;
  if (f.includes('cutin')) b |= F_CUTIN;
  if (f.includes('stalled')) b |= F_STALLED;
  if (f.includes('crash')) b |= F_CRASHED;
  if (f.length > 5) {
    if (f.includes('wrong')) b |= F_WRONGWAY;
    if (f.includes('erratic')) b |= F_ERRATIC;
    if (f.includes('aggress')) b |= F_AGGRESSIVE;
    if (f.includes('hostile')) b |= F_HOSTILE;
    if (f.includes('distract')) b |= F_DISTRACTED;
    if (f.includes('impair')) b |= F_IMPAIRED;
    if (f.includes('child')) b |= F_CHILD;
    if (f.includes('animal')) b |= F_ANIMAL;
    if (f.includes('blink-left')) b |= F_BLINK_L;
    if (f.includes('blink-right')) b |= F_BLINK_R;
  }
  return b;
}

function kindIndex(k: unknown, flags: number): number {
  switch (k) {
    case 'truck':
      return 1;
    case 'bus':
      return 2;
    case 'bike':
      return K_BIKE;
    case 'ped':
      return flags & F_ANIMAL ? K_ANIMAL : flags & F_CHILD ? K_CHILD : K_PED;
    case 'debris':
      return K_DEBRIS;
    case 'animal':
      return K_ANIMAL;
    case 'child':
      return K_CHILD;
    default:
      return 0;
  }
}

/** per-frame perception sets (pooled with the frame) */
export interface FramePerception {
  /** false when the server sent no perception block: treat everything as tracked */
  on: boolean;
  mode: string;
  visible: Set<AgentId>;
  tracked: Set<AgentId>;
  occluded: Set<AgentId>;
  /** camera name -> ids detected by it */
  perCam: Map<string, Set<AgentId>>;
}

export interface Frame {
  /** sim time */
  t: number;
  /** wall-clock arrival (performance.now ms) */
  at: number;
  /** increments on every (re)fill, so consumers can detect a changed frame */
  seq: number;
  state: StateMsg;
  agents: Map<AgentId, AgentRec>;
  list: AgentRec[];
  focus: Set<AgentId>;
  perception: FramePerception;
}

function newPerception(): FramePerception {
  return { on: false, mode: '', visible: new Set(), tracked: new Set(), occluded: new Set(), perCam: new Map() };
}

function fillIds(dst: Set<AgentId>, src: unknown): void {
  if (!Array.isArray(src)) return;
  for (let i = 0; i < src.length; i++) dst.add(normId(src[i]));
}

const CAP = 96;
const EPS = 1e-6;

const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);

/**
 * Jitter buffer keyed on the server's simulation time `t`.
 *
 * Frames are kept in a ring. Each animation frame `advance()` moves a render clock `renderT` forward at the
 * (measured) sim rate and steers it toward `latest_t + elapsed·rate − delay·rate`, where `delay` (wall seconds)
 * adapts to the measured arrival jitter. Positions are interpolated between the two frames that bracket
 * `renderT`; if the buffer runs dry we extrapolate briefly and then hold. Pause (t stops), sim speed (t runs
 * faster than wall time) and resets (t jumps back → buffer cleared) are handled here so every consumer
 * (ego, agents, camera, overlays, HUD) samples the same instant.
 */
export class Timeline {
  private ring: Frame[] = [];
  private head = 0;
  private count = 0;
  private seq = 0;
  private free: AgentRec[] = [];

  /** sim time being displayed */
  renderT = 0;
  /** lower / upper bracketing frames and the blend factor (may exceed 1 while extrapolating) */
  a: Frame | null = null;
  b: Frame | null = null;
  alpha = 0;
  /** the frame nearest to renderT; drives overlays, signals and HUD so they line up with the poses */
  shown: Frame | null = null;

  /** current playback delay (wall seconds) */
  delay = 0.12;
  /** measured sim seconds per wall second (0 while paused) */
  rate = 1;
  /** smoothed inter-arrival interval and jitter (ms) */
  interval = 50;
  jitter = 4;
  hz = 0;
  /** bumps on every buffer reset (sim reset / new map), so layers can drop transient state */
  epoch = 0;
  /** diagnostics */
  stats = { snaps: 0, resyncs: 0, extrapolating: false, holds: 0, buffered: 0, lead: 0 };

  private primed = false;
  private lastArrival = 0;
  private errS = 0;
  private segStart = 0;
  private lastSpeed = 1;
  private lastPaused = false;
  /** after a resume, hold the clock until the server-time target catches up (buffer refills) */
  private resumeHold = false;
  private resumeHoldFor = 0;
  private advPaused = false;
  private peakR = 1;
  private resyncing = false;

  constructor() {
    for (let i = 0; i < CAP; i++) {
      this.ring.push({ t: 0, at: 0, seq: 0, state: null as unknown as StateMsg, agents: new Map(), list: [], focus: new Set(), perception: newPerception() });
    }
  }

  private at(i: number): Frame {
    return this.ring[(this.head + i) % CAP];
  }

  get latest(): Frame | null {
    return this.count ? this.at(this.count - 1) : null;
  }

  get size(): number {
    return this.count;
  }

  /** ms since the last frame arrived */
  age(now = performance.now()): number {
    return this.count ? now - this.lastArrival : Infinity;
  }

  clear(): void {
    for (let i = 0; i < this.count; i++) this.recycle(this.at(i));
    this.head = 0;
    this.count = 0;
    this.a = this.b = this.shown = null;
    this.alpha = 0;
    this.primed = false;
    this.errS = 0;
    this.epoch++;
  }

  private recycle(f: Frame): void {
    for (const r of f.list) this.free.push(r);
    f.list.length = 0;
    f.agents.clear();
    f.focus.clear();
    const p = f.perception;
    p.on = false;
    p.visible.clear();
    p.tracked.clear();
    p.occluded.clear();
    for (const s of p.perCam.values()) s.clear();
  }

  private fill(f: Frame, s: StateMsg, at: number): void {
    this.recycle(f);
    f.t = s.t;
    f.at = at;
    f.seq = ++this.seq;
    f.state = s;
    const agents = s.agents;
    if (agents) {
      for (let i = 0; i < agents.length; i++) {
        const a = agents[i];
        const r = this.free.pop() ?? { key: 0, kind: 0, x: 0, y: 0, z: 0, h: 0, v: 0, l: 0, w: 0, flags: 0 };
        r.key = normId(a[0]);
        r.flags = flagBits(a[8]);
        r.kind = kindIndex(a[1], r.flags);
        r.x = +a[2];
        r.y = +a[3];
        r.h = +a[4];
        r.v = +a[5];
        r.l = +a[6];
        r.w = +a[7];
        r.z = +(a[9] ?? 0) || 0;
        if (!Number.isFinite(r.x) || !Number.isFinite(r.y)) {
          this.free.push(r);
          continue;
        }
        if (!Number.isFinite(r.h)) r.h = 0;
        f.agents.set(r.key, r);
        f.list.push(r);
      }
    }
    const focus = s.plan?.focus;
    if (focus) for (let i = 0; i < focus.length; i++) f.focus.add(normId(focus[i]));
    const pr = s.perception;
    const fp = f.perception;
    if (pr && typeof pr === 'object') {
      fp.on = true;
      fp.mode = String(pr.mode ?? '');
      fillIds(fp.visible, pr.visible);
      fillIds(fp.tracked, pr.tracked);
      // tracked is a superset of visible; tolerate servers that only send `visible`
      if (!Array.isArray(pr.tracked)) for (const id of fp.visible) fp.tracked.add(id);
      fillIds(fp.occluded, pr.occluded);
      const pc = pr.per_cam;
      if (pc && typeof pc === 'object') {
        for (const name in pc) {
          let set = fp.perCam.get(name);
          if (!set) fp.perCam.set(name, (set = new Set()));
          fillIds(set, pc[name]);
        }
      }
    }
  }

  /** returns true when the buffer was reset (t went backwards) */
  push(s: StateMsg, now = performance.now()): boolean {
    if (!Number.isFinite(s.t)) return false;
    let reset = false;
    let L = this.latest;
    if (L && s.t < L.t - EPS) {
      this.clear();
      reset = true;
      L = null;
    }
    if (this.lastArrival) {
      const dt = clamp(now - this.lastArrival, 1, 400);
      this.interval += (dt - this.interval) * 0.08;
      this.jitter += (Math.abs(dt - this.interval) - this.jitter) * 0.08;
      this.hz = 1000 / this.interval;
    }
    this.lastArrival = now;

    if (L && Math.abs(s.t - L.t) <= EPS) {
      // same sim instant (paused / repeated): refresh the data, keep its arrival time
      this.fill(L, s, L.at);
    } else {
      if (this.count === CAP) {
        this.recycle(this.at(0));
        this.head = (this.head + 1) % CAP;
        this.count--;
      }
      const f = this.at(this.count);
      this.count++;
      this.fill(f, s, now);
    }

    // measured sim rate over the last ~1.2 s of the current segment (same speed, not paused)
    const speed = Number.isFinite(s.sim_speed) && s.sim_speed > 0 ? s.sim_speed : 1;
    const paused = !!s.paused;
    if (speed !== this.lastSpeed || paused !== this.lastPaused || reset) {
      this.segStart = this.latest!.seq;
      this.lastSpeed = speed;
      this.lastPaused = paused;
      this.rate = paused ? 0 : speed;
    } else if (!paused) {
      const N = this.latest!;
      let K: Frame | null = null;
      for (let i = this.count - 2; i >= 0; i--) {
        const f = this.at(i);
        if (f.seq < this.segStart) break;
        K = f;
        if (N.at - f.at >= 1200) break;
      }
      if (K && N.at - K.at >= 400) {
        const measured = (N.t - K.t) / ((N.at - K.at) / 1000);
        // trust the nominal speed unless the server is clearly not keeping up (or running ahead)
        const want = Math.abs(measured / speed - 1) < 0.08 ? speed : measured;
        this.rate += (want - this.rate) * 0.25;
      } else this.rate = speed;
    } else this.rate = 0;
    return reset;
  }

  /** advance the render clock by `dt` wall seconds and resample the bracketing frames */
  advance(dt: number, now = performance.now()): boolean {
    const L = this.latest;
    if (!L) return false;
    const paused = !!L.state.paused;
    const rate = paused ? 0 : Math.max(0, this.rate);
    const R = Math.max(rate, 1);

    // adaptive delay: one frame interval plus ~3σ of arrival jitter, never below 0.12 s
    const want = clamp((this.interval * 1.25 + this.jitter * 3) / 1000 + 0.02, 0.12, 0.4);
    this.delay += (want - this.delay) * (1 - Math.exp(-dt / (want > this.delay ? 0.5 : 4)));

    const since = Math.min((now - L.at) / 1000, 0.3);
    const target = rate === 0 ? L.t : L.t + since * rate - this.delay * rate;

    if (this.advPaused && rate > 0) {
      this.resumeHold = true;
      this.resumeHoldFor = 0;
    }
    this.advPaused = rate === 0;

    if (!this.primed) {
      this.renderT = target;
      this.errS = 0;
      this.primed = true;
    } else if (this.resumeHold) {
      // just resumed: we are sitting on the newest frame; wait (motionless, as when paused) until the
      // target has moved past us so playback restarts at full speed with a full buffer behind it
      this.resumeHoldFor += dt;
      if (target >= this.renderT || this.resumeHoldFor > 0.6) {
        this.resumeHold = false;
        this.errS = target - this.renderT;
      }
    } else {
      const err = target - this.renderT;
      const aerr = Math.abs(err);
      if (aerr > Math.max(3, 2 * this.peakR)) {
        // hopelessly off (tab was hidden, huge stall): jump
        this.renderT = target;
        this.errS = 0;
        this.stats.snaps++;
      } else if (rate === 0) {
        // paused: glide onto the held frame (and onto each stepped tick)
        this.renderT += err * (1 - Math.exp(-dt / 0.12));
        this.errS = 0;
      } else if (aerr > Math.max(0.25, 0.3 * R) || (this.resyncing && aerr > 0.04 * R)) {
        // drifted (sim-speed change, long stall): re-sync smoothly over ~0.3 s; when ahead, slow/hold
        // rather than run backwards
        this.errS = err;
        this.resyncing = true;
        this.renderT += Math.max(0, dt * rate + err * (1 - Math.exp(-dt / 0.3)));
        this.stats.resyncs++;
      } else {
        this.resyncing = false;
        // steady state: smooth the error (arrival jitter makes `target` saw-tooth), ignore a small
        // dead band, and steer gently; never run backwards
        this.errS += (err - this.errS) * (1 - Math.exp(-dt / 0.35));
        const band = 0.015 * R;
        const e = this.errS > band ? this.errS - band : this.errS < -band ? this.errS + band : 0;
        this.renderT += Math.max(0, dt * rate + e * (1 - Math.exp(-dt / 0.9)));
      }
    }
    // slowly-decaying peak rate, so a speed drop (8× → 1×) still re-syncs smoothly instead of jumping
    this.peakR = Math.max(R, this.peakR * Math.exp(-dt / 3));

    // keep inside the buffer: extrapolate at most ~0.15 s of wall time past the newest frame, then hold
    const oldest = this.at(0).t;
    const maxT = L.t + 0.15 * R;
    if (this.renderT > maxT) {
      this.renderT = maxT;
      this.stats.holds++;
    }
    if (this.renderT < oldest) this.renderT = oldest;

    this.sample();
    this.stats.buffered = this.count;
    this.stats.lead = L.t - this.renderT;
    return true;
  }

  private sample(): void {
    const n = this.count;
    const T = this.renderT;
    let i = n - 1;
    while (i >= 0 && this.at(i).t > T) i--;
    if (i < 0) {
      this.a = this.b = this.at(0);
      this.alpha = 0;
    } else if (i === n - 1) {
      const b = this.at(n - 1);
      const a = n > 1 ? this.at(n - 2) : b;
      this.a = a;
      this.b = b;
      this.alpha = a === b || b.t - a.t < EPS ? 1 : (T - a.t) / (b.t - a.t);
    } else {
      const a = this.at(i);
      const b = this.at(i + 1);
      this.a = a;
      this.b = b;
      this.alpha = (T - a.t) / (b.t - a.t);
    }
    this.stats.extrapolating = this.alpha > 1.0001;
    this.shown = this.alpha >= 0.5 ? this.b : this.a;
  }
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** shortest-arc angle interpolation (t may exceed 1 for short extrapolation) */
export function lerpAngle(a: number, b: number, t: number): number {
  let d = b - a;
  if (d > Math.PI || d < -Math.PI) d = Math.atan2(Math.sin(d), Math.cos(d));
  return a + d * t;
}

export interface Pose {
  x: number;
  y: number;
  h: number;
  /** rendered height (bridges); absent = ground */
  z?: number;
}

/** interpolate a pose; snaps when the jump is implausible (teleport / wrap) */
export function lerpPose(px: number, py: number, ph: number, cx: number, cy: number, ch: number, t: number, out: Pose, pz = 0, cz = 0): Pose {
  if (t === 1 || Math.abs(cx - px) > 40 || Math.abs(cy - py) > 40) {
    out.x = cx;
    out.y = cy;
    out.h = ch;
    out.z = cz;
    return out;
  }
  out.x = px + (cx - px) * t;
  out.y = py + (cy - py) * t;
  out.h = lerpAngle(ph, ch, t);
  out.z = pz + (cz - pz) * t;
  return out;
}
