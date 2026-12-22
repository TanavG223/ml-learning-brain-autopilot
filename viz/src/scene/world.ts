import * as THREE from 'three';
import { isSoftware, pixelRatio } from '../power';
import type { AgentRec, Frame, Pose, Timeline } from '../frames';
import { F_CRASHED, K_PED, lerpPose } from '../frames';
import type { AgentId, MapData, StateMsg } from '../types';
import { blinkerOf } from '../types';
import { AgentLayer } from './agents';
import { CameraRig } from './camera';
import { CamSystem } from './camsys';
import { CoverageLayer } from './coverage';
import { L_MAIN } from './layers';
import { EgoCar } from './ego';
import { CrashFx } from './fx';
import { buildMap } from './map';
import type { BuiltMap } from './map';
import { OverlayLayer } from './overlays';
import { lightOf } from './biome';
import type { Light } from './biome';
import { PALETTE } from './palette';
import { SignalLayer } from './signals';
import { SkyDome } from './sky';
import { setMaxAnisotropy } from './textures';
import { WeatherFx } from './weather';
import { cullTiles, tileGroup } from './tile';
import type { Tile } from './tile';

export interface EgoView extends Pose {
  v: number;
}

/** 'dusk' = the live app's look; 'day' = clear daylight for the inspector (the dusk look hides defects) */
export type Look = 'dusk' | 'day';

/** Owns the Three.js renderer, scene graph and per-frame update. */
export class World {
  readonly renderer: THREE.WebGLRenderer;
  /** no graphics chip: WebGL runs on the CPU */
  readonly software: boolean;
  readonly scene = new THREE.Scene();
  readonly rig: CameraRig;
  readonly agents = new AgentLayer();
  readonly overlays = new OverlayLayer();
  readonly ego = new EgoCar();
  readonly signals = new SignalLayer();
  readonly crash = new CrashFx();
  readonly coverage = new CoverageLayer();
  readonly sky = new SkyDome();
  readonly weather = new WeatherFx();
  readonly cams: CamSystem;
  showLabels = true;
  /** CSS size of the canvas */
  cssW = 1;
  cssH = 1;
  /** interpolated ego pose at the timeline's render time (object is reused) */
  egoPose: EgoView | null = null;
  /** called when a collision marker is spawned (map coords) */
  onCrash: (x: number, y: number) => void = () => {};
  private egoView: EgoView = { x: 0, y: 0, h: 0, v: 0 };
  private built: BuiltMap | null = null;
  private tiles: Tile[] = [];
  private map: MapData | null = null;
  private fog: THREE.Fog;
  private tmp: Pose = { x: 0, y: 0, h: 0 };
  private lastShownSeq = -1;
  private lastEpoch = -1;
  private crashed = new Map<AgentId, number>();
  private crashStamp = 0;
  private pendingCollisions: number[] = [];
  private lastPulseAt = -100;
  private manual = false;
  private look: Look = 'dusk';
  private hemi: THREE.HemisphereLight;
  private key: THREE.DirectionalLight;
  private fill: THREE.DirectionalLight;

  constructor(private host: HTMLElement) {
    // stencil: sidewalk tops are masked by the road surfaces (see map.ts)
    this.renderer = new THREE.WebGLRenderer({ antialias: true, stencil: true, powerPreference: 'high-performance' });
    setMaxAnisotropy(this.renderer.capabilities.getMaxAnisotropy());
    this.software = isSoftware(this.renderer);
    this.renderer.setPixelRatio(pixelRatio(this.software));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.domElement.id = 'scene-canvas';
    host.appendChild(this.renderer.domElement);

    this.scene.background = new THREE.Color(PALETTE.background);
    this.fog = new THREE.Fog(PALETTE.horizon, 140, 700);
    this.scene.fog = this.fog;
    // soft dusk lighting: sky/ground hemisphere, a high cool key and a warm low fill
    this.hemi = new THREE.HemisphereLight(0xaebfe6, 0x1c2218, 1.35);
    this.scene.add(this.hemi);
    const key = (this.key = new THREE.DirectionalLight(0xdfe6ff, 1.35));
    key.position.set(-60, 140, 80);
    this.scene.add(key);
    const fill = (this.fill = new THREE.DirectionalLight(0xffc89a, 0.35));
    fill.position.set(120, 25, -60);
    this.scene.add(fill);
    this.scene.add(this.sky.mesh);
    this.scene.add(this.weather.group);

    this.rig = new CameraRig(this.renderer.domElement);
    this.rig.camera.layers.enable(L_MAIN);
    this.scene.add(this.signals.group, this.overlays.group, this.agents.group, this.ego.group, this.crash.group, this.coverage.group);
    this.cams = new CamSystem(this.renderer, this.scene, this.fog);
    if (this.software) this.cams.stripHz = 1;
    this.cams.fogOverride = () => this.weather.fogFor(0, true);
    this.cams.hideDuringCams(this.overlays.group, this.ego.group, this.crash.group, this.coverage.group);

    const ro = new ResizeObserver(() => this.resize());
    ro.observe(host);
    this.resize();
  }

  /**
   * Switch the whole scene to clear daylight (sun, blue sky, light haze, unlit windows). Used by the
   * true-render inspector, which builds the same scene as the live app but must show every defect.
   */
  setLook(look: Look): void {
    this.look = look;
    if (look !== 'day') return;
    const horizon = 0xbfd3e6;
    (this.scene.background as THREE.Color).set(horizon);
    this.fog.color.set(horizon);
    this.fog.near = 400;
    this.fog.far = 3200;
    this.hemi.color.set(0xe4edff);
    this.hemi.groundColor.set(0x77715f);
    this.hemi.intensity = 2.1;
    this.key.color.set(0xfff3dc);
    this.key.intensity = 2.7;
    this.fill.color.set(0xc4d6ff);
    this.fill.intensity = 0.6;
    const u = (this.sky.mesh.material as THREE.ShaderMaterial).uniforms;
    u.uZenith.value.set(0x3d74c4);
    u.uHorizon.value.set(horizon);
    u.uGlow.value.set(0x000000);
    this.weather.group.visible = false;
    this.applyLookToMap();
  }

  /** the light of the map's time of day (maps without one: the app's dusk) */
  private setLight(l: Light): void {
    this.fog.color.set(l.horizon);
    this.hemi.color.set(l.sky);
    this.hemi.groundColor.set(l.bounce);
    this.hemi.intensity = l.hemi;
    this.key.color.set(l.key);
    this.key.intensity = l.keyI;
    this.fill.color.set(l.fill);
    this.fill.intensity = l.fillI;
    const u = (this.sky.mesh.material as THREE.ShaderMaterial).uniforms;
    u.uZenith.value.set(l.zenith);
    u.uHorizon.value.set(l.horizon);
    u.uGlow.value.set(l.glow);
    this.weather.setBase(l.horizon, l.horizon === PALETTE.horizon ? PALETTE.background : l.horizon);
    this.built?.group.traverse((o) => {
      const m = (o as THREE.Mesh).material as (THREE.Material & { emissiveIntensity?: number; opacity: number }) | undefined;
      if (!m) return;
      if (o.name.startsWith('buildings')) m.emissiveIntensity = l.windows;
      if (o.name.startsWith('streetlight-pools')) m.opacity = l.pools;
    });
  }

  /** daylight: windows are not lit and streetlight pools are barely there */
  private applyLookToMap(): void {
    if (this.look !== 'day' || !this.built) return;
    this.built.group.traverse((o) => {
      const m = (o as THREE.Mesh).material as (THREE.Material & { emissiveIntensity?: number; opacity: number }) | undefined;
      if (!m) return;
      if (o.name.startsWith('buildings')) m.emissiveIntensity = 0.04;
      if (o.name.startsWith('streetlight-pools')) m.opacity = 0.12;
    });
  }

  resize(): void {
    const w = this.host.clientWidth;
    const h = this.host.clientHeight;
    this.cssW = Math.max(1, w);
    this.cssH = Math.max(1, h);
    this.renderer.setSize(w, h, false);
    this.rig.resize(w, h);
  }

  setMap(map: MapData): void {
    if (this.built) {
      this.scene.remove(this.built.group);
      this.built.dispose();
    }
    this.map = map;
    this.built = buildMap(map);
    if (this.look === 'dusk') this.setLight(lightOf(map.env));
    const [mx0, my0, mx1, my1] = map.bounds;
    this.tiles = [];
    if (Math.max(mx1 - mx0, my1 - my0) > 2000) {
      // whole-city map: tile the static layers so only what is within sight gets drawn
      const t0 = performance.now();
      const r = tileGroup(this.built.group, 220);
      this.tiles = r.tiles;
      console.info(`[map] tiled ${r.before} layers into ${r.after} pieces in ${Math.round(performance.now() - t0)} ms`);
    }
    this.scene.add(this.built.group);
    this.applyLookToMap();
    this.signals.build(map, this.built.sidewalks);
    this.agents.groundAt = this.built.groundAt;
    this.cams.setRig(map.cameras);
    this.coverage.build(this.cams.specs);
    this.agents.clear();
    this.overlays.clear();
    this.resetTransient();
    this.ego.hide();
    this.egoPose = null;
    this.rig.overview(map.bounds);
  }

  private resetTransient(): void {
    this.crash.clear();
    this.crashed.clear();
    this.pendingCollisions.length = 0;
    this.lastShownSeq = -1;
  }

  /** a `collision` event arrived; mark it when playback reaches sim time `t` */
  noteCollision(t: number): void {
    this.pendingCollisions.push(Number.isFinite(t) ? t : -Infinity);
  }

  /** re-apply the plan overlay of the displayed frame (candidate/prediction toggles) */
  refreshPlan(tl: Timeline): void {
    const f = tl.shown;
    if (f) this.overlays.setPlan(f.state.plan, f.state.ego?.mode === 'manual', Number(f.state.ego?.z) || 0);
  }

  /**
   * Per animation frame: advance the shared timeline, then draw ego, agents, camera and overlays at the
   * same interpolated sim time. Returns true when the displayed frame changed (≈ server rate).
   */
  frame(dt: number, nowMs: number, tl: Timeline): boolean {
    const nowS = nowMs / 1000;
    const changed = this.step(dt, nowMs, tl);
    this.crash.tick(nowS);
    this.overlays.tick(nowS);
    // keep the far map visible when zoomed out
    const vd = this.rig.viewDistance();
    this.fog.near = Math.max(140, vd * 1.2);
    this.fog.far = Math.max(700, vd * 5);
    const wf = this.weather.fogFor(vd, false);
    if (wf) {
      this.fog.near = Math.min(this.fog.near, wf[0]);
      this.fog.far = Math.min(this.fog.far, wf[1]);
    }
    this.weather.tick(dt, this.egoPose, this.scene, this.fog);
    if (this.tiles.length) {
      const cp = this.rig.camera.position;
      cullTiles(this.tiles, cp.x, cp.z, Math.max(this.fog.far, 700) + 40);
    }
    const W = this.cssW;
    const H = this.cssH;
    this.cams.renderTargets(this.egoPose, nowMs, W, H);
    if (!this.cams.drawMain(W, H)) this.renderer.render(this.scene, this.rig.camera);
    this.cams.drawStrip(W, H);
    return changed;
  }

  /**
   * Inspector: show one state message as a frozen frame (ego, agents, plan, route, signals), without the
   * render loop. Nothing is drawn here; the caller renders its own views.
   */
  freeze(state: StateMsg, tl: Timeline): void {
    const now = performance.now();
    tl.push({ ...state, paused: true }, now);
    this.step(0.016, now, tl);
    this.overlays.tick(now / 1000);
  }

  /** build statistics of the current map (inspector / diagnostics) */
  mapStats(): BuiltMap['stats'] | null {
    return this.built?.stats ?? null;
  }

  /** advance the shared timeline and place ego, agents, camera rig and overlays at the interpolated sim time */
  private step(dt: number, nowMs: number, tl: Timeline): boolean {
    const nowS = nowMs / 1000;
    let changed = false;
    if (this.map && tl.advance(dt, nowMs) && tl.a && tl.b && tl.shown) {
      if (tl.epoch !== this.lastEpoch) {
        this.lastEpoch = tl.epoch;
        this.resetTransient();
      }
      const a = tl.a;
      const b = tl.b;
      const shown = tl.shown;
      const alpha = a === b ? 1 : tl.alpha;
      const ea = a.state.ego;
      const eb = b.state.ego;
      if (eb && Number.isFinite(eb.x) && Number.isFinite(eb.y)) {
        const zb = Number(eb.z) || 0;
        const p = ea && a !== b ? lerpPose(ea.x, ea.y, ea.h, eb.x, eb.y, eb.h, alpha, this.tmp, Number(ea.z) || 0, zb) : lerpPose(eb.x, eb.y, eb.h, eb.x, eb.y, eb.h, 1, this.tmp, zb, zb);
        const v = ea && a !== b ? ea.v + (eb.v - ea.v) * Math.min(alpha, 1) : eb.v;
        const ev = this.egoView;
        ev.x = p.x;
        ev.y = p.y;
        ev.h = p.h;
        ev.z = p.z ?? 0;
        ev.v = Number.isFinite(v) ? v : 0;
        this.egoPose = ev;
        const se = shown.state.ego ?? eb;
        this.ego.update(p.x, p.y, p.h, eb.l, eb.w, se.a < -1, blinkerOf(se), nowMs, p.z ?? 0);
        this.rig.update(dt, ev);
        this.coverage.update(ev);
      }
      this.agents.update(tl, this.showLabels, nowS);

      if (shown.seq !== this.lastShownSeq) {
        this.lastShownSeq = shown.seq;
        changed = true;
        const s = shown.state;
        this.manual = s.ego?.mode === 'manual';
        this.signals.update(s.signals);
        this.overlays.setPlan(s.plan, this.manual, Number(s.ego?.z) || 0);
        this.overlays.setRoute(s.route);
        this.weather.set(s.weather);
        this.detectCrashes(shown, nowS);
      }
      while (this.pendingCollisions.length && this.pendingCollisions[0] <= tl.renderT + 1e-6) {
        this.pendingCollisions.shift();
        if (nowS - this.lastPulseAt > 0.8) this.pulseNearEgo(shown, nowS);
      }
    }
    return changed;
  }

  private detectCrashes(f: Frame, nowS: number): void {
    const stamp = ++this.crashStamp;
    for (let i = 0; i < f.list.length; i++) {
      const r = f.list[i];
      if ((r.flags & F_CRASHED) === 0) continue;
      if (!this.crashed.has(r.key)) this.spawnAt(r, nowS);
      this.crashed.set(r.key, stamp);
    }
    if (this.crashed.size) for (const [k, s] of this.crashed) if (s !== stamp) this.crashed.delete(k);
  }

  /** marker at the contact point between the ego and `r` (or at `r` when the ego is far away) */
  private spawnAt(r: AgentRec | null, nowS: number): void {
    const e = this.egoPose;
    let x: number;
    let y: number;
    if (r && e && Math.hypot(r.x - e.x, r.y - e.y) < 14) {
      const he = 2.35;
      const hr = r.kind === K_PED ? 0.3 : Math.max(0.5, (r.l || 4.5) / 2);
      const t = he / (he + hr);
      x = e.x + (r.x - e.x) * t;
      y = e.y + (r.y - e.y) * t;
    } else if (r) {
      x = r.x;
      y = r.y;
    } else if (e) {
      x = e.x + Math.cos(e.h) * 2.4;
      y = e.y + Math.sin(e.h) * 2.4;
    } else return;
    this.crash.spawn(x, y, nowS, r ? r.z : (e?.z ?? 0));
    this.lastPulseAt = nowS;
    this.onCrash(x, y);
  }

  /** collision event without a crashed flag: mark the nearest agent to the ego */
  private pulseNearEgo(f: Frame, nowS: number): void {
    const e = this.egoPose;
    let best: AgentRec | null = null;
    if (e) {
      let bd = 9;
      for (let i = 0; i < f.list.length; i++) {
        const r = f.list[i];
        const d = Math.hypot(r.x - e.x, r.y - e.y);
        if (d < bd) {
          bd = d;
          best = r;
        }
      }
    }
    this.spawnAt(best, nowS);
  }
}
