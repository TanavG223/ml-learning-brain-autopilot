import * as THREE from 'three';
import type { CameraDef } from '../types';
import { CamView, Compositor, camSpecs } from './cams';
import type { CamSpec, EgoPose } from './cams';

/** a tile rectangle in CSS px relative to the canvas' top-left corner */
export interface TileRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** strip views render at this fraction of their on-screen CSS size (not device pixels) */
const STRIP_SCALE = 1;
/** the main view in camera mode renders at up to this many device pixels per CSS pixel */
const MAIN_DPR = 1.5;
const TILE_RADIUS = 8;

/**
 * The ego's camera views: a strip of small picture-in-picture views (refreshed round-robin at ≤ stripHz each,
 * one view per animation frame, at reduced resolution) and, optionally, one camera as the main view
 * (every frame, near full resolution).
 */
export class CamSystem {
  specs: CamSpec[] = [];
  readonly views = new Map<string, CamView>();
  /** max per-view refresh of the strip (each refresh draws the whole scene again); one view per frame */
  stripHz = 10;
  /** strip on/off */
  stripOn = true;
  /** tile rectangles by camera name (set by the UI on layout changes) */
  readonly rects = new Map<string, TileRect>();
  /** called right after a view rendered (so its 2D boxes match the image) */
  onRendered: (view: CamView, main: boolean) => void = () => {};
  main: CamView | null = null;
  /** diagnostics */
  stats = { stripRenders: 0, mainRenders: 0 };
  private comp = new Compositor();
  private hideList: THREE.Object3D[] = [];
  private hidePrev: boolean[] = [];
  private rr = 0;

  constructor(
    private renderer: THREE.WebGLRenderer,
    private scene: THREE.Scene,
    private fog: THREE.Fog,
  ) {}

  /** objects hidden while rendering camera images (overlays, ego model, FX, coverage) */
  hideDuringCams(...objs: THREE.Object3D[]): void {
    this.hideList.push(...objs);
    this.hidePrev.push(...objs.map(() => true));
  }

  setRig(defs: CameraDef[] | null | undefined): void {
    const specs = camSpecs(defs);
    const key = (s: CamSpec[]) => s.map((c) => `${c.name}:${c.x}:${c.y}:${c.yaw}:${c.hfov}`).join('|');
    if (key(specs) === key(this.specs)) return;
    const mainName = this.main?.spec.name ?? null;
    this.disposeViews();
    this.specs = specs;
    for (const s of specs) this.views.set(s.name, new CamView(s, 4));
    if (mainName) this.setMain(mainName);
  }

  spec(name: string): CamSpec | undefined {
    return this.specs.find((s) => s.name === name);
  }

  /** make camera `name` the main view (null = back to the 3D rig) */
  setMain(name: string | null): void {
    if (this.main) {
      this.main.dispose();
      this.main = null;
    }
    const s = name ? this.spec(name) : undefined;
    if (s) this.main = new CamView(s, 0);
  }

  get mainName(): string | null {
    return this.main?.spec.name ?? null;
  }

  private begin(): void {
    for (let i = 0; i < this.hideList.length; i++) {
      this.hidePrev[i] = this.hideList[i].visible;
      this.hideList[i].visible = false;
    }
    this.fogNear = this.fog.near;
    this.fogFar = this.fog.far;
    const o = this.fogOverride?.();
    this.fog.near = o ? o[0] : 140;
    this.fog.far = o ? o[1] : 650;
  }

  private end(): void {
    for (let i = 0; i < this.hideList.length; i++) this.hideList[i].visible = this.hidePrev[i];
    this.fog.near = this.fogNear;
    this.fog.far = this.fogFar;
  }

  /** weather: real visibility for the ego camera views */
  fogOverride: (() => [number, number] | null) | null = null;
  private fogNear = 0;
  private fogFar = 0;

  /**
   * Render camera images into their targets: the main camera view (every frame) and at most one stale strip
   * view. Call before drawing the main canvas.
   */
  renderTargets(ego: EgoPose | null, nowMs: number, canvasW: number, canvasH: number): void {
    if (!ego) return;
    const main = this.main;
    const strip = this.stripOn && this.views.size > 0;
    if (!main && !strip) return;
    this.begin();
    if (main) {
      const dpr = Math.min(window.devicePixelRatio || 1, MAIN_DPR);
      main.setSize(canvasW * dpr, canvasH * dpr);
      main.place(ego);
      main.render(this.renderer, this.scene);
      main.renderedAt = nowMs;
      this.stats.mainRenders++;
    }
    if (strip) {
      // the most overdue view, if any is due (round-robin start so ties rotate)
      const minGap = 1000 / this.stripHz;
      let best: CamView | null = null;
      let bestAge = minGap - 0.5;
      const n = this.specs.length;
      for (let k = 0; k < n; k++) {
        const v = this.views.get(this.specs[(this.rr + k) % n].name)!;
        const r = this.rects.get(v.spec.name);
        if (!r || r.w < 8) continue;
        const age = nowMs - v.renderedAt;
        if (age > bestAge) {
          bestAge = age;
          best = v;
        }
      }
      if (best) {
        this.rr = (this.specs.indexOf(best.spec) + 1) % n;
        const r = this.rects.get(best.spec.name)!;
        best.setSize(r.w * STRIP_SCALE, r.h * STRIP_SCALE);
        best.place(ego);
        best.render(this.renderer, this.scene);
        best.renderedAt = nowMs;
        this.stats.stripRenders++;
      }
    }
    this.end();
    if (main) this.onRendered(main, true);
    if (strip) for (const v of this.views.values()) if (v.renderedAt === nowMs) this.onRendered(v, false);
  }

  /** draw the main camera view over the whole canvas (instead of the 3D rig) */
  drawMain(canvasW: number, canvasH: number): boolean {
    if (!this.main || this.main.renderedAt < 0) return false;
    const r = this.renderer;
    r.setClearColor(0x000000, 1);
    r.clear();
    this.comp.draw(r, this.main, 0, 0, canvasW, canvasH, 0);
    r.setScissorTest(false);
    r.setViewport(0, 0, canvasW, canvasH);
    return true;
  }

  /** composite the strip tiles over the main canvas (after the main render) */
  drawStrip(canvasW: number, canvasH: number): void {
    if (!this.stripOn) return;
    const r = this.renderer;
    const auto = r.autoClear;
    r.autoClear = false;
    let any = false;
    for (const v of this.views.values()) {
      const t = this.rects.get(v.spec.name);
      if (!t || t.w < 8 || v.renderedAt < 0) continue;
      this.comp.draw(r, v, t.x, canvasH - t.y - t.h, t.w, t.h, TILE_RADIUS);
      any = true;
    }
    r.autoClear = auto;
    if (any) {
      r.setScissorTest(false);
      r.setViewport(0, 0, canvasW, canvasH);
    }
  }

  private disposeViews(): void {
    for (const v of this.views.values()) v.dispose();
    this.views.clear();
  }

  dispose(): void {
    this.disposeViews();
    this.main?.dispose();
    this.comp.dispose();
  }
}
