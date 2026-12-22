import * as THREE from 'three';
import type { Plan, Route, XY } from '../types';
import { PALETTE } from './palette';

export interface RibbonSpec {
  pts: XY[];
  width: number;
  color: THREE.Color;
  alpha: number;
}

const VERT = /* glsl */ `
attribute vec4 aColor;
attribute vec2 aUv;
varying vec4 vColor;
varying vec2 vUv;
#include <fog_pars_vertex>
void main() {
  vColor = aColor;
  vUv = aUv;
  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}`;

const FRAG = /* glsl */ `
uniform float uSoft;
uniform float uFadeStart;
uniform float uCore;
uniform float uTime;
uniform float uFlow;
varying vec4 vColor;
varying vec2 vUv;
#include <fog_pars_fragment>
void main() {
  float ax = abs(vUv.x);
  float edge = 1.0 - smoothstep(1.0 - uSoft, 1.0, ax);
  float fade = 1.0 - smoothstep(uFadeStart, 1.0, vUv.y);
  float core = (1.0 - smoothstep(0.0, 0.5, ax)) * uCore;
  float flow = 1.0 + uFlow * 0.25 * sin(vUv.y * 40.0 - uTime * 6.0);
  float a = vColor.a * edge * fade * flow;
  gl_FragColor = vec4(vColor.rgb + core, clamp(a + core * 0.25 * edge * fade, 0.0, 1.0));
  #include <fog_fragment>
}`;

/** One draw call for many soft-edged flat ribbons. Rebuilt whenever its specs change. */
export class RibbonBatch {
  readonly mesh: THREE.Mesh;
  readonly material: THREE.ShaderMaterial;
  private geo = new THREE.BufferGeometry();
  private cap = 0;
  private pos!: Float32Array;
  private col!: Float32Array;
  private uv!: Float32Array;
  private idx!: Uint32Array;

  constructor(
    name: string,
    private y: number,
    opts: { soft?: number; fadeStart?: number; core?: number; flow?: number; additive?: boolean; order?: number } = {},
  ) {
    this.material = new THREE.ShaderMaterial({
      vertexShader: VERT,
      fragmentShader: FRAG,
      uniforms: {
        ...THREE.UniformsLib.fog,
        uSoft: { value: opts.soft ?? 0.5 },
        uFadeStart: { value: opts.fadeStart ?? 2.0 },
        uCore: { value: opts.core ?? 0 },
        uTime: { value: 0 },
        uFlow: { value: opts.flow ?? 0 },
      },
      transparent: true,
      depthWrite: false,
      fog: true,
      blending: opts.additive ? THREE.AdditiveBlending : THREE.NormalBlending,
      polygonOffset: true,
      polygonOffsetFactor: -6,
      polygonOffsetUnits: -12,
    });
    this.mesh = new THREE.Mesh(this.geo, this.material);
    this.mesh.name = name;
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = opts.order ?? 4;
    this.ensure(256);
  }

  private ensure(nVerts: number): void {
    if (nVerts <= this.cap) return;
    let cap = Math.max(256, this.cap);
    while (cap < nVerts) cap *= 2;
    this.cap = cap;
    const grow = <T extends Float32Array | Uint32Array>(old: T | undefined, n: number, mk: (n: number) => T): T => {
      const a = mk(n);
      if (old) a.set(old.subarray(0, Math.min(old.length, n)));
      return a;
    };
    this.pos = grow(this.pos, cap * 3, (n) => new Float32Array(n));
    this.col = grow(this.col, cap * 4, (n) => new Float32Array(n));
    this.uv = grow(this.uv, cap * 2, (n) => new Float32Array(n));
    this.idx = grow(this.idx, cap * 3, (n) => new Uint32Array(n));
    this.geo.dispose();
    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('aColor', new THREE.BufferAttribute(this.col, 4).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('aUv', new THREE.BufferAttribute(this.uv, 2).setUsage(THREE.DynamicDrawUsage));
    this.geo.setIndex(new THREE.BufferAttribute(this.idx, 1).setUsage(THREE.DynamicDrawUsage));
    this.mesh.geometry = this.geo;
  }

  // scratch (reused): cleaned points of the ribbon being added
  private sx = new Float64Array(256);
  private sy = new Float64Array(256);
  private sz = new Float64Array(256);
  /** height for points without their own (plan overlays ride at the ego's deck height) */
  lift = 0;
  private nv = 0;
  private ni = 0;

  /** start a rebuild; follow with add() calls and end(). Allocation-free once warmed up. */
  begin(): void {
    this.nv = 0;
    this.ni = 0;
  }

  /** append one ribbon (non-finite and near-duplicate points are skipped) */
  add(pts: readonly XY[] | null | undefined, width: number, color: THREE.Color, alpha: number): void {
    if (!pts || pts.length < 2) return;
    if (this.sx.length < pts.length) {
      this.sx = new Float64Array(pts.length * 2);
      this.sy = new Float64Array(pts.length * 2);
      this.sz = new Float64Array(pts.length * 2);
    }
    const sx = this.sx;
    const sy = this.sy;
    const sz = this.sz;
    let m = 0;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (!p) continue;
      const x = p[0];
      const y = p[1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (m > 0 && Math.abs(sx[m - 1] - x) <= 0.05 && Math.abs(sy[m - 1] - y) <= 0.05) continue;
      sx[m] = x;
      sy[m] = y;
      sz[m] = p[2] ?? this.lift;
      m++;
    }
    if (m < 2) return;
    this.ensure(this.nv + m * 2);
    let total = 0;
    for (let i = 1; i < m; i++) total += Math.hypot(sx[i] - sx[i - 1], sy[i] - sy[i - 1]);
    const hw = width / 2;
    const pos = this.pos;
    const col = this.col;
    const uv = this.uv;
    const idx = this.idx;
    let v = this.nv;
    let ii = this.ni;
    let acc = 0;
    for (let i = 0; i < m; i++) {
      if (i > 0) acc += Math.hypot(sx[i] - sx[i - 1], sy[i] - sy[i - 1]);
      const t = total > 0 ? acc / total : 0;
      const a = Math.max(0, i - 1);
      const b = Math.min(m - 1, i + 1);
      const dx = sx[b] - sx[a];
      const dy = sy[b] - sy[a];
      const L = Math.hypot(dx, dy) || 1;
      const nx = -dy / L;
      const ny = dx / L;
      for (let k = 0; k < 2; k++) {
        const side = k === 0 ? 1 : -1;
        pos[v * 3] = sx[i] + nx * hw * side;
        pos[v * 3 + 1] = this.y + sz[i];
        pos[v * 3 + 2] = -(sy[i] + ny * hw * side);
        col[v * 4] = color.r;
        col[v * 4 + 1] = color.g;
        col[v * 4 + 2] = color.b;
        col[v * 4 + 3] = alpha;
        uv[v * 2] = side;
        uv[v * 2 + 1] = t;
        v++;
      }
      if (i > 0) {
        const q = v - 4;
        // (q: L_prev, q+1: R_prev, q+2: L, q+3: R); CCW from above
        idx[ii++] = q;
        idx[ii++] = q + 1;
        idx[ii++] = q + 3;
        idx[ii++] = q;
        idx[ii++] = q + 3;
        idx[ii++] = q + 2;
      }
    }
    this.nv = v;
    this.ni = ii;
  }

  /** upload what was added since begin() */
  end(): void {
    const v = this.nv;
    const ii = this.ni;
    const g = this.geo;
    for (let k = 0; k < 3; k++) {
      const attr = g.getAttribute(k === 0 ? 'position' : k === 1 ? 'aColor' : 'aUv') as THREE.BufferAttribute;
      attr.clearUpdateRanges();
      attr.addUpdateRange(0, v * attr.itemSize);
      attr.needsUpdate = true;
    }
    const index = g.getIndex()!;
    index.clearUpdateRanges();
    index.addUpdateRange(0, ii);
    index.needsUpdate = true;
    g.setDrawRange(0, ii);
    this.mesh.visible = ii > 0;
  }

  set(specs: readonly RibbonSpec[]): void {
    this.begin();
    for (const s of specs) this.add(s.pts, s.width, s.color, s.alpha);
    this.end();
  }

  dispose(): void {
    this.geo.dispose();
    this.material.dispose();
  }
}

/** Plan path, candidate trajectories, predictions, and the route polyline. */
export class OverlayLayer {
  readonly group = new THREE.Group();
  showCandidates = true;
  showPredictions = true;
  private route = new RibbonBatch('route', 0.035, { soft: 0.6, fadeStart: 2, order: 4 });
  private preds = new RibbonBatch('predictions', 0.05, { soft: 0.6, fadeStart: 0.35, order: 5 });
  private cands = new RibbonBatch('candidates', 0.055, { soft: 0.5, fadeStart: 0.6, order: 6 });
  private pathGlow = new RibbonBatch('path-glow', 0.06, { soft: 0.9, fadeStart: 0.55, additive: true, order: 7 });
  private pathCore = new RibbonBatch('path-core', 0.065, { soft: 0.6, fadeStart: 0.55, core: 0.35, flow: 1, additive: true, order: 8 });
  private cOk = new THREE.Color(PALETTE.ok);
  private cBad = new THREE.Color(PALETTE.bad);
  private cPred = new THREE.Color(0xc8d4ea);
  private cRisk = new THREE.Color(0xff5040);
  private cPath = new THREE.Color(PALETTE.path);
  private cRoute = new THREE.Color(PALETTE.route);
  private cManual = new THREE.Color(0x8a94a6);
  private routeN = -1;
  private routeKey = new Float64Array(0);

  constructor() {
    this.group.name = 'overlays';
    this.group.add(this.route.mesh, this.preds.mesh, this.cands.mesh, this.pathGlow.mesh, this.pathCore.mesh);
  }

  setPlan(plan: Plan | null | undefined, manual: boolean, egoZ = 0): void {
    for (const b of [this.pathGlow, this.pathCore, this.cands, this.preds]) b.lift = egoZ;
    const path = plan?.path;
    const pathColor = manual ? this.cManual : this.cPath;
    this.pathGlow.begin();
    this.pathGlow.add(path, 3.0, pathColor, 0.45);
    this.pathGlow.end();
    this.pathCore.begin();
    this.pathCore.add(path, 1.5, pathColor, 0.75);
    this.pathCore.end();

    this.cands.begin();
    const cands = this.showCandidates ? plan?.candidates : undefined;
    if (cands) for (const c of cands) this.cands.add(c.pts, 0.22, c.ok ? this.cOk : this.cBad, c.ok ? 0.8 : 0.7);
    this.cands.end();
    this.preds.begin();
    const preds = this.showPredictions ? plan?.predictions : undefined;
    if (preds) for (const p of preds) this.preds.add(p.pts, p.risk ? 0.7 : 0.5, p.risk ? this.cRisk : this.cPred, p.risk ? 0.65 : 0.22);
    this.preds.end();
  }

  /** the route rarely changes between states: rebuild only when its points differ */
  setRoute(route: Route | null | undefined): void {
    const pts = route?.pts;
    const n = pts?.length ?? 0;
    let same = n === this.routeN;
    if (same && pts) {
      const k = this.routeKey;
      for (let i = 0; i < n; i++) {
        const p = pts[i];
        if (!p || p[0] !== k[i * 2] || p[1] !== k[i * 2 + 1]) {
          same = false;
          break;
        }
      }
    }
    if (same) return;
    this.routeN = n;
    if (this.routeKey.length < n * 2) this.routeKey = new Float64Array(n * 4);
    for (let i = 0; i < n; i++) {
      const p = pts![i];
      this.routeKey[i * 2] = p ? p[0] : NaN;
      this.routeKey[i * 2 + 1] = p ? p[1] : NaN;
    }
    const z = route?.z;
    const pts3 = pts && z && z.length === pts.length ? pts.map((p, i) => [p[0], p[1], z[i]] as XY) : pts;
    this.route.begin();
    this.route.add(pts3, 1.1, this.cRoute, 0.22);
    this.route.end();
  }

  tick(timeS: number): void {
    this.pathCore.material.uniforms.uTime.value = timeS;
  }

  clear(): void {
    for (const b of [this.route, this.preds, this.cands, this.pathGlow, this.pathCore]) b.set([]);
    this.routeN = -1;
  }

  dispose(): void {
    for (const b of [this.route, this.preds, this.cands, this.pathGlow, this.pathCore]) b.dispose();
  }
}
