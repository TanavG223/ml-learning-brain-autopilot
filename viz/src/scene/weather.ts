import * as THREE from 'three';
import type { WeatherState } from '../types';
import { PALETTE } from './palette';

const RAIN_N = 5000;
const SNOW_N = 3500;
const BOX = 110; // particle box around the ego (m)
const TOP = 34;

/**
 * What the weather looks like: rain streaks / snowflakes around the car, a fog colour + distance driven by the
 * true visibility, a darker wet sky, and the local patches (puddles, ice, fog banks) on the road.
 * Purely visual — the brain never reads any of this; it only gets its own camera cues.
 */
export class WeatherFx {
  readonly group = new THREE.Group();
  private rain: THREE.LineSegments;
  private rainPos: Float32Array;
  private snow: THREE.Points;
  private snowPos: Float32Array;
  private patches = new THREE.Group();
  private patchKey = '';
  private st: WeatherState | null = null;
  private cx = 0;
  private cz = 0;
  /** smoothed (displayed) intensities */
  private rainI = 0;
  private snowI = 0;
  private fogI = 0;
  private visM = 3000;
  private baseHorizon = new THREE.Color(PALETTE.horizon);
  private baseBg = new THREE.Color(PALETTE.background);
  private fogGrey = new THREE.Color(0x6b737c);
  private rainBlue = new THREE.Color(0x2a3442);
  private snowWhite = new THREE.Color(0x9aa3ad);
  private tmpC = new THREE.Color();
  private seedRng = 1;

  constructor() {
    this.group.name = 'weather';
    // rain: short falling streaks
    this.rainPos = new Float32Array(RAIN_N * 6);
    for (let i = 0; i < RAIN_N; i++) this.resetDrop(i, Math.random() * TOP);
    const rg = new THREE.BufferGeometry();
    rg.setAttribute('position', new THREE.BufferAttribute(this.rainPos, 3));
    this.rain = new THREE.LineSegments(
      rg,
      new THREE.LineBasicMaterial({ color: 0xaec4dc, transparent: true, opacity: 0.0, depthWrite: false, fog: false }),
    );
    this.rain.frustumCulled = false;
    // snow: soft points drifting down
    this.snowPos = new Float32Array(SNOW_N * 3);
    for (let i = 0; i < SNOW_N; i++) {
      this.snowPos[i * 3] = (Math.random() - 0.5) * BOX;
      this.snowPos[i * 3 + 1] = Math.random() * TOP;
      this.snowPos[i * 3 + 2] = (Math.random() - 0.5) * BOX;
    }
    const sg = new THREE.BufferGeometry();
    sg.setAttribute('position', new THREE.BufferAttribute(this.snowPos, 3));
    this.snow = new THREE.Points(
      sg,
      new THREE.PointsMaterial({ color: 0xf2f6fa, size: 0.22, transparent: true, opacity: 0.0, depthWrite: false, fog: false }),
    );
    this.snow.frustumCulled = false;
    this.group.add(this.rain, this.snow, this.patches);
  }

  private rnd(): number {
    // cheap deterministic-enough jitter (Math.random is fine for visuals, this just avoids per-frame GC)
    this.seedRng = (this.seedRng * 16807) % 2147483647;
    return (this.seedRng - 1) / 2147483646;
  }

  private resetDrop(i: number, y: number): void {
    const x = (Math.random() - 0.5) * BOX;
    const z = (Math.random() - 0.5) * BOX;
    const p = this.rainPos;
    p[i * 6] = x;
    p[i * 6 + 1] = y;
    p[i * 6 + 2] = z;
    p[i * 6 + 3] = x + 0.12;
    p[i * 6 + 4] = y + 1.1;
    p[i * 6 + 5] = z;
  }

  /** the sky colour of this map in clear weather */
  setBase(horizon: number, background: number): void {
    this.baseHorizon.set(horizon);
    this.baseBg.set(background);
  }

  set(w: WeatherState | null | undefined): void {
    this.st = w ?? null;
    const near = (w as unknown as { near?: [number, number, number, string][] } | null)?.near ?? [];
    const key = near.map((p) => `${p[0]},${p[1]}`).join('|');
    if (key !== this.patchKey) {
      this.patchKey = key;
      this.buildPatches(near);
    }
  }

  private buildPatches(near: [number, number, number, string][]): void {
    for (const c of this.patches.children) {
      const m = c as THREE.Mesh;
      m.geometry.dispose();
      (m.material as THREE.Material).dispose();
    }
    this.patches.clear();
    for (const [x, y, r, kind] of near) {
      let mesh: THREE.Mesh;
      if (kind === 'fogbank') {
        mesh = new THREE.Mesh(
          new THREE.CylinderGeometry(r, r, 7, 28, 1, true),
          new THREE.MeshBasicMaterial({ color: 0xc4cad1, transparent: true, opacity: 0.16, depthWrite: false, side: THREE.DoubleSide }),
        );
        mesh.position.set(x, 3.5, -y);
      } else {
        const ice = kind === 'ice';
        mesh = new THREE.Mesh(
          new THREE.CircleGeometry(r, 28),
          new THREE.MeshBasicMaterial({
            color: ice ? 0xbfe6ff : 0x1d3550,
            transparent: true,
            opacity: ice ? 0.42 : 0.55,
            depthWrite: false,
          }),
        );
        mesh.rotation.x = -Math.PI / 2;
        mesh.position.set(x, 0.06, -y);
        mesh.renderOrder = 2;
      }
      this.patches.add(mesh);
    }
  }

  /** per animation frame */
  tick(dt: number, ego: { x: number; y: number } | null, scene: THREE.Scene, fog: THREE.Fog): void {
    const w = this.st;
    const k = Math.min(1, dt * 1.5);
    this.rainI += ((w?.rain ?? 0) - this.rainI) * k;
    this.snowI += ((w?.snow ?? 0) - this.snowI) * k;
    this.fogI += ((w?.fog ?? 0) - this.fogI) * k;
    this.visM += ((w?.vis ?? 3000) - this.visM) * k;
    if (ego) {
      this.cx = ego.x;
      this.cz = -ego.y;
    }
    this.group.position.set(this.cx, 0, this.cz);
    this.patches.position.set(-this.cx, 0, -this.cz); // patches are in world coords
    // rain
    const rOn = this.rainI > 0.02;
    this.rain.visible = rOn;
    if (rOn) {
      const n = Math.floor(RAIN_N * Math.min(1, this.rainI));
      this.rain.geometry.setDrawRange(0, n * 2);
      (this.rain.material as THREE.LineBasicMaterial).opacity = 0.25 + 0.45 * Math.min(1, this.rainI);
      const p = this.rainPos;
      const fall = (22 + 10 * this.rainI) * dt;
      for (let i = 0; i < n; i++) {
        p[i * 6 + 1] -= fall;
        p[i * 6 + 4] -= fall;
        if (p[i * 6 + 1] < 0) this.resetDrop(i, TOP * (0.85 + 0.15 * this.rnd()));
      }
      this.rain.geometry.attributes.position.needsUpdate = true;
    }
    // snow
    const sOn = this.snowI > 0.02;
    this.snow.visible = sOn;
    if (sOn) {
      const n = Math.floor(SNOW_N * Math.min(1, this.snowI));
      this.snow.geometry.setDrawRange(0, n);
      (this.snow.material as THREE.PointsMaterial).opacity = 0.55 + 0.4 * Math.min(1, this.snowI);
      const p = this.snowPos;
      const t = performance.now() / 1000;
      for (let i = 0; i < n; i++) {
        p[i * 3 + 1] -= (1.4 + (i % 7) * 0.12) * dt;
        p[i * 3] += Math.sin(t * 0.9 + i) * 0.4 * dt;
        if (p[i * 3 + 1] < 0) p[i * 3 + 1] = TOP;
      }
      this.snow.geometry.attributes.position.needsUpdate = true;
    }
    // sky / fog colour: grey haze in fog, darker blue-grey in rain, pale in snow
    const c = this.tmpC.copy(this.baseHorizon);
    c.lerp(this.rainBlue, Math.min(1, this.rainI) * 0.6);
    c.lerp(this.snowWhite, Math.min(1, this.snowI) * 0.45);
    c.lerp(this.fogGrey, Math.min(1, this.fogI) * 0.85);
    fog.color.copy(c);
    if (scene.background instanceof THREE.Color) {
      scene.background.copy(this.baseBg).lerp(c, Math.min(1, this.fogI + 0.3 * this.rainI + 0.3 * this.snowI));
    }
  }

  /** fog distances for a view: the real visibility, made readable for the zoomed-out chase camera */
  fogFor(viewDist: number, egoCam: boolean): [number, number] | null {
    const v = this.visM;
    if (v >= 1500) return null;
    if (egoCam) return [Math.max(4, v * 0.12), Math.max(20, v * 1.05)];
    // chase / overview camera: keep the ego and its neighbours visible, but let the world dissolve
    const far = Math.max(viewDist * 1.6 + v * 0.6, 90);
    return [Math.max(10, Math.min(far * 0.35, viewDist * 0.6)), far];
  }
}
