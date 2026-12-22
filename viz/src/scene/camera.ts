import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export type CamMode = 'chase' | 'top' | 'orbit';
export const CAM_MODES: CamMode[] = ['chase', 'top', 'orbit'];

/**
 * FSD-style chase cam (smoothed, behind/above ego), north-up top-down, and free orbit
 * (OrbitControls; the orbit target follows the ego so it stays in view).
 */
export class CameraRig {
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  mode: CamMode = 'chase';
  private sx = 0;
  private sy = 0;
  private sh = 0;
  private sz = 0;
  private init = false;
  private lastEgo = new THREE.Vector3();
  private egoW = new THREE.Vector3();
  private tmp = new THREE.Vector3();
  private topZoom = 1;

  constructor(dom: HTMLElement) {
    this.camera = new THREE.PerspectiveCamera(55, 1, 0.8, 5000);
    this.camera.position.set(0, 120, 120);
    this.controls = new OrbitControls(this.camera, dom);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 1500;
    this.controls.enabled = false;
    dom.addEventListener(
      'wheel',
      (e) => {
        if (this.mode !== 'top') return;
        e.preventDefault();
        this.topZoom = Math.min(6, Math.max(0.25, this.topZoom * Math.exp(e.deltaY * 0.001)));
      },
      { passive: false },
    );
  }

  setMode(m: CamMode): void {
    if (m === this.mode) return;
    this.mode = m;
    this.controls.enabled = m === 'orbit';
    this.camera.up.set(0, 1, 0);
    if (m === 'orbit') {
      this.controls.target.copy(this.lastEgo);
      this.controls.update();
    }
  }

  cycle(): CamMode {
    const m = CAM_MODES[(CAM_MODES.indexOf(this.mode) + 1) % CAM_MODES.length];
    this.setMode(m);
    return m;
  }

  resize(w: number, h: number): void {
    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
  }

  /** overview of the map when there is no ego yet */
  overview(bounds: [number, number, number, number]): void {
    const [x0, y0, x1, y1] = bounds;
    const cx = (x0 + x1) / 2;
    const cy = (y0 + y1) / 2;
    const span = Math.max(x1 - x0, y1 - y0, 100);
    this.camera.up.set(0, 1, 0);
    this.camera.position.set(cx, span * 0.55, -cy + span * 0.55);
    this.camera.lookAt(cx, 0, -cy);
    this.init = false;
  }

  update(dt: number, ego: { x: number; y: number; h: number; v: number; z?: number }): void {
    const ez = ego.z ?? 0;
    const jump = Math.hypot(ego.x - this.sx, ego.y - this.sy) > 60;
    if (!this.init || jump) {
      this.sx = ego.x;
      this.sy = ego.y;
      this.sh = ego.h;
      this.sz = ez;
      this.init = true;
      if (this.mode === 'orbit') {
        const off = this.tmp.copy(this.camera.position).sub(this.controls.target);
        this.controls.target.set(ego.x, ez, -ego.y);
        this.camera.position.copy(this.controls.target).add(off);
      }
    }
    const kp = 1 - Math.exp(-dt * 12);
    const kh = 1 - Math.exp(-dt * 3.2);
    this.sx += (ego.x - this.sx) * kp;
    this.sy += (ego.y - this.sy) * kp;
    this.sz += (ez - this.sz) * kp;
    let dh = ego.h - this.sh;
    while (dh > Math.PI) dh -= 2 * Math.PI;
    while (dh < -Math.PI) dh += 2 * Math.PI;
    this.sh += dh * kh;

    const egoW = this.egoW.set(ego.x, ez, -ego.y);
    const cam = this.camera;
    if (this.mode === 'chase') {
      const fx = Math.cos(this.sh);
      const fy = Math.sin(this.sh);
      const back = 13 + Math.min(ego.v, 35) * 0.12;
      const height = 5.6 + Math.min(ego.v, 35) * 0.06;
      cam.up.set(0, 1, 0);
      cam.position.set(this.sx - fx * back, this.sz + height, -(this.sy - fy * back));
      cam.lookAt(this.sx + fx * 14, this.sz + 0.8, -(this.sy + fy * 14));
    } else if (this.mode === 'top') {
      const h = 95 * this.topZoom;
      cam.up.set(0, 0, -1);
      cam.position.set(this.sx, this.sz + h, -this.sy + 0.001);
      cam.lookAt(this.sx, this.sz, -this.sy);
    } else {
      const delta = this.tmp.copy(egoW).sub(this.lastEgo);
      if (delta.lengthSq() < 3600) {
        this.controls.target.add(delta);
        cam.position.add(delta);
      }
      this.controls.update();
    }
    this.lastEgo.copy(egoW);
  }

  /** distance from camera to what it's looking at (for fog tuning) */
  viewDistance(): number {
    if (this.mode === 'top') return 95 * this.topZoom;
    if (this.mode === 'orbit') return this.camera.position.distanceTo(this.controls.target);
    return 20;
  }
}
