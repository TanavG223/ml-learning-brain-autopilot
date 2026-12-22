import * as THREE from 'three';
import { radialTexture } from './models';

const LIFE = 2.4; // s
const RINGS = 3;

interface Pulse {
  root: THREE.Group;
  rings: THREE.Mesh[];
  glow: THREE.Mesh;
  column: THREE.Mesh;
  mats: THREE.MeshBasicMaterial[];
  t0: number;
  active: boolean;
}

/** Collision markers: expanding red pulse rings, a ground glow and a light column at the contact point. */
export class CrashFx {
  readonly group = new THREE.Group();
  private pool: Pulse[] = [];
  private ringGeo = new THREE.RingGeometry(0.8, 1.0, 64).rotateX(-Math.PI / 2);
  private glowGeo = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  private colGeo = new THREE.CylinderGeometry(0.5, 0.9, 1, 20, 1, true).translate(0, 0.5, 0);
  private glowTex = radialTexture('rgba(255,40,30,0.9)', 'rgba(255,20,10,0)');
  private colTex: THREE.CanvasTexture;

  constructor() {
    this.group.name = 'crash-fx';
    // vertical fade for the light column
    const c = document.createElement('canvas');
    c.width = 4;
    c.height = 64;
    const g = c.getContext('2d')!;
    const grad = g.createLinearGradient(0, 0, 0, 64);
    grad.addColorStop(0, 'rgba(255,60,40,0)');
    grad.addColorStop(1, 'rgba(255,60,40,0.9)');
    g.fillStyle = grad;
    g.fillRect(0, 0, 4, 64);
    this.colTex = new THREE.CanvasTexture(c);
    this.colTex.colorSpace = THREE.SRGBColorSpace;
    for (let i = 0; i < 4; i++) this.pool.push(this.make());
  }

  private make(): Pulse {
    const root = new THREE.Group();
    root.visible = false;
    const mats: THREE.MeshBasicMaterial[] = [];
    const mk = (opts: THREE.MeshBasicMaterialParameters) => {
      const m = new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false, ...opts });
      mats.push(m);
      return m;
    };
    const rings: THREE.Mesh[] = [];
    for (let i = 0; i < RINGS; i++) {
      const r = new THREE.Mesh(this.ringGeo, mk({ color: 0xff2a1a }));
      r.position.y = 0.09;
      r.renderOrder = 9;
      root.add(r);
      rings.push(r);
    }
    const glow = new THREE.Mesh(this.glowGeo, mk({ map: this.glowTex }));
    glow.position.y = 0.07;
    glow.renderOrder = 8;
    root.add(glow);
    const column = new THREE.Mesh(this.colGeo, mk({ map: this.colTex, side: THREE.DoubleSide, color: 0xff6050 }));
    column.renderOrder = 9;
    root.add(column);
    this.group.add(root);
    return { root, rings, glow, column, mats, t0: 0, active: false };
  }

  /** spawn a marker at map (x, y) */
  spawn(x: number, y: number, nowS: number, z = 0): void {
    let p = this.pool.find((q) => !q.active);
    if (!p) p = this.pool.reduce((a, b) => (a.t0 < b.t0 ? a : b));
    p.active = true;
    p.t0 = nowS;
    p.root.position.set(x, z, -y);
    p.root.visible = true;
  }

  tick(nowS: number): void {
    for (const p of this.pool) {
      if (!p.active) continue;
      const age = nowS - p.t0;
      if (age > LIFE || age < 0) {
        p.active = false;
        p.root.visible = false;
        continue;
      }
      const fade = 1 - age / LIFE;
      for (let i = 0; i < RINGS; i++) {
        // staggered rings, each expanding 1 → 9 m over 0.9 s
        const u = (age - i * 0.28) / 0.9;
        const r = p.rings[i];
        if (u < 0 || u > 1) {
          r.visible = false;
          continue;
        }
        r.visible = true;
        const s = 1 + u * 8;
        r.scale.set(s, 1, s);
        p.mats[i].opacity = (1 - u) * 0.95 * (0.4 + 0.6 * fade);
      }
      const gs = 7 + 2 * Math.sin(age * 10);
      p.glow.scale.set(gs, 1, gs);
      p.mats[RINGS].opacity = 0.85 * fade;
      p.column.scale.set(1, 7 * Math.min(1, age * 4), 1);
      p.mats[RINGS + 1].opacity = 0.7 * fade * (0.75 + 0.25 * Math.sin(age * 14));
    }
  }

  clear(): void {
    for (const p of this.pool) {
      p.active = false;
      p.root.visible = false;
    }
  }

  dispose(): void {
    for (const p of this.pool) for (const m of p.mats) m.dispose();
    this.ringGeo.dispose();
    this.glowGeo.dispose();
    this.colGeo.dispose();
    this.glowTex.dispose();
    this.colTex.dispose();
  }
}
