import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { MapData, SignalState, XY } from '../types';
import { pointInPoly } from './geom';
import { radialTexture } from './models';

/** centre of the signal housing above the road (m) */
export const HEAD_Y = 5.5;
const HOUSING_H = 1.36;
const ARM_Y = HEAD_Y + HOUSING_H / 2 + 0.28;
const LAMP_R = 0.19;
const LAMP_DY = 0.42;
const FACE_X = 0.19; // lamp faces sit just in front of the housing
/** left-arrow section sits on the driver's left of the ball stack (local +z) */
const ARROW_Z = 0.56;
const ARROW_DY = -LAMP_DY;

type LampColor = 'R' | 'Y' | 'G';
const COLORS: LampColor[] = ['R', 'Y', 'G'];
const LIT: Record<LampColor, THREE.Color> = {
  R: new THREE.Color(1.0, 0.16, 0.12),
  Y: new THREE.Color(1.0, 0.72, 0.08),
  G: new THREE.Color(0.18, 1.0, 0.5),
};
const DIM: Record<LampColor, THREE.Color> = {
  R: new THREE.Color(0.16, 0.035, 0.03),
  Y: new THREE.Color(0.15, 0.11, 0.025),
  G: new THREE.Color(0.03, 0.12, 0.07),
};
const BLACK = new THREE.Color(0, 0, 0);
const ARROW_OFF = new THREE.Color(0.1, 0.11, 0.13);

interface HeadRef {
  sigId: string;
  ballKey: string;
  arrowKey: string;
  /** instance index of the first ball (R); Y, G follow */
  ball0: number;
  arrowIdx: number;
  lastBall: string;
  lastArrow: string;
}

function arrowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d')!;
  g.fillStyle = '#fff';
  g.beginPath();
  // left-pointing arrow
  g.moveTo(6, 32);
  g.lineTo(30, 10);
  g.lineTo(30, 23);
  g.lineTo(58, 23);
  g.lineTo(58, 41);
  g.lineTo(30, 41);
  g.lineTo(30, 54);
  g.closePath();
  g.fill();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function bboxOf(poly: XY[]): [number, number, number, number] {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const [x, y] of poly) {
    if (x < x0) x0 = x;
    if (y < y0) y0 = y;
    if (x > x1) x1 = x;
    if (y > y1) y1 = y;
  }
  return [x0, y0, x1, y1];
}

/**
 * Mast-arm traffic signals. Each head is drawn exactly at its (x, y), 5.5 m up, facing `heading`
 * (toward approaching traffic). A pole stands on the nearest sidewalk to the approaching driver's right
 * and a mast arm reaches out over the lanes to the head. Lamps are instanced (3 draw calls for all
 * signals) and lit from the live `state.signals`, with additive halos so they read from the chase cam.
 */
export class SignalLayer {
  readonly group = new THREE.Group();
  private heads: HeadRef[] = [];
  private disposables: { dispose(): void }[] = [];
  private built: { dispose(): void }[] = [];
  private balls: THREE.InstancedMesh | null = null;
  private arrows: THREE.InstancedMesh | null = null;
  private halos: THREE.InstancedMesh | null = null;
  private lampGeo = new THREE.CircleGeometry(LAMP_R, 20).rotateY(Math.PI / 2);
  private arrowGeo = new THREE.PlaneGeometry(0.42, 0.42).rotateY(Math.PI / 2);
  private haloGeo = new THREE.PlaneGeometry(1.5, 1.5).rotateY(Math.PI / 2);
  private lampMat = new THREE.MeshBasicMaterial({ toneMapped: false });
  private arrowMat: THREE.MeshBasicMaterial;
  private haloMat: THREE.MeshBasicMaterial;

  constructor() {
    this.group.name = 'signals';
    const tex = arrowTexture();
    const haloTex = radialTexture('rgba(255,255,255,0.85)', 'rgba(255,255,255,0)');
    this.arrowMat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, toneMapped: false });
    this.haloMat = new THREE.MeshBasicMaterial({ map: haloTex, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false });
    this.disposables.push(tex, haloTex, this.arrowMat, this.haloMat, this.lampMat, this.lampGeo, this.arrowGeo, this.haloGeo);
  }

  build(map: MapData, sidewalks: XY[][]): void {
    this.clear();
    const hardware: THREE.BufferGeometry[] = [];
    const housings: THREE.BufferGeometry[] = [];
    const borders: THREE.BufferGeometry[] = [];
    const swBoxes = sidewalks.map(bboxOf);
    const onSidewalk = (x: number, y: number) => {
      for (let i = 0; i < sidewalks.length; i++) {
        const b = swBoxes[i];
        if (x < b[0] || x > b[2] || y < b[1] || y > b[3]) continue;
        if (pointInPoly(x, y, sidewalks[i])) return true;
      }
      return false;
    };

    const local = new THREE.Object3D();
    const mats: THREE.Matrix4[] = [];
    const arrowMats: THREE.Matrix4[] = [];
    const haloMats: THREE.Matrix4[] = [];

    for (const sig of map.signals ?? []) {
      const n0 = [hardware.length, housings.length, borders.length, mats.length, arrowMats.length, haloMats.length];
      for (const head of sig.heads ?? []) {
        if (!Number.isFinite(head.x) || !Number.isFinite(head.y)) continue;
        const hd = Number.isFinite(head.heading) ? head.heading : 0;
        // approaching traffic travels opposite to the facing; the pole stands on that traffic's right
        const rx = -Math.sin(hd);
        const ry = Math.cos(hd);
        let poleDist = 6.5;
        for (let d = 0.5; d <= 18; d += 0.25) {
          if (onSidewalk(head.x + rx * d, head.y + ry * d)) {
            poleDist = d + 0.9;
            break;
          }
        }
        const px = head.x + rx * poleDist;
        const py = head.y + ry * poleDist;
        const poleH = ARM_Y + 0.45;
        hardware.push(new THREE.CylinderGeometry(0.15, 0.2, poleH, 12).translate(px, poleH / 2, -py));
        hardware.push(new THREE.CylinderGeometry(0.3, 0.34, 0.35, 12).translate(px, 0.17, -py)); // base
        // mast arm: from the pole out past the head (box x axis along pole→head)
        const armLen = poleDist + 0.6;
        const arm = new THREE.BoxGeometry(armLen, 0.16, 0.16);
        arm.rotateY(Math.atan2(ry, rx)); // local x ∥ map (rx, ry): three rotation.y=θ maps +x to map (cosθ, sinθ)
        arm.translate(px - (rx * armLen) / 2, ARM_Y, -(py - (ry * armLen) / 2));
        hardware.push(arm);
        // hanger
        hardware.push(new THREE.CylinderGeometry(0.035, 0.035, ARM_Y - HEAD_Y - HOUSING_H / 2, 6).translate(head.x, (ARM_Y + HEAD_Y + HOUSING_H / 2) / 2, -head.y));

        // housing, arrow section, backplate (local frame faces +x), then placed
        local.position.set(head.x, HEAD_Y, -head.y);
        local.rotation.set(0, hd, 0);
        local.updateMatrix();
        const M = local.matrix;
        housings.push(new THREE.BoxGeometry(0.36, HOUSING_H, 0.52).applyMatrix4(M));
        housings.push(new THREE.BoxGeometry(0.36, 0.52, 0.52).translate(0, ARROW_DY, ARROW_Z).applyMatrix4(M));
        housings.push(new THREE.BoxGeometry(0.04, HOUSING_H + 0.3, 1.36).translate(-0.2, 0, ARROW_Z / 2).applyMatrix4(M));
        // visors over each lamp
        for (let i = 0; i < 3; i++) housings.push(new THREE.BoxGeometry(0.22, 0.03, 0.46).translate(0.29, LAMP_DY * (1 - i) + 0.21, 0).applyMatrix4(M));
        housings.push(new THREE.BoxGeometry(0.22, 0.03, 0.46).translate(0.29, ARROW_DY + 0.21, ARROW_Z).applyMatrix4(M));
        // retro-reflective yellow border: a thin frame on the FRONT face of the backplate only
        // (from behind / the side the plate stays dark, like the real thing)
        const BW = 1.36;
        const BH = HOUSING_H + 0.3;
        const T = 0.07;
        const fx = -0.175;
        const zc = ARROW_Z / 2;
        borders.push(new THREE.BoxGeometry(0.01, T, BW).translate(fx, BH / 2 - T / 2, zc).applyMatrix4(M));
        borders.push(new THREE.BoxGeometry(0.01, T, BW).translate(fx, -BH / 2 + T / 2, zc).applyMatrix4(M));
        borders.push(new THREE.BoxGeometry(0.01, BH, T).translate(fx, 0, zc + BW / 2 - T / 2).applyMatrix4(M));
        borders.push(new THREE.BoxGeometry(0.01, BH, T).translate(fx, 0, zc - BW / 2 + T / 2).applyMatrix4(M));

        const ball0 = mats.length;
        for (let i = 0; i < 3; i++) {
          const m = new THREE.Matrix4().makeTranslation(FACE_X, LAMP_DY * (1 - i), 0).premultiply(M);
          mats.push(m);
          haloMats.push(new THREE.Matrix4().makeTranslation(FACE_X + 0.04, LAMP_DY * (1 - i), 0).premultiply(M));
        }
        const arrowIdx = arrowMats.length;
        arrowMats.push(new THREE.Matrix4().makeTranslation(FACE_X, ARROW_DY, ARROW_Z).premultiply(M));
        haloMats.push(new THREE.Matrix4().makeTranslation(FACE_X + 0.04, ARROW_DY, ARROW_Z).premultiply(M));
        const group = String(head.group ?? '');
        this.heads.push({ sigId: sig.id, ballKey: group, arrowKey: `${group}_left`, ball0, arrowIdx, lastBall: '?', lastArrow: '?' });
      }
      const sz = Number(sig.z) || 0;
      if (sz > 0.05) {
        // junction up on a bridge deck: lift this signal's hardware with it
        const geos = [hardware, housings, borders];
        for (let k = 0; k < 3; k++) for (let i = n0[k]; i < geos[k].length; i++) geos[k][i].translate(0, sz, 0);
        const lift = new THREE.Matrix4().makeTranslation(0, sz, 0);
        const ms = [mats, arrowMats, haloMats];
        for (let k = 0; k < 3; k++) for (let i = n0[k + 3]; i < ms[k].length; i++) ms[k][i].premultiply(lift);
      }
    }

    const addMerged = (parts: THREE.BufferGeometry[], mat: THREE.Material, name: string) => {
      if (!parts.length) return;
      const merged = mergeGeometries(parts.map((g) => (g.index ? g.toNonIndexed() : g)).map(stripUv), false);
      parts.forEach((g) => g.dispose());
      if (!merged) return;
      const mesh = new THREE.Mesh(merged, mat);
      mesh.name = name;
      mesh.matrixAutoUpdate = false;
      this.group.add(mesh);
      this.built.push(merged, mat);
    };
    addMerged(hardware, new THREE.MeshStandardMaterial({ color: 0x59606b, roughness: 0.6, metalness: 0.4 }), 'signal-hardware');
    addMerged(housings, new THREE.MeshStandardMaterial({ color: 0x15181d, roughness: 0.75, metalness: 0.2 }), 'signal-housings');
    addMerged(borders, new THREE.MeshBasicMaterial({ color: 0xc9a41c }), 'signal-borders');

    const inst = (geo: THREE.BufferGeometry, mat: THREE.Material, list: THREE.Matrix4[], name: string, order = 0) => {
      const m = new THREE.InstancedMesh(geo, mat, Math.max(1, list.length));
      m.name = name;
      m.count = list.length;
      m.renderOrder = order;
      m.frustumCulled = false;
      list.forEach((x, i) => m.setMatrixAt(i, x));
      m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(Math.max(1, list.length) * 3), 3);
      m.instanceColor.setUsage(THREE.DynamicDrawUsage);
      this.group.add(m);
      this.built.push({ dispose: () => m.dispose() });
      return m;
    };
    this.balls = inst(this.lampGeo, this.lampMat, mats, 'signal-lamps');
    this.arrows = inst(this.arrowGeo, this.arrowMat, arrowMats, 'signal-arrows');
    this.halos = inst(this.haloGeo, this.haloMat, haloMats, 'signal-halos', 9);
    // start dark
    for (const h of this.heads) this.paint(h, '', '');
    this.flush();
  }

  private paint(h: HeadRef, ball: string, arrow: string): void {
    const balls = this.balls!;
    const halos = this.halos!;
    for (let i = 0; i < 3; i++) {
      const k = COLORS[i];
      const on = k === ball;
      balls.setColorAt(h.ball0 + i, on ? LIT[k] : DIM[k]);
      // halo index layout: per head [R, Y, G] at ball0.., arrows interleaved after → see build()
      halos.setColorAt(this.haloIndex(h, i), on ? LIT[k] : BLACK);
    }
    // 'FY' = flashing yellow arrow (permissive left): drawn as a lit yellow arrow, blinking (see update)
    const ar = arrow === 'FY' ? (Math.floor(performance.now() / 500) % 2 === 0 ? 'Y' : '') : arrow;
    const ac = ar === 'R' || ar === 'Y' || ar === 'G' ? LIT[ar] : null;
    this.arrows!.setColorAt(h.arrowIdx, ac ?? ARROW_OFF);
    halos.setColorAt(this.haloIndex(h, 3), ac ?? BLACK);
  }

  /** halos are pushed 4 per head: R, Y, G, arrow */
  private haloIndex(h: HeadRef, i: number): number {
    return h.arrowIdx * 4 + i;
  }

  private flush(): void {
    for (const m of [this.balls, this.arrows, this.halos]) if (m?.instanceColor) m.instanceColor.needsUpdate = true;
  }

  update(signals: Record<string, SignalState> | undefined | null): void {
    if (!signals || !this.balls) return;
    let dirty = false;
    for (let i = 0; i < this.heads.length; i++) {
      const h = this.heads[i];
      const st = signals[h.sigId];
      if (!st) continue;
      const ball = st[h.ballKey] ?? '';
      const arrow = st[h.arrowKey] ?? '';
      if (ball !== h.lastBall || arrow !== h.lastArrow || arrow === 'FY') {
        h.lastBall = ball;
        h.lastArrow = arrow;
        this.paint(h, ball, arrow);
        dirty = true;
      }
    }
    if (dirty) this.flush();
  }

  clear(): void {
    for (const c of [...this.group.children]) this.group.remove(c);
    for (const d of this.built) d.dispose();
    this.built = [];
    this.heads = [];
    this.balls = this.arrows = this.halos = null;
  }

  dispose(): void {
    this.clear();
    for (const d of this.disposables) d.dispose();
  }
}

function stripUv(g: THREE.BufferGeometry): THREE.BufferGeometry {
  if (g.getAttribute('uv')) g.deleteAttribute('uv');
  return g;
}
