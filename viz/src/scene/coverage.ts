import * as THREE from 'three';
import type { CamSpec, EgoPose } from './cams';
import { L_MAIN, setLayer } from './layers';

/**
 * Camera coverage on the ground: one translucent wedge per camera out to its vehicle detection range, with a
 * bright outer arc, the pedestrian range as an inner arc and faint side edges. Geometry is built once per
 * rig (in the vehicle frame) and the group just follows the ego pose. Main view only.
 */
/**
 * Coverage is an analysis overlay: drawn without depth test so the wedges stay readable through the city's
 * buildings (a 52 m side-camera wedge lies mostly inside blocks). Fill alpha is low so cars stay legible.
 */
const OVERLAY_OFFSET = { depthTest: false } as const;

export class CoverageLayer {
  readonly group = new THREE.Group();
  private disposables: { dispose(): void }[] = [];

  constructor() {
    this.group.name = 'coverage';
    this.group.visible = false;
  }

  build(specs: CamSpec[]): void {
    this.clear();
    // draw the widest (shortest-range) cameras first so the long front/rear wedges sit on top
    const order = [...specs].sort((a, b) => a.range - b.range);
    order.forEach((s, i) => {
      const color = new THREE.Color(s.color);
      // just above the raised sidewalk tops (map Y.raised = 0.14); drawn without depth test (see OVERLAY_OFFSET)
      const y = 0.16 + i * 0.004;
      const a0 = s.yaw - s.hfov / 2;
      const len = s.hfov;
      const seg = Math.max(12, Math.round((len / Math.PI) * 48));

      const fillGeo = wedgeGeometry(s.x, s.y, s.range, a0, len, seg, 0.11, 0.02);
      const fillMat = new THREE.MeshBasicMaterial({ color, vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false, ...OVERLAY_OFFSET });
      const fill = new THREE.Mesh(fillGeo, fillMat);
      fill.position.y = y;
      fill.renderOrder = 1;

      const arcMat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.7, depthWrite: false, side: THREE.DoubleSide, toneMapped: false, ...OVERLAY_OFFSET });
      const outerGeo = new THREE.RingGeometry(s.range - 0.35, s.range, seg * 2, 1, a0, len).rotateX(-Math.PI / 2).translate(s.x, 0, -s.y);
      const outer = new THREE.Mesh(outerGeo, arcMat);
      outer.position.y = y + 0.002;
      outer.renderOrder = 1;

      const pedMat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.42, depthWrite: false, side: THREE.DoubleSide, toneMapped: false, ...OVERLAY_OFFSET });
      const innerGeo = dashedArcGeometry(s.x, s.y, s.pedRange, a0, len, 0.22, 1.6, 1.1);
      const inner = new THREE.Mesh(innerGeo, pedMat);
      inner.position.y = y + 0.002;
      inner.renderOrder = 1;

      const edgeGeo = edgesGeometry(s.x, s.y, s.range, a0, len, 0.12);
      const edge = new THREE.Mesh(edgeGeo, pedMat);
      edge.position.y = y + 0.001;
      edge.renderOrder = 1;

      this.group.add(fill, outer, inner, edge);
      this.disposables.push(fillGeo, fillMat, arcMat, outerGeo, pedMat, innerGeo, edgeGeo);
    });
    setLayer(this.group, L_MAIN);
  }

  /** follow the ego (map frame pose) */
  update(pose: EgoPose): void {
    this.group.position.set(pose.x, pose.z ?? 0, -pose.y);
    this.group.rotation.set(0, pose.h, 0);
  }

  clear(): void {
    this.group.clear();
    for (const d of this.disposables) d.dispose();
    this.disposables.length = 0;
  }
}

/**
 * Filled sector around (cx, cy) in the vehicle frame (x forward, y left), with an alpha ramp from the apex
 * (`a0`) to the rim (`a1`). Built in three's ground plane: (x, y) -> (x, 0, -y).
 */
function wedgeGeometry(cx: number, cy: number, r: number, start: number, len: number, seg: number, a1: number, a0: number): THREE.BufferGeometry {
  const rings = 6;
  const pos: number[] = [];
  const col: number[] = [];
  const idx: number[] = [];
  pos.push(cx, 0, -cy);
  col.push(1, 1, 1, a0);
  for (let k = 1; k <= rings; k++) {
    const rr = (r * k) / rings;
    const t = k / rings;
    const alpha = a0 + (a1 - a0) * t * t;
    for (let i = 0; i <= seg; i++) {
      const a = start + (len * i) / seg;
      pos.push(cx + Math.cos(a) * rr, 0, -(cy + Math.sin(a) * rr));
      col.push(1, 1, 1, alpha);
    }
  }
  const row = seg + 1;
  for (let i = 0; i < seg; i++) idx.push(0, 1 + i, 1 + i + 1);
  for (let k = 1; k < rings; k++) {
    const b0 = 1 + (k - 1) * row;
    const b1 = 1 + k * row;
    for (let i = 0; i < seg; i++) idx.push(b0 + i, b1 + i, b1 + i + 1, b0 + i, b1 + i + 1, b0 + i + 1);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
  g.setIndex(idx);
  return g;
}

/** dashed arc as thin quads */
function dashedArcGeometry(cx: number, cy: number, r: number, start: number, len: number, width: number, dash: number, gap: number): THREE.BufferGeometry {
  const pos: number[] = [];
  const arc = r * len;
  const n = Math.max(1, Math.floor(arc / (dash + gap)));
  const step = len / n;
  const dA = (step * dash) / (dash + gap);
  const r0 = r - width / 2;
  const r1 = r + width / 2;
  for (let i = 0; i < n; i++) {
    const s0 = start + i * step + (step - dA) / 2;
    const sub = 3;
    for (let j = 0; j < sub; j++) {
      const a = s0 + (dA * j) / sub;
      const b = s0 + (dA * (j + 1)) / sub;
      const p = (rr: number, ang: number) => [cx + Math.cos(ang) * rr, 0, -(cy + Math.sin(ang) * rr)];
      pos.push(...p(r0, a), ...p(r1, a), ...p(r1, b), ...p(r0, a), ...p(r1, b), ...p(r0, b));
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  return g;
}

/** the two straight edges of the wedge (skipped for ≥ 360° lenses) */
function edgesGeometry(cx: number, cy: number, r: number, start: number, len: number, width: number): THREE.BufferGeometry {
  const pos: number[] = [];
  if (len < Math.PI * 2 - 0.01) {
    for (const a of [start, start + len]) {
      const dx = Math.cos(a);
      const dy = Math.sin(a);
      const nx = -dy * (width / 2);
      const ny = dx * (width / 2);
      const P = (t: number, s: number) => [cx + dx * r * t + nx * s, 0, -(cy + dy * r * t + ny * s)];
      pos.push(...P(0, -1), ...P(1, -1), ...P(1, 1), ...P(0, -1), ...P(1, 1), ...P(0, 1));
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  return g;
}
