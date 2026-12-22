import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { paint } from './geom';

// Low-poly agent models. Local frame: forward = +x, left = -z (map +y), up = +y, origin on the ground at the box centre.

export const NOMINAL = {
  car: { l: 4.6, w: 1.9, h: 1.5 },
  truck: { l: 9.0, w: 2.5, h: 3.6 },
  bus: { l: 12.0, w: 2.55, h: 3.1 },
  bike: { l: 1.8, w: 0.6, h: 1.9 },
  ped: { l: 0.5, w: 0.5, h: 1.7 },
  debris: { l: 1.0, w: 0.8, h: 0.35 },
  child: { l: 0.4, w: 0.4, h: 1.15 },
  animal: { l: 1.7, w: 0.45, h: 1.45 },
} as const;

type Part = [THREE.BufferGeometry, THREE.ColorRepresentation];

const GLASS = 0x161b23;
const TIRE = 0x0a0b0d;
const TAIL_DIM = 0x4a1214;

function box(w: number, h: number, d: number, x: number, y: number, z: number): THREE.BufferGeometry {
  return new THREE.BoxGeometry(w, h, d).translate(x, y, z);
}

function wheel(r: number, width: number, x: number, z: number): THREE.BufferGeometry {
  return new THREE.CylinderGeometry(r, r, width, 14).rotateX(Math.PI / 2).translate(x, r, z);
}

function merge(parts: Part[]): THREE.BufferGeometry {
  const geos = parts.map(([g, c]) => paint(g, c));
  const out = mergeGeometries(geos, false)!;
  geos.forEach((g) => g.dispose());
  out.computeBoundingSphere();
  return out;
}

/** taper the top vertices of a box toward its centre (cabins, windshields) */
function taper(g: THREE.BufferGeometry, sx: number, sz: number, xShift = 0): THREE.BufferGeometry {
  g.computeBoundingBox();
  const bb = g.boundingBox!;
  const cx = (bb.min.x + bb.max.x) / 2;
  const cz = (bb.min.z + bb.max.z) / 2;
  const top = bb.max.y - 1e-4;
  const p = g.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    if (p.getY(i) >= top) {
      p.setX(i, cx + (p.getX(i) - cx) * sx + xShift);
      p.setZ(i, cz + (p.getZ(i) - cz) * sz);
    }
  }
  g.computeVertexNormals();
  return g;
}

export function carGeometry(body: THREE.ColorRepresentation, l: number = NOMINAL.car.l, w: number = NOMINAL.car.w): THREE.BufferGeometry {
  const lower = new THREE.BoxGeometry(l, 0.62, w, 2, 1, 1).translate(0, 0.64, 0);
  // slope the hood: drop the front-top edge
  const p = lower.getAttribute('position');
  for (let i = 0; i < p.count; i++) if (p.getX(i) > l / 2 - 0.01 && p.getY(i) > 0.9) p.setY(i, p.getY(i) - 0.14);
  lower.computeVertexNormals();
  const cabin = taper(new THREE.BoxGeometry(l * 0.5, 0.5, w * 0.86).translate(-l * 0.06, 1.2, 0), 0.68, 0.84, -0.1);
  const roof = box(l * 0.32, 0.04, w * 0.7, -l * 0.08, 1.46, 0);
  const wx = l * 0.31;
  const wz = w / 2 - 0.13;
  return merge([
    [lower, body],
    [cabin, GLASS],
    [roof, body],
    [wheel(0.34, 0.26, wx, wz), TIRE],
    [wheel(0.34, 0.26, wx, -wz), TIRE],
    [wheel(0.34, 0.26, -wx, wz), TIRE],
    [wheel(0.34, 0.26, -wx, -wz), TIRE],
    [box(0.04, 0.1, w * 0.8, -l / 2 - 0.01, 0.84, 0), TAIL_DIM],
    [box(0.04, 0.09, w * 0.76, l / 2 + 0.01, 0.74, 0), 0xcfd6e0],
  ]);
}

export function truckGeometry(body: THREE.ColorRepresentation): THREE.BufferGeometry {
  const { l, w } = NOMINAL.truck;
  const cabL = 2.3;
  const trailerL = l - cabL - 0.3;
  const parts: Part[] = [
    [box(cabL, 2.2, w, l / 2 - cabL / 2, 1.65, 0), body],
    [taper(box(0.06, 0.9, w * 0.9, l / 2 + 0.01, 2.25, 0), 1, 1), GLASS],
    [box(trailerL, 3.0, w, -l / 2 + trailerL / 2, 2.1, 0), body],
    [box(0.04, 0.12, w * 0.85, -l / 2 - 0.01, 0.95, 0), TAIL_DIM],
  ];
  for (const x of [l / 2 - 1.3, -l / 2 + 1.4, -l / 2 + 2.6]) {
    parts.push([wheel(0.5, 0.32, x, w / 2 - 0.2), TIRE], [wheel(0.5, 0.32, x, -w / 2 + 0.2), TIRE]);
  }
  return merge(parts);
}

export function busGeometry(body: THREE.ColorRepresentation): THREE.BufferGeometry {
  const { l, w } = NOMINAL.bus;
  const parts: Part[] = [
    [box(l, 2.55, w, 0, 1.62, 0), body],
    [box(l * 0.93, 0.85, w + 0.03, -0.25, 2.2, 0), GLASS],
    [box(0.05, 1.2, w * 0.9, l / 2 + 0.01, 1.95, 0), GLASS],
    [box(0.04, 0.14, w * 0.85, -l / 2 - 0.01, 0.9, 0), TAIL_DIM],
  ];
  for (const x of [l / 2 - 2.6, -l / 2 + 2.8]) {
    parts.push([wheel(0.5, 0.3, x, w / 2 - 0.2), TIRE], [wheel(0.5, 0.3, x, -w / 2 + 0.2), TIRE]);
  }
  return merge(parts);
}

export function bikeGeometry(body: THREE.ColorRepresentation): THREE.BufferGeometry {
  const tire = (x: number) => new THREE.TorusGeometry(0.34, 0.045, 6, 18).translate(x, 0.36, 0);
  const frame = box(1.05, 0.06, 0.06, 0, 0.66, 0).rotateZ(0.08);
  const post = box(0.06, 0.45, 0.06, -0.18, 0.75, 0);
  const bars = box(0.06, 0.06, 0.5, 0.45, 1.0, 0);
  const rider = new THREE.CapsuleGeometry(0.19, 0.5, 4, 8).rotateZ(-0.45).translate(-0.05, 1.3, 0);
  const head = new THREE.SphereGeometry(0.13, 10, 8).translate(0.2, 1.78, 0);
  const legs = box(0.14, 0.55, 0.3, 0.02, 0.85, 0);
  return merge([
    [tire(0.55), TIRE],
    [tire(-0.55), TIRE],
    [frame, 0x8a93a1],
    [post, 0x8a93a1],
    [bars, 0x8a93a1],
    [rider, body],
    [legs, body],
    [head, body],
  ]);
}

export function pedGeometry(body: THREE.ColorRepresentation): THREE.BufferGeometry {
  return merge([
    [new THREE.CapsuleGeometry(0.2, 0.6, 4, 10).translate(0, 0.95, 0), body],
    [box(0.13, 0.62, 0.13, 0, 0.31, 0.1), body],
    [box(0.13, 0.62, 0.13, 0, 0.31, -0.1), body],
    [new THREE.SphereGeometry(0.135, 12, 10).translate(0.02, 1.6, 0), body],
  ]);
}

/** smaller pedestrian (≈ 1.15 m) */
export function childGeometry(body: THREE.ColorRepresentation): THREE.BufferGeometry {
  return pedGeometry(body).scale(0.68, 0.68, 0.68);
}

/** low dark box: tyre tread / lost load (1 × 1 footprint at nominal size, scaled per instance) */
export function debrisGeometry(body: THREE.ColorRepresentation): THREE.BufferGeometry {
  const { l, w, h } = NOMINAL.debris;
  const slab = taper(new THREE.BoxGeometry(l, h, w).translate(0, h / 2, 0), 0.8, 0.85);
  return merge([
    [slab, body],
    [box(l * 0.35, h * 0.5, w * 0.3, l * 0.2, h * 1.1, w * 0.15), 0x3a332c],
  ]);
}

/** deer-ish quadruped: long low body on four thin legs, neck and head forward (+x) */
export function animalGeometry(body: THREE.ColorRepresentation): THREE.BufferGeometry {
  const parts: Part[] = [
    [new THREE.CapsuleGeometry(0.22, 0.85, 4, 10).rotateZ(Math.PI / 2).translate(0, 0.98, 0), body],
    [box(0.12, 0.6, 0.12, 0.62, 1.3, 0).rotateZ(0), body],
    [new THREE.CapsuleGeometry(0.09, 0.42, 3, 8).rotateZ(-0.5).translate(0.62, 1.22, 0), body],
    [box(0.32, 0.15, 0.15, 0.86, 1.46, 0), body],
    [box(0.05, 0.12, 0.05, 0.74, 1.58, 0.06), 0x4a3828],
    [box(0.05, 0.12, 0.05, 0.74, 1.58, -0.06), 0x4a3828],
    [box(0.08, 0.1, 0.12, -0.6, 1.05, 0), 0xe8e2d6],
  ];
  for (const [x, z] of [
    [0.45, 0.12],
    [0.45, -0.12],
    [-0.45, 0.12],
    [-0.45, -0.12],
  ]) parts.push([box(0.07, 0.82, 0.07, x, 0.41, z), body]);
  return merge(parts);
}

/**
 * dashed footprint outline on the ground (ghosted / not-perceived agents): dashes along a rectangle of
 * `l × w` (+ margin), as flat quads (local frame: forward = +x, left = -z)
 */
export function dashedOutlineGeometry(l: number, w: number, margin = 0.35, dash = 0.5, gap = 0.32, thick = 0.09): THREE.BufferGeometry {
  const L = l + margin * 2;
  const W = w + margin * 2;
  const pos: number[] = [];
  const quad = (x0: number, z0: number, x1: number, z1: number) => {
    // axis-aligned thin quad from (x0,z0) to (x1,z1) on y = 0, two triangles facing up
    pos.push(x0, 0, z0, x0, 0, z1, x1, 0, z1, x0, 0, z0, x1, 0, z1, x1, 0, z0);
  };
  const edge = (len: number, place: (a: number, b: number) => void) => {
    const n = Math.max(1, Math.round((len + gap) / (dash + gap)));
    const d = (len - gap * (n - 1)) / n;
    for (let i = 0; i < n; i++) place(-len / 2 + i * (d + gap), -len / 2 + i * (d + gap) + d);
  };
  const t = thick / 2;
  edge(L, (a, b) => quad(a, -W / 2 - t, b, -W / 2 + t));
  edge(L, (a, b) => quad(a, W / 2 - t, b, W / 2 + t));
  edge(W, (a, b) => quad(-L / 2 - t, a, -L / 2 + t, b));
  edge(W, (a, b) => quad(L / 2 - t, a, L / 2 + t, b));
  // fix winding so every quad faces +y
  for (let i = 0; i < pos.length; i += 9) {
    const ax = pos[i], az = pos[i + 2], bx = pos[i + 3], bz = pos[i + 5], cx = pos[i + 6], cz = pos[i + 8];
    const ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
    if (ny < 0) {
      pos[i + 3] = cx;
      pos[i + 5] = cz;
      pos[i + 6] = bx;
      pos[i + 8] = bz;
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  return g;
}

/** soft radial texture used for blob shadows and glows */
export function radialTexture(inner: string, outer: string): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d')!;
  const grad = g.createRadialGradient(64, 64, 4, 64, 64, 64);
  grad.addColorStop(0, inner);
  grad.addColorStop(1, outer);
  g.fillStyle = grad;
  g.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
