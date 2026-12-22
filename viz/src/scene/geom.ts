import * as THREE from 'three';
import type { XY } from '../types';

/**
 * Small helpers that emit non-indexed triangle soup in Three.js world space.
 * Map (x, y) -> world (x, height, -y). Triangles are wound CCW seen from above so they face +Y.
 */
export class TriBuilder {
  pos: number[] = [];

  tri(a: XY, b: XY, c: XY, y: number): void {
    const cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (Math.abs(cross) < 1e-9) return;
    if (cross < 0) [b, c] = [c, b];
    this.pos.push(a[0], y + (a[2] ?? 0), -a[1], b[0], y + (b[2] ?? 0), -b[1], c[0], y + (c[2] ?? 0), -c[1]);
  }

  quad(a: XY, b: XY, c: XY, d: XY, y: number): void {
    this.tri(a, b, c, y);
    this.tri(a, c, d, y);
  }

  /** filled polygon (concave ok) */
  polygon(poly: XY[], y: number): void {
    const pts = cleanPoly(poly);
    if (pts.length < 3) return;
    const v2 = pts.map((p) => new THREE.Vector2(p[0], p[1]));
    const faces = THREE.ShapeUtils.triangulateShape(v2, []);
    for (const [i, j, k] of faces) this.tri(pts[i], pts[j], pts[k], y);
  }

  /**
   * Ribbon polygon (side A forward = poly[0..split), side B backward = poly[split..]) stitched side to side,
   * so every triangle spans the road and its height follows the road (ramps, bridges). Falls back to a
   * generic fill when the split is unusable. eval/render_audit.py runs the same zipper.
   */
  ribbon(poly: XY[], split: number | undefined, y: number): void {
    const n = poly.length;
    if (split === undefined || split < 2 || split > n - 2) {
      this.polygon(poly, y);
      return;
    }
    const A: number[] = [];
    const B: number[] = [];
    for (let i = 0; i < split; i++) A.push(i);
    for (let i = n - 1; i >= split; i--) B.push(i);
    const d = (p: XY, q: XY) => Math.hypot(p[0] - q[0], p[1] - q[1]);
    let i = 0;
    let j = 0;
    while (i < A.length - 1 || j < B.length - 1) {
      let advA: boolean;
      if (j >= B.length - 1) advA = true;
      else if (i >= A.length - 1) advA = false;
      else advA = d(poly[A[i + 1]], poly[B[j]]) <= d(poly[A[i]], poly[B[j + 1]]);
      if (advA) {
        this.tri(poly[A[i]], poly[A[i + 1]], poly[B[j]], y);
        i++;
      } else {
        this.tri(poly[A[i]], poly[B[j + 1]], poly[B[j]], y);
        j++;
      }
    }
  }

  /** polygon raised to `h` with outward-facing side walls (curbs, medians) */
  extruded(poly: XY[], base: number, h: number): void {
    let pts = cleanPoly(poly);
    if (pts.length < 3) return;
    if (signedArea(pts) < 0) pts = pts.slice().reverse();
    this.polygon(pts, base + h);
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      // wall facing outward (to the right of a->b for a CCW polygon)
      this.pos.push(a[0], base, -a[1], b[0], base, -b[1], b[0], base + h, -b[1]);
      this.pos.push(a[0], base, -a[1], b[0], base + h, -b[1], a[0], base + h, -a[1]);
    }
  }

  /** flat strip of `width` along a polyline */
  strip(pts: XY[], width: number, y: number): void {
    const p = dedupe(pts);
    if (p.length < 2) return;
    const hw = width / 2;
    const n = normals(p);
    for (let i = 0; i < p.length - 1; i++) {
      const a = p[i];
      const b = p[i + 1];
      const na = n[i];
      const nb = n[i + 1];
      const za = a[2] ?? 0;
      const zb = b[2] ?? 0;
      this.quad(
        [a[0] + na[0] * hw, a[1] + na[1] * hw, za],
        [a[0] - na[0] * hw, a[1] - na[1] * hw, za],
        [b[0] - nb[0] * hw, b[1] - nb[1] * hw, zb],
        [b[0] + nb[0] * hw, b[1] + nb[1] * hw, zb],
        y,
      );
    }
  }

  /** dashed strip: `dash` on, `gap` off, measured along the polyline */
  dashed(pts: XY[], width: number, y: number, dash: number, gap: number): void {
    const p = dedupe(pts);
    let phase = 0; // distance into the current dash+gap period
    const period = dash + gap;
    for (let i = 0; i < p.length - 1; i++) {
      const a = p[i];
      const b = p[i + 1];
      const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
      let s = 0;
      while (s < L) {
        const inDash = phase < dash;
        const step = Math.min(L - s, (inDash ? dash : period) - phase);
        if (inDash) {
          const t0 = s / L;
          const t1 = (s + step) / L;
          const za = a[2] ?? 0;
          const dz = (b[2] ?? 0) - za;
          this.strip(
            [
              [a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0, za + dz * t0],
              [a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1, za + dz * t1],
            ],
            width,
            y,
          );
        }
        s += step;
        phase = (phase + step) % period;
      }
    }
  }

  geometry(): THREE.BufferGeometry {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.computeVertexNormals();
    g.computeBoundingSphere();
    return g;
  }

  /** geometry with planar world UVs (map x, y) / `scale` metres, and an up normal (flat surfaces) */
  planarGeometry(scale: number): THREE.BufferGeometry {
    const n = this.pos.length / 3;
    const uv = new Float32Array(n * 2);
    const nor = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      uv[i * 2] = this.pos[i * 3] / scale;
      uv[i * 2 + 1] = -this.pos[i * 3 + 2] / scale;
      nor[i * 3 + 1] = 1;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    g.computeBoundingSphere();
    return g;
  }

  get empty(): boolean {
    return this.pos.length === 0;
  }
}

/** bucketed polygon set for fast point-in-polygon queries */
export class PolyIndex {
  private polys: { pts: XY[]; x0: number; y0: number; x1: number; y1: number }[] = [];
  private grid = new Map<number, number[]>();
  constructor(private cell = 20) {}

  private key(ix: number, iy: number): number {
    return (ix + 50000) * 100000 + (iy + 50000);
  }

  add(pts: XY[]): void {
    if (!pts || pts.length < 3) return;
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (const [x, y] of pts) {
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
    const i = this.polys.length;
    this.polys.push({ pts, x0, y0, x1, y1 });
    const c = this.cell;
    for (let ix = Math.floor(x0 / c); ix <= Math.floor(x1 / c); ix++)
      for (let iy = Math.floor(y0 / c); iy <= Math.floor(y1 / c); iy++) {
        const k = this.key(ix, iy);
        let l = this.grid.get(k);
        if (!l) this.grid.set(k, (l = []));
        l.push(i);
      }
  }

  get size(): number {
    return this.polys.length;
  }

  inside(x: number, y: number): boolean {
    const l = this.grid.get(this.key(Math.floor(x / this.cell), Math.floor(y / this.cell)));
    if (!l) return false;
    for (let i = 0; i < l.length; i++) {
      const p = this.polys[l[i]];
      if (x < p.x0 || x > p.x1 || y < p.y0 || y > p.y1) continue;
      if (pointInPoly(x, y, p.pts)) return true;
    }
    return false;
  }
}

export function signedArea(p: XY[]): number {
  let a = 0;
  for (let i = 0; i < p.length; i++) {
    const [x0, y0] = p[i];
    const [x1, y1] = p[(i + 1) % p.length];
    a += x0 * y1 - x1 * y0;
  }
  return a / 2;
}

export function dedupe(pts: XY[], eps = 0.02): XY[] {
  const out: XY[] = [];
  for (const p of pts) {
    if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) continue;
    const q = out[out.length - 1];
    if (!q || Math.abs(q[0] - p[0]) > eps || Math.abs(q[1] - p[1]) > eps) out.push(p);
  }
  return out;
}

export function cleanPoly(poly: XY[]): XY[] {
  const p = dedupe(poly);
  if (p.length > 2) {
    const f = p[0];
    const l = p[p.length - 1];
    if (Math.abs(f[0] - l[0]) < 0.02 && Math.abs(f[1] - l[1]) < 0.02) p.pop();
  }
  return p;
}

/** per-vertex left normals (map frame) of a polyline */
export function normals(p: XY[]): XY[] {
  const out: XY[] = [];
  for (let i = 0; i < p.length; i++) {
    const a = p[Math.max(0, i - 1)];
    const b = p[Math.min(p.length - 1, i + 1)];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const L = Math.hypot(dx, dy) || 1;
    out.push([-dy / L, dx / L]);
  }
  return out;
}

export function offsetLine(p: XY[], d: number): XY[] {
  const n = normals(p);
  return p.map((q, i) => [q[0] + n[i][0] * d, q[1] + n[i][1] * d, q[2]]);
}

export function pointInPoly(x: number, y: number, poly: XY[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** paint a solid vertex colour on every vertex of a geometry (for merged multi-part meshes) */
export function paint(g: THREE.BufferGeometry, color: THREE.ColorRepresentation): THREE.BufferGeometry {
  const geo = g.index ? g.toNonIndexed() : g;
  const c = new THREE.Color(color);
  const n = geo.getAttribute('position').count;
  const arr = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    arr[i * 3] = c.r;
    arr[i * 3 + 1] = c.g;
    arr[i * 3 + 2] = c.b;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(arr, 3));
  // keep attribute sets uniform for mergeGeometries
  for (const name of Object.keys(geo.attributes)) if (!['position', 'normal', 'color'].includes(name)) geo.deleteAttribute(name);
  return geo;
}
