import * as THREE from 'three';
import type { TerrainGrid } from '../types';

/**
 * The ground of a map that has real heights: a regular grid (`step` ≈ 10 m). The map builder has already
 * pressed it ~0.25 m below every paved surface, and it runs underneath bridges.
 *
 * Each cell is split along its LOWER diagonal, so the drawn triangles never rise above the bilinear surface
 * the builder worked with (no grass poking through pavement), and `at()` reads those same triangles, so
 * whatever is placed with it (trees, walls, pier feet) stands exactly on the drawn ground.
 */
export class Terrain {
  readonly x0: number;
  readonly y0: number;
  readonly step: number;
  readonly nx: number;
  readonly ny: number;
  readonly z: Float32Array;

  constructor(t: TerrainGrid) {
    this.x0 = Number(t.x0) || 0;
    this.y0 = Number(t.y0) || 0;
    this.step = Number(t.step) > 0 ? Number(t.step) : 10;
    this.nx = Math.max(2, t.nx | 0);
    this.ny = Math.max(2, t.ny | 0);
    const n = this.nx * this.ny;
    this.z = new Float32Array(n);
    const src = t.z ?? [];
    for (let i = 0; i < n; i++) {
      const v = Number(src[i]);
      this.z[i] = Number.isFinite(v) ? v : 0;
    }
  }

  static valid(t: TerrainGrid | null | undefined): t is TerrainGrid {
    return !!t && Array.isArray(t.z) && t.nx >= 2 && t.ny >= 2 && t.z.length >= t.nx * t.ny && Number(t.step) > 0;
  }

  /** ground height at map (x, y); outside the grid the edge height carries on (the flat skirt) */
  at(x: number, y: number): number {
    const nx = this.nx;
    let fx = (x - this.x0) / this.step;
    let fy = (y - this.y0) / this.step;
    if (!(fx > 0)) fx = 0;
    else if (fx > nx - 1) fx = nx - 1;
    if (!(fy > 0)) fy = 0;
    else if (fy > this.ny - 1) fy = this.ny - 1;
    let i = Math.floor(fx);
    let j = Math.floor(fy);
    if (i > nx - 2) i = nx - 2;
    if (j > this.ny - 2) j = this.ny - 2;
    const u = fx - i;
    const v = fy - j;
    const k = j * nx + i;
    const z = this.z;
    const z00 = z[k];
    const z10 = z[k + 1];
    const z01 = z[k + nx];
    const z11 = z[k + nx + 1];
    if (z00 + z11 <= z10 + z01) {
      // diagonal 00 → 11
      return u >= v ? z00 + (z10 - z00) * u + (z11 - z10) * v : z00 + (z11 - z01) * u + (z01 - z00) * v;
    }
    // diagonal 10 → 01
    return u + v <= 1 ? z00 + (z10 - z00) * u + (z01 - z00) * v : z11 + (z01 - z11) * (1 - u) + (z10 - z11) * (1 - v);
  }

  /**
   * One indexed mesh: the grid, plus a flat skirt out to `far` metres beyond it at the edge heights so the
   * world does not end in a hole. Planar UVs (x, y) / `uvScale`, smooth normals, `lift` added to every height.
   */
  geometry(far: number, uvScale: number, lift = 0): THREE.BufferGeometry {
    const { nx, ny, step, x0, y0, z } = this;
    const nGrid = nx * ny;
    const nRing = 2 * nx + 2 * ny + 4;
    const pos = new Float32Array((nGrid + nRing) * 3);
    const uv = new Float32Array((nGrid + nRing) * 2);
    let p = 0;
    const put = (x: number, y: number, h: number): number => {
      pos[p * 3] = x;
      pos[p * 3 + 1] = h + lift;
      pos[p * 3 + 2] = -y;
      uv[p * 2] = x / uvScale;
      uv[p * 2 + 1] = y / uvScale;
      return p++;
    };
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) put(x0 + i * step, y0 + j * step, z[j * nx + i]);
    const idx = new Uint32Array(((nx - 1) * (ny - 1) + 2 * (nx - 1) + 2 * (ny - 1) + 4) * 6);
    let q = 0;
    // (a, b, c) must be counter-clockwise seen from above in map (x, y) so the face looks up
    const tri = (a: number, b: number, c: number) => {
      idx[q++] = a;
      idx[q++] = b;
      idx[q++] = c;
    };
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const a = j * nx + i; // 00
        const b = a + 1; // 10
        const c = a + nx; // 01
        const d = c + 1; // 11
        if (z[a] + z[d] <= z[b] + z[c]) {
          tri(a, b, d);
          tri(a, d, c);
        } else {
          tri(a, b, c);
          tri(b, d, c);
        }
      }
    }
    // skirt: every edge vertex pushed straight out, the four corners pushed diagonally
    const xw = x0 - far;
    const xe = x0 + (nx - 1) * step + far;
    const ys = y0 - far;
    const yn = y0 + (ny - 1) * step + far;
    const south: number[] = [];
    const north: number[] = [];
    const west: number[] = [];
    const east: number[] = [];
    for (let i = 0; i < nx; i++) {
      south.push(put(x0 + i * step, ys, z[i]));
      north.push(put(x0 + i * step, yn, z[(ny - 1) * nx + i]));
    }
    for (let j = 0; j < ny; j++) {
      west.push(put(xw, y0 + j * step, z[j * nx]));
      east.push(put(xe, y0 + j * step, z[j * nx + nx - 1]));
    }
    for (let i = 0; i < nx - 1; i++) {
      tri(south[i], south[i + 1], i + 1);
      tri(south[i], i + 1, i);
      const g = (ny - 1) * nx + i;
      tri(g, g + 1, north[i + 1]);
      tri(g, north[i + 1], north[i]);
    }
    for (let j = 0; j < ny - 1; j++) {
      const g = j * nx;
      tri(west[j], g, g + nx);
      tri(west[j], g + nx, west[j + 1]);
      const e = j * nx + nx - 1;
      tri(e, east[j], east[j + 1]);
      tri(e, east[j + 1], e + nx);
    }
    const corner = (gridIdx: number, cx: number, cy: number, sIdx: number, wIdx: number, flip: boolean) => {
      const c = put(cx, cy, z[gridIdx]);
      // quad (grid corner, its two skirt neighbours, far corner)
      if (flip) {
        tri(gridIdx, wIdx, c);
        tri(gridIdx, c, sIdx);
      } else {
        tri(gridIdx, sIdx, c);
        tri(gridIdx, c, wIdx);
      }
    };
    corner(0, xw, ys, south[0], west[0], true); // SW: W, far, S (clockwise → flipped)
    corner(nx - 1, xe, ys, south[nx - 1], east[0], false); // SE
    corner((ny - 1) * nx, xw, yn, north[0], west[ny - 1], false); // NW
    corner(nGrid - 1, xe, yn, north[nx - 1], east[ny - 1], true); // NE
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    g.computeVertexNormals();
    g.computeBoundingSphere();
    return g;
  }
}

/**
 * Height lookup over a triangle soup in Three.js world space (x, height, -y): "how high is the pavement at
 * map (x, y)?". Where surfaces are stacked (a road under a bridge) the level nearest to `hint` is returned.
 * Built once per map (a bucket grid in CSR form); a query tests the handful of triangles in one cell.
 */
export class TriIndex {
  private pos: Float32Array;
  private n: number;
  private cell: number;
  private gx0 = 0;
  private gz0 = 0;
  private w = 0;
  private h = 0;
  private start: Int32Array = new Int32Array(1);
  private items: Int32Array = new Int32Array(0);

  constructor(soups: ArrayLike<number>[], cell = 8) {
    let total = 0;
    for (const s of soups) total += s.length;
    const pos = (this.pos = new Float32Array(total));
    let o = 0;
    for (const s of soups) {
      pos.set(s as ArrayLike<number>, o);
      o += s.length;
    }
    const n = (this.n = Math.floor(total / 9));
    this.cell = cell;
    if (!n) return;
    let x0 = Infinity;
    let x1 = -Infinity;
    let z0 = Infinity;
    let z1 = -Infinity;
    for (let i = 0; i < n * 3; i++) {
      const x = pos[i * 3];
      const z = pos[i * 3 + 2];
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (z < z0) z0 = z;
      if (z > z1) z1 = z;
    }
    this.gx0 = x0;
    this.gz0 = z0;
    const w = (this.w = Math.floor((x1 - x0) / cell) + 1);
    const h = (this.h = Math.floor((z1 - z0) / cell) + 1);
    const count = new Int32Array(w * h + 1);
    const range = (t: number, out: Int32Array) => {
      const a = t * 9;
      const ax = pos[a];
      const bx = pos[a + 3];
      const cx = pos[a + 6];
      const az = pos[a + 2];
      const bz = pos[a + 5];
      const cz = pos[a + 8];
      out[0] = Math.floor((Math.min(ax, bx, cx) - x0) / cell);
      out[1] = Math.floor((Math.max(ax, bx, cx) - x0) / cell);
      out[2] = Math.floor((Math.min(az, bz, cz) - z0) / cell);
      out[3] = Math.floor((Math.max(az, bz, cz) - z0) / cell);
    };
    const r = new Int32Array(4);
    for (let t = 0; t < n; t++) {
      range(t, r);
      for (let j = r[2]; j <= r[3]; j++) for (let i = r[0]; i <= r[1]; i++) count[j * w + i + 1]++;
    }
    for (let k = 0; k < w * h; k++) count[k + 1] += count[k];
    const items = (this.items = new Int32Array(count[w * h]));
    const fill = count.slice(0, w * h);
    for (let t = 0; t < n; t++) {
      range(t, r);
      for (let j = r[2]; j <= r[3]; j++) for (let i = r[0]; i <= r[1]; i++) items[fill[j * w + i]++] = t;
    }
    this.start = count;
  }

  get size(): number {
    return this.n;
  }

  /**
   * Surface height at map (x, y), or NaN where there is none. With several levels: the one nearest `hint`;
   * without a hint, the highest.
   */
  at(x: number, y: number, hint?: number): number {
    if (!this.n) return NaN;
    const pz = -y;
    const i = Math.floor((x - this.gx0) / this.cell);
    const j = Math.floor((pz - this.gz0) / this.cell);
    if (i < 0 || j < 0 || i >= this.w || j >= this.h) return NaN;
    const k = j * this.w + i;
    const pos = this.pos;
    const items = this.items;
    let best = NaN;
    let bestD = Infinity;
    for (let q = this.start[k], e = this.start[k + 1]; q < e; q++) {
      const a = items[q] * 9;
      const ax = pos[a];
      const az = pos[a + 2];
      const e1x = pos[a + 3] - ax;
      const e1z = pos[a + 5] - az;
      const e2x = pos[a + 6] - ax;
      const e2z = pos[a + 8] - az;
      const det = e1x * e2z - e1z * e2x;
      if (det > -1e-9 && det < 1e-9) continue;
      const dx = x - ax;
      const dz = pz - az;
      const u = (dx * e2z - dz * e2x) / det;
      const v = (e1x * dz - e1z * dx) / det;
      if (u < -1e-4 || v < -1e-4 || u + v > 1.0001) continue;
      const hgt = pos[a + 1] + (pos[a + 4] - pos[a + 1]) * u + (pos[a + 7] - pos[a + 1]) * v;
      const d = hint === undefined ? -hgt : Math.abs(hgt - hint);
      if (d < bestD) {
        bestD = d;
        best = hgt;
      }
    }
    return best;
  }
}
