import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { Label, MapData, XY } from '../types';
import { PolyIndex, TriBuilder, cleanPoly, dedupe, offsetLine, paint, signedArea } from './geom';
import { biomeOf, groundTint } from './biome';
import type { BiomeLook, Plant } from './biome';
import { PALETTE } from './palette';
import { Terrain, TriIndex } from './terrain';
import { asphaltTexture, concreteTexture, facadeTextures, grassTexture, poolTexture } from './textures';

/**
 * Heights (m) of the static layers above the road datum. Sidewalks and medians are raised slabs.
 * The server's sidewalk polygons are corridors that also cover the carriageway, so the raised tops are drawn
 * with a stencil test against the road surfaces (roads write stencil = 1, raised tops skip those pixels),
 * and curb faces are only built where a road edge actually borders a sidewalk/median.
 *
 * Two kinds of map:
 *  - flat (no `map.terrain`): the world is a plane at height 0 and only bridge decks / ramps carry heights.
 *    Built by layoutFlat(), which is the long-standing behaviour and must not change.
 *  - terrain (`map.terrain`): every surface carries per-vertex heights and the ground is a height grid.
 *    Built by layoutTerrain(): kerbs, sidewalk edges, trees and lights follow the heights; only real
 *    structures (`map.decks`) get a parapet, a deck-depth fascia, a soffit and piers.
 */
export const Y = {
  ground: -0.06,
  road: 0,
  bike: 0.004,
  paint: 0.02,
  raised: 0.14,
  label: 0.03,
} as const;

export interface BuiltMap {
  group: THREE.Group;
  sidewalks: XY[][];
  /**
   * Height a person stands at: `z` is the road-datum height the server reports for them (0 on a flat map);
   * on a sidewalk / median they step up onto its top.
   */
  groundAt(x: number, y: number, z?: number): number;
  /**
   * Terrain maps: height of the drawn pavement at (x, y) on the level nearest `hint` (carriageway, else the
   * sidewalk top), NaN off the pavement. null on flat maps (everything is at the height the server sends).
   */
  surfaceAt: ((x: number, y: number, hint: number) => number) | null;
  /** terrain maps: the ground */
  terrain: Terrain | null;
  stats: { buildings: number; trees: number; lights: number; curbs: number; ms: number; msSurfaces: number; msCurbs: number; msPaint: number; msFurniture: number; msBuildings: number };
  dispose(): void;
}

const STENCIL_ROAD = 1;

const STENCIL_DECK = 2;

/** depth of a bridge deck below the road surface (m): the fascia, and where the soffit hangs */
const DECK = 1.3;
/** terrain maps: pavement more than this far above the ground is carried by something, not lying on it */
const STRUCT = 1.2;
/** terrain maps: two surfaces within this height of each other are the same level */
const LEVEL = 0.6;
/** terrain maps: thickness of the sidewalk slab edge that shows above the ground */
const SLAB = 0.2;
/** terrain maps: an open pavement edge is joined to the ground only up to this height (more = an unmarked bridge) */
const MAX_SKIRT = 6;

/** attach per-vertex heights (bridge / ramp) to a polyline or polygon */
function lift(pts: XY[], z?: number[] | null): XY[] {
  if (!z || z.length !== pts.length) return pts;
  return pts.map((p, i) => [p[0], p[1], Number(z[i]) || 0] as XY);
}

function isElevated(z?: number[] | null): boolean {
  if (!z) return false;
  for (const v of z) if (v > 0.05) return true;
  return false;
}

function roadMat(color: number, offset: number, ref = STENCIL_ROAD): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color,
    map: asphaltTexture(),
    roughness: 0.92,
    metalness: 0,
    polygonOffset: offset !== 0,
    polygonOffsetFactor: -offset,
    polygonOffsetUnits: -offset * 2,
    stencilWrite: true,
    stencilRef: ref,
    stencilFunc: THREE.AlwaysStencilFunc,
    stencilZPass: THREE.ReplaceStencilOp,
  });
}

function raisedTopMat(color: number, ref = STENCIL_ROAD): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color,
    map: concreteTexture(),
    roughness: 0.95,
    metalness: 0,
    stencilWrite: true,
    stencilRef: ref,
    stencilFunc: THREE.NotEqualStencilFunc,
    stencilFail: THREE.KeepStencilOp,
    stencilZFail: THREE.KeepStencilOp,
    stencilZPass: THREE.KeepStencilOp,
  });
}

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** CCW polygon with no duplicate closing point */
function ccw(poly: XY[]): XY[] {
  const p = cleanPoly(poly);
  return signedArea(p) < 0 ? p.slice().reverse() : p;
}

interface Piece {
  /** midpoint, unit outward normal (away from the road), length */
  x: number;
  y: number;
  nx: number;
  ny: number;
  len: number;
  /** height of the sidewalk top beside it, and its slope along the kerb (terrain maps; flat: Y.raised, 0) */
  z: number;
  slope: number;
  /** on a structure (no trees or lights there) */
  deck: boolean;
}

/** walk a CCW polygon's boundary in pieces of ≤ `step` m */
function forEdgePieces(pts: XY[], step: number, cb: (ax: number, ay: number, bx: number, by: number, nx: number, ny: number, len: number) => void): void {
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const L = Math.hypot(dx, dy);
    if (L < 0.05) continue;
    const nx = dy / L;
    const ny = -dx / L;
    const n = Math.max(1, Math.ceil(L / step));
    for (let k = 0; k < n; k++) {
      const t0 = k / n;
      const t1 = (k + 1) / n;
      cb(a[0] + dx * t0, a[1] + dy * t0, a[0] + dx * t1, a[1] + dy * t1, nx, ny, L / n);
    }
  }
}

/** the same walk for a polygon with per-vertex heights: each piece also gets the heights of its two ends */
function forEdgePieces3(
  pts: XY[],
  step: number,
  cb: (ax: number, ay: number, az: number, bx: number, by: number, bz: number, nx: number, ny: number, len: number) => void,
): void {
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const L = Math.hypot(dx, dy);
    if (L < 0.05) continue;
    const za = a[2] ?? 0;
    const dz = (b[2] ?? 0) - za;
    const nx = dy / L;
    const ny = -dx / L;
    const n = Math.max(1, Math.ceil(L / step));
    for (let k = 0; k < n; k++) {
      const t0 = k / n;
      const t1 = (k + 1) / n;
      cb(a[0] + dx * t0, a[1] + dy * t0, za + dz * t0, a[0] + dx * t1, a[1] + dy * t1, za + dz * t1, nx, ny, L / n);
    }
  }
}

/** vertical wall quad from (a) to (b) between y0 and y1 (double-sided material) */
function wall(pos: number[], ax: number, ay: number, bx: number, by: number, y0: number, y1: number): void {
  pos.push(ax, y0, -ay, bx, y0, -by, bx, y1, -by, ax, y0, -ay, bx, y1, -by, ax, y1, -ay);
}

/** vertical wall quad from (a) to (b) whose bottom runs a0 → b0 and whose top runs a1 → b1 */
function wallQ(pos: number[], ax: number, ay: number, bx: number, by: number, a0: number, b0: number, a1: number, b1: number): void {
  pos.push(ax, a0, -ay, bx, b0, -by, bx, b1, -by, ax, a0, -ay, bx, b1, -by, ax, a1, -ay);
}

interface Builders {
  road: TriBuilder;
  bike: TriBuilder;
  raised: TriBuilder;
  grass: TriBuilder;
  white: TriBuilder;
  yellow: TriBuilder;
  /** the same three on structures: their own stencil class, so a road below never masks a sidewalk above */
  roadE: TriBuilder;
  bikeE: TriBuilder;
  raisedE: TriBuilder;
}

/** everything the surface pass hands to the rest of buildMap */
interface Layout {
  b: Builders;
  drv: PolyIndex;
  raised: PolyIndex;
  inter: PolyIndex;
  roadPolys: XY[][];
  sidewalks: XY[][];
  /** kerb faces and slab edges (one grey mesh) */
  curb: number[];
  lip: TriBuilder;
  pieces: Piece[];
  /** terrain maps: ground-coloured faces that bring the ground up to an open pavement edge */
  skirt: TriBuilder;
  /** terrain maps: underside of everything carried above the ground */
  soffit: TriBuilder;
  /** a tree here would stand under (or poke through) a deck */
  covered(x: number, y: number): boolean;
  /** terrain maps: drawn height of the carriageway / of the sidewalk tops */
  road: TriIndex | null;
  walk: TriIndex | null;
}

function builders(): Builders {
  return {
    road: new TriBuilder(),
    bike: new TriBuilder(),
    raised: new TriBuilder(),
    grass: new TriBuilder(),
    white: new TriBuilder(),
    yellow: new TriBuilder(),
    roadE: new TriBuilder(),
    bikeE: new TriBuilder(),
    raisedE: new TriBuilder(),
  };
}

/** Flat map: surfaces at height 0, bridge decks / ramps lifted by their own heights, kerbs at ground level only. */
function layoutFlat(map: MapData): Layout {
  // ── classify surfaces
  const drv = new PolyIndex();
  const raised = new PolyIndex();
  const inter = new PolyIndex();
  const roadPolys: XY[][] = [];
  const sidewalks: XY[][] = [];
  const b = builders();
  /** footprints of bridge decks / ramps (kept out of the ground-level curb, tree and light logic) */
  const elev = new PolyIndex();
  const raisedPolys: XY[][] = [];
  const curbPolys: XY[][] = [];
  for (const s of map.surfaces ?? []) {
    if (!s.poly || s.poly.length < 3) continue;
    if (s.kind !== 'grass' && isElevated(s.z)) {
      const p3 = lift(s.poly, s.z);
      elev.add(s.poly);
      if (s.kind === 'sidewalk' || s.kind === 'median') b.raisedE.ribbon(p3, s.split, Y.raised);
      else b.roadE.ribbon(p3, s.split, Y.road);
      continue;
    }
    switch (s.kind) {
      case 'grass':
        b.grass.polygon(s.poly, Y.ground + 0.01);
        break;
      case 'sidewalk':
        sidewalks.push(s.poly);
        raised.add(s.poly);
        raisedPolys.push(s.poly);
        b.raised.ribbon(s.poly, s.split, Y.raised);
        break;
      case 'median':
        raised.add(s.poly);
        raisedPolys.push(s.poly);
        b.raised.polygon(s.poly, Y.raised);
        break;
      case 'bike':
        b.bike.polygon(s.poly, Y.bike);
        drv.add(s.poly);
        curbPolys.push(s.poly);
        break;
      default: // road, intersection, ramp, unknown
        b.road.ribbon(s.poly, s.split, Y.road);
        drv.add(s.poly);
        roadPolys.push(s.poly);
        curbPolys.push(s.poly);
        if (s.kind === 'intersection') inter.add(s.poly);
    }
  }

  // ── curbs: walls along road edges that border a raised surface, plus a light curb lip on top
  const curb: number[] = [];
  const lip = new TriBuilder();
  const pieces: Piece[] = [];
  for (const poly of curbPolys) {
    const pts = ccw(poly);
    if (pts.length < 3) continue;
    forEdgePieces(pts, 3.5, (ax, ay, bx, by, nx, ny, len) => {
      const mx = (ax + bx) / 2;
      const my = (ay + by) / 2;
      const px = mx + nx * 0.35;
      const py = my + ny * 0.35;
      if (!raised.inside(px, py) || drv.inside(px, py)) return;
      wall(curb, ax, ay, bx, by, Y.road - 0.02, Y.raised);
      const w = 0.2;
      lip.quad([ax, ay], [bx, by], [bx + nx * w, by + ny * w], [ax + nx * w, ay + ny * w], Y.raised + 0.004);
      pieces.push({ x: mx, y: my, nx, ny, len, z: Y.raised, slope: 0, deck: false });
    });
  }
  // outer edges of sidewalks / medians that drop to the ground (not across the carriageway)
  for (const poly of raisedPolys) {
    const pts = ccw(poly);
    if (pts.length < 3) continue;
    forEdgePieces(pts, 4, (ax, ay, bx, by, nx, ny) => {
      const mx = (ax + bx) / 2;
      const my = (ay + by) / 2;
      if (drv.inside(mx - nx * 0.3, my - ny * 0.3)) return; // this edge runs across a road: hidden anyway
      const px = mx + nx * 0.3;
      const py = my + ny * 0.3;
      if (raised.inside(px, py) || drv.inside(px, py)) return;
      wall(curb, ax, ay, bx, by, Y.ground, Y.raised);
    });
  }
  return {
    b,
    drv,
    raised,
    inter,
    roadPolys,
    sidewalks,
    curb,
    lip,
    pieces,
    skirt: new TriBuilder(),
    soffit: new TriBuilder(),
    covered: (x, y) => elev.inside(x, y),
    road: null,
    walk: null,
  };
}

/** sort a triangle soup into what lies on the ground and what is carried above it */
function splitByClearance(src: number[], T: Terrain, off: number, lo: number[], hi: number[]): void {
  for (let i = 0; i + 8 < src.length; i += 9) {
    let c = -Infinity;
    for (let k = 0; k < 9; k += 3) {
      const d = src[i + k + 1] - off - T.at(src[i + k], -src[i + k + 2]);
      if (d > c) c = d;
    }
    const dst = c > STRUCT ? hi : lo;
    for (let k = 0; k < 9; k++) dst.push(src[i + k]);
  }
}

/** points along the structure edges of the map, to tell "edge of a bridge" from "edge of a road on the ground" */
class EdgeHash {
  private m = new Map<number, number[]>();
  private cell = 4;

  private key(ix: number, iy: number): number {
    return (ix + 50000) * 100000 + (iy + 50000);
  }

  add(x: number, y: number, z: number): void {
    const k = this.key(Math.floor(x / this.cell), Math.floor(y / this.cell));
    let l = this.m.get(k);
    if (!l) this.m.set(k, (l = []));
    l.push(x, y, z);
  }

  near(x: number, y: number, z: number, r = 2.2, dz = 1.4): boolean {
    if (!this.m.size) return false;
    const ix = Math.floor(x / this.cell);
    const iy = Math.floor(y / this.cell);
    for (let j = iy - 1; j <= iy + 1; j++)
      for (let i = ix - 1; i <= ix + 1; i++) {
        const l = this.m.get(this.key(i, j));
        if (!l) continue;
        for (let q = 0; q < l.length; q += 3) {
          const dx = l[q] - x;
          const dy = l[q + 1] - y;
          if (dx * dx + dy * dy < r * r && Math.abs(l[q + 2] - z) < dz) return true;
        }
      }
    return false;
  }
}

/**
 * Terrain map: every surface is laid at its own per-vertex heights. Nothing here assumes "has heights =
 * bridge": a street on a hillside gets its kerbs, kerb faces, sidewalk edges, trees and lights like any
 * other, each at the height of the pavement beside it. What is on a structure is found by comparing the
 * pavement with the ground under it.
 */
function layoutTerrain(map: MapData, T: Terrain): Layout {
  const drv = new PolyIndex();
  const raised = new PolyIndex();
  const inter = new PolyIndex();
  const roadPolys: XY[][] = [];
  const sidewalks: XY[][] = [];
  const b = builders();
  const raisedPolys: XY[][] = [];
  const curbPolys: XY[][] = [];
  const tRoad = new TriBuilder();
  const tBike = new TriBuilder();
  const tRaised = new TriBuilder();
  for (const s of map.surfaces ?? []) {
    if (!s.poly || s.poly.length < 3) continue;
    const hasZ = !!s.z && s.z.length === s.poly.length;
    if (s.kind === 'grass') {
      // the terrain is the ground; only a patch that brings its own heights is drawn on top of it
      if (hasZ) b.grass.polygon(lift(s.poly, s.z), 0.03);
      continue;
    }
    // (a surface without heights should not exist on a terrain map: lay it on the ground)
    const p3 = hasZ ? lift(s.poly, s.z) : s.poly.map((p) => [p[0], p[1], T.at(p[0], p[1]) + 0.25] as XY);
    switch (s.kind) {
      case 'sidewalk':
        sidewalks.push(s.poly);
        raised.add(s.poly);
        raisedPolys.push(p3);
        tRaised.ribbon(p3, s.split, Y.raised);
        break;
      case 'median':
        raised.add(s.poly);
        raisedPolys.push(p3);
        tRaised.polygon(p3, Y.raised);
        break;
      case 'bike':
        tBike.polygon(p3, Y.bike);
        drv.add(s.poly);
        curbPolys.push(p3);
        break;
      default: // road, intersection, ramp, unknown
        tRoad.ribbon(p3, s.split, Y.road);
        drv.add(s.poly);
        roadPolys.push(s.poly);
        curbPolys.push(p3);
        if (s.kind === 'intersection') inter.add(s.poly);
    }
  }
  splitByClearance(tRoad.pos, T, Y.road, b.road.pos, b.roadE.pos);
  splitByClearance(tBike.pos, T, Y.bike, b.bike.pos, b.bikeE.pos);
  splitByClearance(tRaised.pos, T, Y.raised, b.raised.pos, b.raisedE.pos);
  const road = new TriIndex([tRoad.pos, tBike.pos]);
  const walk = new TriIndex([tRaised.pos]);

  /** top of the sidewalk / median that is level with a road at height z here (NaN: none) */
  const top = (x: number, y: number, z: number): number => {
    const w = walk.at(x, y, z + Y.raised);
    return w === w && Math.abs(w - z - Y.raised) < LEVEL ? w : NaN;
  };
  /** the carriageway carries on here at height z */
  const paved = (x: number, y: number, z: number): boolean => {
    const r = road.at(x, y, z);
    return r === r && Math.abs(r - z) < LEVEL;
  };

  const deckEdges = new EdgeHash();
  for (const d of map.decks ?? []) {
    const pts = d.pts ?? [];
    const z = d.z ?? [];
    for (let i = 0; i + 1 < pts.length && i + 1 < z.length; i++) {
      const L = Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
      const n = Math.max(1, Math.ceil(L / 1.5));
      for (let k = 0; k <= n; k++) {
        const t = k / n;
        deckEdges.add(pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t, z[i] + (z[i + 1] - z[i]) * t);
      }
    }
  }

  const curb: number[] = [];
  const lip = new TriBuilder();
  const skirt = new TriBuilder();
  const pieces: Piece[] = [];
  /**
   * An open pavement edge (nothing paved beyond it at this level): bring the ground up to it, so the ~0.25 m
   * the ground sits below the pavement never shows as a gap. Not on structure edges (the deck fascia is
   * there, with open air under it), and not when the pavement is far above the ground.
   */
  const skirtEdge = (ax: number, ay: number, az: number, bx: number, by: number, bz: number, nx: number, ny: number): void => {
    const ga = T.at(ax, ay);
    const gb = T.at(bx, by);
    if (ga > az - 0.03 && gb > bz - 0.03) return;
    const mx = (ax + bx) / 2;
    const my = (ay + by) / 2;
    const mz = (az + bz) / 2;
    if (mz - T.at(mx, my) > MAX_SKIRT) return;
    if (deckEdges.near(mx, my, mz) && deckEdges.near(ax, ay, az) && deckEdges.near(bx, by, bz)) return;
    // 3 cm inside the edge, so it never shares a plane with a kerb or a fascia
    const ox = -nx * 0.03;
    const oy = -ny * 0.03;
    wallQ(skirt.pos, ax + ox, ay + oy, bx + ox, by + oy, Math.min(ga, az) - 0.05, Math.min(gb, bz) - 0.05, az, bz);
  };

  // ── kerbs: a face from the road edge up to the sidewalk top wherever the two are at the same level
  for (const poly of curbPolys) {
    const pts = ccw(poly);
    if (pts.length < 3) continue;
    forEdgePieces3(pts, 3.5, (ax, ay, az, bx, by, bz, nx, ny, len) => {
      const mx = (ax + bx) / 2;
      const my = (ay + by) / 2;
      const mz = (az + bz) / 2;
      const px = mx + nx * 0.35;
      const py = my + ny * 0.35;
      if (drv.inside(px, py) && paved(px, py, mz)) return; // the carriageway carries on
      if (raised.inside(px, py)) {
        const tm = top(px, py, mz);
        if (tm === tm) {
          let ta = top(ax + nx * 0.12, ay + ny * 0.12, az);
          if (ta !== ta) ta = az + (tm - mz);
          let tb = top(bx + nx * 0.12, by + ny * 0.12, bz);
          if (tb !== tb) tb = bz + (tm - mz);
          wallQ(curb, ax, ay, bx, by, az - 0.02, bz - 0.02, ta, tb);
          const w = 0.2;
          lip.quad([ax, ay, ta], [bx, by, tb], [bx + nx * w, by + ny * w, tb], [ax + nx * w, ay + ny * w, ta], 0.004);
          pieces.push({ x: mx, y: my, nx, ny, len, z: (ta + tb) / 2, slope: (tb - ta) / len, deck: mz - T.at(mx, my) > STRUCT });
          return;
        }
      }
      skirtEdge(ax, ay, az, bx, by, bz, nx, ny);
    });
  }
  // ── outer edges of sidewalks / medians: the slab edge, and the ground brought up to it
  for (const poly of raisedPolys) {
    const pts = ccw(poly);
    if (pts.length < 3) continue;
    forEdgePieces3(pts, 4, (ax, ay, az, bx, by, bz, nx, ny) => {
      const mx = (ax + bx) / 2;
      const my = (ay + by) / 2;
      const mz = (az + bz) / 2;
      const ix = mx - nx * 0.3;
      const iy = my - ny * 0.3;
      if (drv.inside(ix, iy) && paved(ix, iy, mz)) return; // this edge runs across a road: hidden anyway
      const px = mx + nx * 0.3;
      const py = my + ny * 0.3;
      if (drv.inside(px, py) && paved(px, py, mz)) return;
      if (raised.inside(px, py)) {
        const t = top(px, py, mz);
        if (t === t) return; // another sidewalk carries on
      }
      const ta = az + Y.raised;
      const tb = bz + Y.raised;
      wallQ(curb, ax, ay, bx, by, ta - SLAB, tb - SLAB, ta, tb);
      skirtEdge(ax, ay, ta - SLAB, bx, by, tb - SLAB, nx, ny);
    });
  }

  // ── soffit: the underside of whatever is carried above the ground, one deck depth below the road
  const soffit = new TriBuilder();
  for (const [src, off] of [
    [b.roadE.pos, Y.road],
    [b.bikeE.pos, Y.bike],
    [b.raisedE.pos, Y.raised],
  ] as const) {
    const d = off + DECK;
    for (let i = 0; i + 8 < src.length; i += 9) {
      soffit.pos.push(src[i], src[i + 1] - d, src[i + 2], src[i + 6], src[i + 7] - d, src[i + 8], src[i + 3], src[i + 4] - d, src[i + 5]);
    }
  }

  const over = (x: number, y: number): boolean => {
    const g = T.at(x, y) + STRUCT;
    return road.at(x, y) > g || walk.at(x, y) > g;
  };
  return {
    b,
    drv,
    raised,
    inter,
    roadPolys,
    sidewalks,
    curb,
    lip,
    pieces,
    skirt,
    soffit,
    covered: (x, y) => over(x, y) || over(x + 2.5, y) || over(x - 2.5, y) || over(x, y + 2.5) || over(x, y - 2.5),
    road,
    walk,
  };
}

/** Build all static geometry for a `map` message, merged by material (a handful of draw calls). */
export function buildMap(map: MapData): BuiltMap {
  const t0 = performance.now();
  const group = new THREE.Group();
  group.name = `map:${map.name}`;
  const disposables: { dispose(): void }[] = [];
  const add = (obj: THREE.Mesh | THREE.InstancedMesh, name: string, order = 0) => {
    obj.name = name;
    obj.renderOrder = order;
    obj.matrixAutoUpdate = false;
    obj.updateMatrix();
    group.add(obj);
    disposables.push(obj.geometry, obj.material as THREE.Material);
    return obj;
  };
  const mesh = (geo: THREE.BufferGeometry, mat: THREE.Material, name: string, order = 0) => add(new THREE.Mesh(geo, mat), name, order);

  const [bx0, by0, bx1, by1] = map.bounds;
  const cx = (bx0 + bx1) / 2;
  const cy = (by0 + by1) / 2;

  const T = Terrain.valid(map.terrain) ? new Terrain(map.terrain) : null;
  const tSurf0 = performance.now();
  const L = T ? layoutTerrain(map, T) : layoutFlat(map);
  const { b, drv, raised, inter, roadPolys, sidewalks, curb, lip, pieces } = L;
  const tCurb0 = performance.now();

  // ── ground: the terrain grid, or (flat map) a big plane, so the world doesn't end at the map bounds
  const span = Math.max(bx1 - bx0, by1 - by0);
  const G = Math.max(6000, span * 3);
  const look = biomeOf(map.env);
  const grassMat = new THREE.MeshStandardMaterial({ color: look ? groundTint(look.ground) : 0xffffff, map: grassTexture(), roughness: 1, metalness: 0 });
  if (T) {
    mesh(T.geometry(G, 40), grassMat, 'ground', -6);
  } else {
    const ground = new TriBuilder();
    ground.quad([cx - G, cy - G], [cx + G, cy - G], [cx + G, cy + G], [cx - G, cy + G], Y.ground);
    mesh(ground.planarGeometry(40), grassMat, 'ground', -6);
  }
  if (!b.grass.empty) mesh(b.grass.planarGeometry(40), grassMat.clone(), 'grass', -5);
  if (!L.skirt.empty) {
    const m = grassMat.clone();
    m.side = THREE.DoubleSide;
    mesh(L.skirt.planarGeometry(40), m, 'ground-skirt', -5);
  }
  // ── lakes and parks: ground cover under everything that is built
  const water = new PolyIndex(60);
  const parks = new PolyIndex(60);
  const parkPolys: XY[][] = [];
  if (!T && map.areas?.length) {
    const wet = new TriBuilder();
    const lawn = new TriBuilder();
    for (const a of map.areas) {
      if (!a.poly || a.poly.length < 3) continue;
      if (a.kind === 'water') {
        wet.polygon(a.poly, Y.ground + 0.03);
        water.add(a.poly);
      } else {
        lawn.polygon(a.poly, Y.ground + 0.03);
        parks.add(a.poly);
        parkPolys.push(a.poly);
      }
    }
    // drawn straight after the ground and always on top of it (a centimetre of height is not enough to
    // win the depth test a few hundred metres away); everything built is drawn later and tested as usual
    if (!wet.empty) {
      const m = new THREE.MeshStandardMaterial({ color: 0x2c6f96, roughness: 0.22, metalness: 0.35 });
      m.depthFunc = THREE.AlwaysDepth;
      mesh(wet.planarGeometry(40), m, 'water', -4.6);
    }
    if (!lawn.empty) {
      const m = grassMat.clone();
      if (look) m.color.copy(groundTint(look.park));
      else m.color.set(0xb9e39a);
      m.depthFunc = THREE.AlwaysDepth;
      mesh(lawn.planarGeometry(40), m, 'park', -4.7);
    }
  }

  const tPaint0 = performance.now();
  // ── lane paint
  /** terrain maps: the drawn road height under a painted point (its own height where the road is not there) */
  const onRoad = L.road
    ? (x: number, y: number, z: number): number => {
        const r = L.road!.at(x, y, z);
        return r === r && Math.abs(r - z) < 1.5 ? r : z;
      }
    : null;
  for (const m of map.marks ?? []) {
    const pts = dedupe(lift(m.pts ?? [], m.z));
    if (pts.length < 2) continue;
    const tb = m.color === 'yellow' ? b.yellow : b.white;
    if (m.style === 'double') {
      tb.strip(offsetLine(pts, 0.17), 0.12, Y.paint);
      tb.strip(offsetLine(pts, -0.17), 0.12, Y.paint);
    } else if (m.style === 'dashed') {
      tb.dashed(pts, 0.14, Y.paint, 3.0, 6.0);
    } else {
      tb.strip(pts, 0.14, Y.paint);
    }
  }
  for (const sl of map.stoplines ?? []) {
    if (!(sl.pts?.length >= 2)) continue;
    const z = Number(sl.z) || 0;
    if (onRoad) b.white.strip(drape(sl.pts, 2.5, (x, y) => onRoad(x, y, z)), 0.5, Y.paint);
    else b.white.strip(sl.pts, 0.5, Y.paint + z);
  }
  // unmarked (legal, unpainted) crossings at stop-sign / residential corners are not drawn
  for (const cw of map.crosswalks ?? []) {
    if (cw.marked === false) continue;
    const z = Number(cw.z) || 0;
    if (onRoad) zebra(b.white, cw.poly, Y.paint, (x, y) => onRoad(x, y, z));
    else zebra(b.white, cw.poly, Y.paint + z);
  }

  if (!b.road.empty) mesh(b.road.planarGeometry(14), roadMat(0xffffff, 1), 'road', -4);
  if (!b.bike.empty) mesh(b.bike.planarGeometry(14), roadMat(0x5fb48a, 2), 'bike', -3);
  if (!b.raised.empty) mesh(b.raised.planarGeometry(6), raisedTopMat(0x9aa0a8), 'sidewalk', -2);
  if (!b.roadE.empty) mesh(b.roadE.planarGeometry(14), roadMat(0xffffff, 1, STENCIL_DECK), 'road-deck', -4);
  if (!b.bikeE.empty) mesh(b.bikeE.planarGeometry(14), roadMat(0x5fb48a, 2, STENCIL_DECK), 'bike-deck', -3);
  if (!b.raisedE.empty) mesh(b.raisedE.planarGeometry(6), raisedTopMat(0x9aa0a8, STENCIL_DECK), 'sidewalk-deck', -2);
  if (T && L.road) {
    if (!L.soffit.empty) mesh(L.soffit.geometry(), new THREE.MeshStandardMaterial({ color: 0x7b8087, roughness: 0.95 }), 'deck-soffit');
    buildDecksTerrain(map, T, L.road, mesh, add);
  } else buildDecks(map, mesh, add);
  if (curb.length) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(curb, 3));
    g.computeVertexNormals();
    mesh(g, new THREE.MeshStandardMaterial({ color: 0x5d636b, roughness: 0.9, side: THREE.DoubleSide }), 'curbs');
  }
  if (!lip.empty) mesh(lip.planarGeometry(6), new THREE.MeshStandardMaterial({ color: 0x9ba1a9, roughness: 0.85 }), 'curb-lip');
  const paintMat = (c: number) => new THREE.MeshBasicMaterial({ color: c, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -6 });
  if (!b.white.empty) mesh(b.white.geometry(), paintMat(PALETTE.white), 'paint-white', -1);
  if (!b.yellow.empty) mesh(b.yellow.geometry(), paintMat(PALETTE.yellow), 'paint-yellow', -1);

  // ── street furniture and buildings
  const tA = performance.now();
  const r = rng(hash(map.name));
  const bldg = new PolyIndex(30);
  for (const b of map.buildings ?? []) {
    const pts: XY[] = [];
    for (let i = 1; i + 1 < b.length; i += 2) pts.push([b[i], b[i + 1]]);
    bldg.add(pts);
  }
  const dry = water.size ? (x: number, y: number) => L.covered(x, y) || water.inside(x, y) : L.covered;
  const nTrees = streetTrees(group, disposables, pieces, inter, drv, raised, roadPolys, r, dry, bldg, T, L.walk, parkPolys, parks, look);
  const nLights = streetLights(group, disposables, pieces, inter, r);
  if (map.signs?.length) signPosts(group, disposables, map.signs, !!T);
  const tB = performance.now();
  const nBuildings = buildings(group, disposables, map, raised, r, T, look);
  const tC = performance.now();

  for (const l of map.labels ?? []) {
    const lm = makeLabel(l, onRoad);
    if (lm) {
      group.add(lm);
      disposables.push(lm.geometry, lm.material as THREE.Material, (lm.material as THREE.MeshBasicMaterial).map!);
    }
  }

  const road = L.road;
  const walk = L.walk;
  return {
    group,
    sidewalks,
    groundAt: road && walk ? groundOn(road, walk) : groundFlat(raised, drv),
    surfaceAt: road && walk ? surfaceOn(road, walk) : null,
    terrain: T,
    stats: {
      buildings: nBuildings,
      trees: nTrees,
      lights: nLights,
      curbs: pieces.length,
      ms: Math.round(performance.now() - t0),
      msSurfaces: Math.round(tCurb0 - tSurf0),
      msCurbs: Math.round(tPaint0 - tCurb0),
      msPaint: Math.round(tA - tPaint0),
      msFurniture: Math.round(tB - tA),
      msBuildings: Math.round(tC - tB),
    },
    dispose: disposer(disposables),
  };
}

// These live out here, not inside buildMap: a function made in there would keep everything in there alive
// (the triangle soups, the polygon indexes — hundreds of MB on a whole city) for as long as the map is shown.
function groundOn(road: TriIndex, walk: TriIndex) {
  return (x: number, y: number, z = 0): number => {
    // on the carriageway the server's height stands; beside it, the drawn sidewalk top
    const rz = road.at(x, y, z);
    if (rz === rz && Math.abs(rz - z) < 0.75) return z;
    const wz = walk.at(x, y, z + Y.raised);
    return wz === wz && Math.abs(wz - z - Y.raised) < 0.75 ? wz : z;
  };
}

function groundFlat(raised: PolyIndex, drv: PolyIndex) {
  return (x: number, y: number, z = 0): number =>
    z > 0.05 ? z + Y.raised : raised.inside(x, y) && !drv.inside(x, y) ? Y.raised : 0;
}

function surfaceOn(road: TriIndex, walk: TriIndex) {
  return (x: number, y: number, hint: number): number => {
    const rz = road.at(x, y, hint);
    return rz === rz ? rz : walk.at(x, y, hint);
  };
}

function disposer(items: { dispose(): void }[]) {
  return (): void => {
    for (const d of items) d.dispose();
  };
}

/** a polyline cut into pieces of ≤ `step` m, every point given the height `zAt` finds under it */
function drape(pts: XY[], step: number, zAt: (x: number, y: number) => number): XY[] {
  const out: XY[] = [];
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    if (i > 0) {
      const p = pts[i - 1];
      const n = Math.max(1, Math.ceil(Math.hypot(a[0] - p[0], a[1] - p[1]) / step));
      for (let k = 1; k < n; k++) {
        const x = p[0] + ((a[0] - p[0]) * k) / n;
        const y = p[1] + ((a[1] - p[1]) * k) / n;
        out.push([x, y, zAt(x, y)]);
      }
    }
    out.push([a[0], a[1], zAt(a[0], a[1])]);
  }
  return out;
}

const _m = new THREE.Matrix4();
const _q = new THREE.Quaternion();
const _p = new THREE.Vector3();
const _s = new THREE.Vector3();
const _up = new THREE.Vector3(0, 1, 0);

function nearIntersection(inter: PolyIndex, x: number, y: number, d: number): boolean {
  return inter.inside(x, y) || inter.inside(x + d, y) || inter.inside(x - d, y) || inter.inside(x, y + d) || inter.inside(x, y - d);
}

/** low-poly street tree: trunk + two faceted crowns */
function treeGeometry(): THREE.BufferGeometry {
  const parts = [
    paint(new THREE.CylinderGeometry(0.11, 0.16, 2.4, 6).translate(0, 1.2, 0), 0x3b2d22),
    paint(new THREE.IcosahedronGeometry(1.25, 0).translate(0, 3.1, 0), 0x2a5034),
    paint(new THREE.IcosahedronGeometry(0.85, 0).translate(0.3, 3.95, 0.15), 0x33603e),
  ];
  const g = mergeGeometries(parts, false)!;
  parts.forEach((p) => p.dispose());
  return g;
}

/** one plant, trunk in its own colour, crown white so each one can be given its own leaf colour */
function plantGeometry(kind: Plant): THREE.BufferGeometry {
  const W = 0xffffff;
  const parts: THREE.BufferGeometry[] = [];
  if (kind === 'conifer') {
    parts.push(paint(new THREE.CylinderGeometry(0.12, 0.18, 1.4, 5).translate(0, 0.7, 0), 0x8a7a6c));
    parts.push(paint(new THREE.ConeGeometry(1.45, 2.6, 7).translate(0, 2.4, 0), W));
    parts.push(paint(new THREE.ConeGeometry(1.05, 2.2, 7).translate(0, 3.9, 0), W));
    parts.push(paint(new THREE.ConeGeometry(0.6, 1.7, 7).translate(0, 5.2, 0), W));
  } else if (kind === 'cactus') {
    parts.push(paint(new THREE.CylinderGeometry(0.2, 0.24, 3.0, 7).translate(0, 1.5, 0), W));
    parts.push(paint(new THREE.CylinderGeometry(0.13, 0.13, 0.7, 6).rotateZ(Math.PI / 2).translate(0.42, 1.5, 0), W));
    parts.push(paint(new THREE.CylinderGeometry(0.13, 0.13, 1.1, 6).translate(0.75, 2.0, 0), W));
    parts.push(paint(new THREE.CylinderGeometry(0.12, 0.12, 0.6, 6).rotateZ(Math.PI / 2).translate(-0.4, 1.1, 0), W));
    parts.push(paint(new THREE.CylinderGeometry(0.12, 0.12, 0.9, 6).translate(-0.68, 1.5, 0), W));
  } else if (kind === 'palm') {
    parts.push(paint(new THREE.CylinderGeometry(0.12, 0.19, 5.6, 6).translate(0, 2.8, 0), 0xb09a80));
    for (let i = 0; i < 7; i++) {
      const g = new THREE.ConeGeometry(0.34, 2.3, 4).scale(1, 1, 0.25).translate(0, 1.15, 0).rotateZ(-1.95).rotateY((i * Math.PI * 2) / 7);
      parts.push(paint(g.translate(0, 5.6, 0), W));
    }
  } else if (kind === 'shrub') {
    parts.push(paint(new THREE.IcosahedronGeometry(0.62, 0).scale(1, 0.7, 1).translate(0, 0.35, 0), W));
    parts.push(paint(new THREE.IcosahedronGeometry(0.42, 0).scale(1, 0.75, 1).translate(0.5, 0.25, 0.2), W));
  } else {
    parts.push(paint(new THREE.CylinderGeometry(0.11, 0.16, 2.4, 6).translate(0, 1.2, 0), 0x8a7060));
    parts.push(paint(new THREE.IcosahedronGeometry(1.35, 0).translate(0, 3.1, 0), W));
    parts.push(paint(new THREE.IcosahedronGeometry(0.9, 0).translate(0.3, 4.05, 0.15), W));
  }
  const flat = parts.map((p) => (p.index ? p.toNonIndexed() : p));
  const g = mergeGeometries(flat, false)!;
  for (const p of new Set([...parts, ...flat])) p.dispose();
  return g;
}

function plantBiome(group: THREE.Group, disposables: { dispose(): void }[], spots: [number, number, number][], look: BiomeLook, r: () => number): number {
  const total = look.plants.reduce((a, p) => a + p[1], 0);
  const by = new Map<Plant, [number, number, number][]>();
  for (const s of spots) {
    let k = r() * total;
    let kind = look.plants[0][0];
    for (const [p, w] of look.plants) {
      kind = p;
      k -= w;
      if (k <= 0) break;
    }
    const l = by.get(kind);
    if (l) l.push(s);
    else by.set(kind, [s]);
  }
  const c = new THREE.Color();
  for (const [kind, list] of by) {
    const geo = plantGeometry(kind);
    const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, flatShading: true });
    const im = new THREE.InstancedMesh(geo, mat, list.length);
    list.forEach(([x, y, z], i) => {
      const k = 0.75 + r() * 0.5;
      _p.set(x, z, -y);
      _q.setFromAxisAngle(_up, r() * Math.PI * 2);
      _s.set(k, k * (0.85 + r() * 0.35), k);
      im.setMatrixAt(i, _m.compose(_p, _q, _s));
      c.setHex(look.leaves[Math.floor(r() * look.leaves.length)]).multiplyScalar(0.85 + r() * 0.3);
      im.setColorAt(i, c);
    });
    im.name = `trees-${kind}`;
    im.frustumCulled = false;
    group.add(im);
    disposables.push(geo, mat, im);
  }
  return spots.length;
}

function streetTrees(
  group: THREE.Group,
  disposables: { dispose(): void }[],
  pieces: Piece[],
  inter: PolyIndex,
  drv: PolyIndex,
  raised: PolyIndex,
  roadPolys: XY[][],
  r: () => number,
  covered: (x: number, y: number) => boolean,
  bldg: PolyIndex,
  T: Terrain | null,
  walk: TriIndex | null,
  parkPolys: XY[][] = [],
  parks: PolyIndex | null = null,
  look: BiomeLook | null = null,
): number {
  const spots: [number, number, number][] = [];
  // parks: a loose stand of trees, kept off the pavement and a few metres inside the park's edge
  for (const poly of parkPolys) {
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (const p of poly) {
      x0 = Math.min(x0, p[0]);
      y0 = Math.min(y0, p[1]);
      x1 = Math.max(x1, p[0]);
      y1 = Math.max(y1, p[1]);
    }
    const step = 13;
    for (let x = x0; x <= x1; x += step) {
      for (let y = y0; y <= y1; y += step) {
        const px = x + (r() - 0.5) * step * 0.9;
        const py = y + (r() - 0.5) * step * 0.9;
        if (r() < 0.3 || !parks) continue;
        if (!parks.inside(px, py) || !parks.inside(px + 4, py) || !parks.inside(px - 4, py) || !parks.inside(px, py + 4) || !parks.inside(px, py - 4)) continue;
        if (drv.inside(px, py) || raised.inside(px, py) || covered(px, py)) continue;
        spots.push([px, py, Y.ground]);
      }
    }
  }
  let acc = 7;
  for (const p of pieces) {
    acc += p.len;
    if (acc < 22 || p.deck) continue;
    const x = p.x + p.nx * 2.0;
    const y = p.y + p.ny * 2.0;
    if (nearIntersection(inter, x, y, 9) || drv.inside(x, y) || !raised.inside(x, y)) continue;
    let z = p.z;
    if (walk) {
      // the sidewalk top under the trunk (2 m in from the kerb), which must be the kerb's own level
      const w = walk.at(x, y, p.z);
      if (!(Math.abs(w - p.z) < LEVEL)) continue;
      z = w;
    }
    acc = 0;
    spots.push([x, y, z]);
  }
  // sparse trees in the open ground along roads without sidewalks (highway verges)
  for (const poly of roadPolys) {
    const pts = ccw(poly);
    let a = r() * 40;
    forEdgePieces(pts, 6, (ax, ay, bx, by, nx, ny, len) => {
      a += len;
      if (a < 38) return;
      a = r() * 12;
      const off = 9 + r() * 22;
      const x = (ax + bx) / 2 + nx * off;
      const y = (ay + by) / 2 + ny * off;
      if (drv.inside(x, y) || raised.inside(x, y) || drv.inside(x - nx * 6, y - ny * 6) || covered(x, y)) return;
      if (bldg.size && (bldg.inside(x, y) || bldg.inside(x + 2, y) || bldg.inside(x - 2, y) || bldg.inside(x, y + 2) || bldg.inside(x, y - 2))) return;
      if (r() < (look ? 1 - Math.min(1, 0.65 * look.wild) : 0.35)) return;
      // on a slope the trunk is sunk a little so its downhill side still meets the ground
      spots.push([x, y, T ? T.at(x, y) - 0.12 : Y.ground]);
    });
  }
  if (!spots.length) return 0;
  if (look) return plantBiome(group, disposables, spots, look, r);
  const geo = treeGeometry();
  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, flatShading: true });
  const im = new THREE.InstancedMesh(geo, mat, spots.length);
  spots.forEach(([x, y, z], i) => {
    const k = 0.75 + r() * 0.4;
    _p.set(x, z, -y);
    _q.setFromAxisAngle(_up, r() * Math.PI * 2);
    _s.set(k, 0.85 + r() * 0.4, k);
    im.setMatrixAt(i, _m.compose(_p, _q, _s));
  });
  im.name = 'trees';
  im.frustumCulled = false;
  group.add(im);
  disposables.push(geo, mat, im);
  return spots.length;
}

/** stop signs (red octagon) and yield signs (white triangle) on a post at the kerb, facing the traffic they control */
function signPosts(group: THREE.Group, disposables: { dispose(): void }[], signs: NonNullable<MapData['signs']>, deep = false): number {
  // terrain maps: the post carries on 1.2 m below its foot, so it meets the ground wherever that is beside the kerb
  const post = () => (deep ? new THREE.CylinderGeometry(0.035, 0.045, 3.3, 5).translate(0, 0.45, 0) : new THREE.CylinderGeometry(0.035, 0.045, 2.1, 5).translate(0, 1.05, 0));
  const kinds: [string, THREE.BufferGeometry[]][] = [
    ['stop', [
      paint(post(), 0x7d848c),
      paint(new THREE.CylinderGeometry(0.4, 0.4, 0.035, 8).rotateY(Math.PI / 8).rotateZ(Math.PI / 2).translate(-0.05, 2.35, 0), 0xc4161c),
      paint(new THREE.BoxGeometry(0.02, 0.1, 0.5).translate(-0.075, 2.35, 0), 0xf4f4f4),
    ]],
    ['yield', [
      paint(post(), 0x7d848c),
      paint(new THREE.CylinderGeometry(0.46, 0.46, 0.035, 3).rotateY(Math.PI).rotateX(Math.PI).rotateZ(Math.PI / 2).translate(-0.05, 2.35, 0), 0xf4f4f4),
      paint(new THREE.CylinderGeometry(0.3, 0.3, 0.04, 3).rotateY(Math.PI).rotateX(Math.PI).rotateZ(Math.PI / 2).translate(-0.06, 2.35, 0), 0xc4161c),
    ]],
  ];
  let total = 0;
  for (const [kind, parts] of kinds) {
    const list = signs.filter((sg) => (kind === 'yield' ? sg.kind === 'yield' : sg.kind !== 'yield'));
    const geo = mergeGeometries(parts, false)!;
    parts.forEach((p) => p.dispose());
    if (!list.length) {
      geo.dispose();
      continue;
    }
    const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.1 });
    const mesh = new THREE.InstancedMesh(geo, mat, list.length);
    _s.set(1, 1, 1);
    list.forEach((sg, i) => {
      _q.setFromAxisAngle(_up, sg.h);
      _p.set(sg.x, Y.raised + (Number(sg.z) || 0), -sg.y);
      mesh.setMatrixAt(i, _m.compose(_p, _q, _s));
    });
    mesh.name = `signs-${kind}`;
    mesh.frustumCulled = false;
    group.add(mesh);
    disposables.push(geo, mat, mesh);
    total += list.length;
  }
  return total;
}

/** streetlight: pole + arm toward the road (+x) + head; the lamp and its light pool are separate instanced meshes */
function streetLights(group: THREE.Group, disposables: { dispose(): void }[], pieces: Piece[], inter: PolyIndex, r: () => number): number {
  const spots: [number, number, number, number, number][] = [];
  let acc = 20;
  for (const p of pieces) {
    acc += p.len;
    if (acc < 34 || p.deck) continue;
    const x = p.x + p.nx * 0.55;
    const y = p.y + p.ny * 0.55;
    if (nearIntersection(inter, x, y, 7)) continue;
    acc = r() * 4;
    // arm points back over the road (−n); the pole stands on the sidewalk top, the light pool lies along the kerb's slope
    spots.push([x, y, Math.atan2(-p.ny, -p.nx), p.z, p.slope]);
  }
  if (!spots.length) return 0;
  const parts = [
    paint(new THREE.CylinderGeometry(0.07, 0.11, 7.6, 6).translate(0, 3.8, 0), 0x4a5058),
    paint(new THREE.BoxGeometry(2.2, 0.09, 0.09).translate(1.05, 7.45, 0), 0x4a5058),
    paint(new THREE.BoxGeometry(0.7, 0.14, 0.32).translate(2.1, 7.38, 0), 0x2a2e34),
  ];
  const poleGeo = mergeGeometries(parts, false)!;
  parts.forEach((p) => p.dispose());
  const poleMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, metalness: 0.4 });
  const lampGeo = new THREE.BoxGeometry(0.56, 0.03, 0.24).translate(2.1, 7.3, 0);
  const lampMat = new THREE.MeshBasicMaterial({ color: 0xffd9a0, toneMapped: false });
  const poolGeo = new THREE.PlaneGeometry(13, 13).rotateX(-Math.PI / 2).translate(2.1, 0, 0);
  const poolMat = new THREE.MeshBasicMaterial({ map: poolTexture(), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0.55 });
  const n = spots.length;
  const poles = new THREE.InstancedMesh(poleGeo, poleMat, n);
  const lamps = new THREE.InstancedMesh(lampGeo, lampMat, n);
  const pools = new THREE.InstancedMesh(poolGeo, poolMat, n);
  _s.set(1, 1, 1);
  const tilt = new THREE.Quaternion();
  const xAxis = new THREE.Vector3(1, 0, 0);
  spots.forEach(([x, y, h, z, slope], i) => {
    _q.setFromAxisAngle(_up, h);
    _p.set(x, z, -y);
    _m.compose(_p, _q, _s);
    poles.setMatrixAt(i, _m);
    lamps.setMatrixAt(i, _m);
    _p.set(x, z + 0.03, -y);
    // the pool's local +z runs along the kerb: pitch it to the kerb's slope so it lies on a sloping street
    if (slope !== 0) _q.multiply(tilt.setFromAxisAngle(xAxis, -Math.atan(slope)));
    pools.setMatrixAt(i, _m.compose(_p, _q, _s));
  });
  for (const [m, name] of [
    [poles, 'streetlights'],
    [lamps, 'streetlight-lamps'],
    [pools, 'streetlight-pools'],
  ] as const) {
    m.name = name;
    m.frustumCulled = false;
    group.add(m);
  }
  pools.renderOrder = 2;
  disposables.push(poleGeo, poleMat, lampGeo, lampMat, poolGeo, poolMat, poles, lamps, pools);
  return n;
}

/**
 * Procedural city blocks: rasterise roads / sidewalks onto a coarse grid, then pack axis-aligned boxes into the
 * free cells that are close to a sidewalk (so the open highway countryside stays open). One merged mesh.
 */
/**
 * The city's real buildings: every footprint extruded to its height (walls + flat roof), one merged mesh.
 * The server has already kept every footprint clear of the roads and sidewalks.
 */
function realBuildings(group: THREE.Group, disposables: { dispose(): void }[], list: number[][], r: () => number, baseZ: number[] | null, T: Terrain | null, look: BiomeLook | null = null): number {
  const pos: number[] = [];
  const uv: number[] = [];
  const col: number[] = [];
  const tints = look?.walls ?? [0xa39c90, 0xb3ada2, 0x96705c, 0xbdb7ab, 0x868e97, 0xa8a092, 0x8f7a6a, 0x9aa0a6];
  const glass = [0x7388a0, 0x8194aa, 0x6a8098, 0x8c9eb2];
  const tc = new THREE.Color();
  const roof = new THREE.Color();
  const push = (x: number, y: number, z: number, u: number, v: number, cc: THREE.Color) => {
    pos.push(x, z, -y);
    uv.push(u, v);
    col.push(cc.r, cc.g, cc.b);
  };
  let count = 0;
  for (let bi = 0; bi < list.length; bi++) {
    const b = list[bi];
    const h = b[0];
    const n = (b.length - 1) >> 1;
    if (n < 3 || !(h > 0)) continue;
    const pts: XY[] = [];
    for (let i = 0; i < n; i++) pts.push([b[1 + 2 * i], b[2 + 2 * i]]);
    const pal = h > 45 ? glass : tints;
    tc.setHex(pal[Math.floor(r() * pal.length)]).multiplyScalar(0.85 + r() * 0.3);
    roof.copy(tc).multiplyScalar(0.55);
    let u = r();
    const v1 = h / 28;
    // terrain maps: the building stands at its base height (the ground under it when none is given) and its
    // walls carry on 3 m below that, so no gap shows on the downhill side
    let z0 = 0;
    let zb = 0;
    if (T) {
      const given = baseZ ? Number(baseZ[bi]) : NaN;
      if (Number.isFinite(given)) z0 = given;
      else {
        z0 = Infinity;
        for (const q of pts) z0 = Math.min(z0, T.at(q[0], q[1]));
      }
      zb = z0 - 3;
    }
    const z1 = z0 + h;
    const v0 = (zb - z0) / 28;
    for (let i = 0; i < n; i++) {
      const [ax, ay] = pts[i];
      const [bx, by] = pts[(i + 1) % n];
      const L = Math.hypot(bx - ax, by - ay);
      if (L < 0.05) continue;
      const u1 = u + L / 25.6;
      push(ax, ay, zb, u, v0, tc);
      push(bx, by, zb, u1, v0, tc);
      push(bx, by, z1, u1, v1, tc);
      push(ax, ay, zb, u, v0, tc);
      push(bx, by, z1, u1, v1, tc);
      push(ax, ay, z1, u, v1, tc);
      u = u1;
    }
    const faces = THREE.ShapeUtils.triangulateShape(pts.map((p) => new THREE.Vector2(p[0], p[1])), []);
    for (const f of faces) for (const k of f) push(pts[k][0], pts[k][1], z1, 0.003, 0.003, roof);
    count++;
  }
  if (!count) return 0;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.computeVertexNormals();
  g.computeBoundingSphere();
  const { map: fmap, emissive } = facadeTextures();
  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    map: fmap,
    emissiveMap: emissive,
    emissive: new THREE.Color(0xffc890),
    emissiveIntensity: 0.55,
    roughness: 0.8,
    metalness: 0.05,
    side: THREE.DoubleSide,
  });
  const m = new THREE.Mesh(g, mat);
  m.name = 'buildings';
  m.matrixAutoUpdate = false;
  group.add(m);
  disposables.push(g, mat);
  return count;
}

function buildings(group: THREE.Group, disposables: { dispose(): void }[], map: MapData, raised: PolyIndex, r: () => number, T: Terrain | null, look: BiomeLook | null = null): number {
  if (map.buildings?.length) return realBuildings(group, disposables, map.buildings, r, map.building_z ?? null, T, look);
  if (raised.size === 0) return 0;
  const [x0, y0, x1, y1] = map.bounds;
  const c = Math.max(2.5, Math.max(x1 - x0, y1 - y0) / 1400);
  const W = Math.ceil((x1 - x0) / c) + 1;
  const H = Math.ceil((y1 - y0) / c) + 1;
  if (W * H > 4e6) return 0;
  // 0 free, 1 occupied (road / sidewalk / median); scanline-rasterised per polygon (cell centres)
  const occ = new Uint8Array(W * H);
  const walk = new Uint8Array(W * H);
  const fill = (poly: XY[], isWalk: boolean) => {
    let py0 = Infinity;
    let py1 = -Infinity;
    for (const p of poly) {
      if (p[1] < py0) py0 = p[1];
      if (p[1] > py1) py1 = p[1];
    }
    const j0 = Math.max(0, Math.ceil((py0 - y0) / c - 0.5));
    const j1 = Math.min(H - 1, Math.floor((py1 - y0) / c - 0.5));
    const xs: number[] = [];
    for (let j = j0; j <= j1; j++) {
      const y = y0 + (j + 0.5) * c;
      xs.length = 0;
      for (let a = 0, bI = poly.length - 1; a < poly.length; bI = a++) {
        const [xa, ya] = poly[a];
        const [xb, yb] = poly[bI];
        if (ya > y !== yb > y) xs.push(xa + ((y - ya) * (xb - xa)) / (yb - ya));
      }
      xs.sort((u, v) => u - v);
      for (let k = 0; k + 1 < xs.length; k += 2) {
        const i0 = Math.max(0, Math.ceil((xs[k] - x0) / c - 0.5));
        const i1 = Math.min(W - 1, Math.floor((xs[k + 1] - x0) / c - 0.5));
        for (let i = i0; i <= i1; i++) {
          occ[j * W + i] = 1;
          if (isWalk) walk[j * W + i] = 1;
        }
      }
    }
  };
  for (const s of map.surfaces ?? []) {
    if (!s.poly || s.poly.length < 3 || s.kind === 'grass') continue;
    fill(s.poly, s.kind === 'sidewalk' || s.kind === 'median');
  }
  // chessboard distance (in cells) to the nearest occupied cell and to the nearest sidewalk cell
  const dist = (src: Uint8Array, cap: number): Uint16Array => {
    const d = new Uint16Array(W * H).fill(cap);
    const q: number[] = [];
    for (let k = 0; k < src.length; k++)
      if (src[k]) {
        d[k] = 0;
        q.push(k);
      }
    for (let h = 0; h < q.length; h++) {
      const k = q[h];
      const dk = d[k] + 1;
      if (dk >= cap) continue;
      const i = k % W;
      const j = (k - i) / W;
      for (let dj = -1; dj <= 1; dj++)
        for (let di = -1; di <= 1; di++) {
          const ii = i + di;
          const jj = j + dj;
          if (ii < 0 || jj < 0 || ii >= W || jj >= H) continue;
          const kk = jj * W + ii;
          if (d[kk] > dk) {
            d[kk] = dk;
            q.push(kk);
          }
        }
    }
    return d;
  };
  const near = Math.ceil(34 / c);
  const dWalk = dist(walk, near + 1);
  const dOcc = dist(occ, 4);
  const margin = Math.max(1, Math.round(1.5 / c));
  const ok = (k: number) => dOcc[k] >= margin && dWalk[k] <= near;
  const used = new Uint8Array(W * H);

  const pos: number[] = [];
  const uv: number[] = [];
  const col: number[] = [];
  const tints = [0x4b525d, 0x565c66, 0x5d5a57, 0x48505a, 0x616770, 0x52575e, 0x5a6068];
  const tc = new THREE.Color();
  const roof = new THREE.Color();
  let count = 0;
  const push = (x: number, y: number, z: number, u: number, v: number, cc: THREE.Color) => {
    pos.push(x, z, -y);
    uv.push(u, v);
    col.push(cc.r, cc.g, cc.b);
  };
  /** base height of the box being built (terrain maps: the lowest ground under its corners) */
  let z0 = 0;
  const quadV = (ax: number, ay: number, bx: number, by: number, h: number, u0: number, cc: THREE.Color) => {
    const L = Math.hypot(bx - ax, by - ay);
    const u1 = u0 + L / 25.6;
    const v1 = h / 28;
    const zb = T ? z0 - 3 : 0;
    const v0 = T ? -3 / 28 : 0;
    push(ax, ay, zb, u0, v0, cc);
    push(bx, by, zb, u1, v0, cc);
    push(bx, by, z0 + h, u1, v1, cc);
    push(ax, ay, zb, u0, v0, cc);
    push(bx, by, z0 + h, u1, v1, cc);
    push(ax, ay, z0 + h, u0, v1, cc);
    return u1;
  };
  const MAX = 2500;
  for (let j = 0; j < H && count < MAX; j++) {
    for (let i = 0; i < W && count < MAX; i++) {
      const k = j * W + i;
      if (used[k] || !ok(k)) continue;
      // try a random footprint, shrinking until it fits
      let fw = Math.round((10 + r() * 22) / c);
      let fh = Math.round((10 + r() * 22) / c);
      const fits = (w: number, h: number) => {
        if (i + w > W || j + h > H) return false;
        for (let jj = j; jj < j + h; jj++) for (let ii = i; ii < i + w; ii++) if (used[jj * W + ii] || !ok(jj * W + ii)) return false;
        return true;
      };
      const minC = Math.max(2, Math.round(6 / c));
      while ((fw >= minC || fh >= minC) && !fits(fw, fh)) {
        if (fw >= fh) fw--;
        else fh--;
      }
      if (fw < minC || fh < minC || !fits(fw, fh)) {
        used[k] = 1;
        continue;
      }
      // reserve the footprint plus a 1-cell alley
      for (let jj = j; jj < Math.min(H, j + fh + 1); jj++) for (let ii = i; ii < Math.min(W, i + fw + 1); ii++) used[jj * W + ii] = 1;
      const ax = x0 + i * c + 0.6;
      const ay = y0 + j * c + 0.6;
      const bx = x0 + (i + fw) * c - 0.6;
      const by = y0 + (j + fh) * c - 0.6;
      const t = r();
      const h = 7 + t * t * 46 + (fw * fh * c * c > 500 ? 6 : 0);
      tc.setHex(tints[Math.floor(r() * tints.length)]).multiplyScalar(0.85 + r() * 0.3);
      roof.copy(tc).multiplyScalar(0.55);
      z0 = T ? Math.min(T.at(ax, ay), T.at(bx, ay), T.at(bx, by), T.at(ax, by)) : 0;
      // walls (CCW seen from above: outward faces)
      let u = r();
      u = quadV(ax, ay, bx, ay, h, u, tc);
      u = quadV(bx, ay, bx, by, h, u, tc);
      u = quadV(bx, by, ax, by, h, u, tc);
      quadV(ax, by, ax, ay, h, u, tc);
      // roof (samples a plain wall corner of the facade texture)
      const zr = z0 + h;
      push(ax, ay, zr, 0.003, 0.003, roof);
      push(bx, ay, zr, 0.003, 0.003, roof);
      push(bx, by, zr, 0.003, 0.003, roof);
      push(ax, ay, zr, 0.003, 0.003, roof);
      push(bx, by, zr, 0.003, 0.003, roof);
      push(ax, by, zr, 0.003, 0.003, roof);
      count++;
    }
  }
  if (!count) return 0;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.computeVertexNormals();
  g.computeBoundingSphere();
  const { map: fmap, emissive } = facadeTextures();
  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    map: fmap,
    emissiveMap: emissive,
    emissive: new THREE.Color(0xffc890),
    emissiveIntensity: 0.55,
    roughness: 0.8,
    metalness: 0.05,
    side: THREE.DoubleSide,
  });
  const m = new THREE.Mesh(g, mat);
  m.name = 'buildings';
  m.matrixAutoUpdate = false;
  group.add(m);
  disposables.push(g, mat);
  return count;
}

/**
 * Continental crosswalk: bars parallel to traffic, spaced across the crossing. With `zAt` (terrain maps) every
 * bar corner takes the height of the road under it, so the crossing lies on a sloping or crowned street.
 */
function zebra(tb: TriBuilder, poly: XY[], y: number = Y.paint, zAt?: (x: number, y: number) => number): void {
  if (!poly || poly.length < 4) return;
  const [p0, p1, , p3] = poly;
  const e1: XY = [p1[0] - p0[0], p1[1] - p0[1]];
  const e3: XY = [p3[0] - p0[0], p3[1] - p0[1]];
  const l1 = Math.hypot(e1[0], e1[1]);
  const l3 = Math.hypot(e3[0], e3[1]);
  if (l1 < 0.1 || l3 < 0.1) return;
  // long edge = the crossing direction; bars repeat along it
  const [eL, lL, eS, lS] = l1 >= l3 ? [e1, l1, e3, l3] : [e3, l3, e1, l1];
  const uL: XY = [eL[0] / lL, eL[1] / lL];
  const uS: XY = [eS[0] / lS, eS[1] / lS];
  const bar = 0.6;
  const pitch = 1.2;
  const n = Math.floor((lL - 0.3) / pitch);
  const start = (lL - (n * pitch - (pitch - bar))) / 2;
  const P = (a: number, s: number): XY => {
    const px = p0[0] + uL[0] * a + uS[0] * s;
    const py = p0[1] + uL[1] * a + uS[1] * s;
    return zAt ? [px, py, zAt(px, py)] : [px, py];
  };
  for (let i = 0; i < n; i++) {
    const a = start + i * pitch;
    tb.quad(P(a, 0.15), P(a + bar, 0.15), P(a + bar, lS - 0.15), P(a, lS - 0.15), y);
  }
}

function makeLabel(l: Label, onRoad: ((x: number, y: number, z: number) => number) | null = null): THREE.Mesh | null {
  if (!l.text) return null;
  const font = '600 64px "Inter", "SF Pro Display", system-ui, sans-serif';
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  if (!ctx) return null;
  ctx.font = font;
  const text = l.text.toUpperCase();
  const w = Math.ceil(ctx.measureText(text).width + 40);
  c.width = w;
  c.height = 96;
  ctx.font = font;
  ctx.fillStyle = PALETTE.label;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  ctx.letterSpacing = '6px';
  ctx.fillText(text, w / 2, 50);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  const hM = 2.4;
  const geo = new THREE.PlaneGeometry((hM * w) / 96, hM).rotateX(-Math.PI / 2);
  const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, opacity: 0.7, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -8 });
  const mesh = new THREE.Mesh(geo, mat);
  // keep text upright in a north-up view
  let h = l.heading ?? 0;
  while (h > Math.PI / 2 + 1e-3) h -= Math.PI;
  while (h <= -Math.PI / 2 + 1e-3) h += Math.PI;
  const lz = Number(l.z) || 0;
  if (onRoad) {
    // terrain maps: lay the name along the street's slope (heights of the road a few metres either way)
    const half = Math.min(8, (hM * w) / 96 / 2);
    const dx = Math.cos(h) * half;
    const dy = Math.sin(h) * half;
    const za = onRoad(l.x - dx, l.y - dy, lz);
    const zb = onRoad(l.x + dx, l.y + dy, lz);
    mesh.position.set(l.x, Y.label + (za + zb) / 2, -l.y);
    mesh.rotation.set(0, h, Math.atan2(zb - za, 2 * half));
  } else {
    mesh.position.set(l.x, Y.label + lz, -l.y);
    mesh.rotation.y = h;
  }
  mesh.renderOrder = 2;
  mesh.name = `label:${l.text}`;
  return mesh;
}

/**
 * Bridge decks: a concrete fascia under each deck edge (down to the ground on low ramps), a parapet
 * along it, and piers under the deck.
 */
function buildDecks(map: MapData, mesh: (geo: THREE.BufferGeometry, mat: THREE.Material, name: string, order?: number) => THREE.Mesh, add: (obj: THREE.InstancedMesh, name: string) => unknown): void {
  const fascia: number[] = [];
  const rail: number[] = [];
  const DECK = 1.3;
  // embankment (solid to the ground) on low ramps, a 1.3 m deck once well up; continuous in between
  const bottom = (z: number) => Math.max(Y.ground, Math.min(z - DECK, 2.5 * (z - 3.5)));
  for (const d of map.decks ?? []) {
    const pts = d.pts ?? [];
    const z = d.z ?? [];
    for (let i = 0; i + 1 < pts.length && i + 1 < z.length; i++) {
      const a = pts[i];
      const c = pts[i + 1];
      const za = z[i];
      const zc = z[i + 1];
      if (Math.max(za, zc) < 0.4) continue;
      const ba = bottom(za);
      const bc = bottom(zc);
      fascia.push(a[0], ba, -a[1], c[0], bc, -c[1], c[0], zc + Y.raised, -c[1], a[0], ba, -a[1], c[0], zc + Y.raised, -c[1], a[0], za + Y.raised, -a[1]);
      if (Math.max(za, zc) > 1.2) {
        const ta = za + Y.raised;
        const tc = zc + Y.raised;
        rail.push(a[0], ta, -a[1], c[0], tc, -c[1], c[0], tc + 0.85, -c[1], a[0], ta, -a[1], c[0], tc + 0.85, -c[1], a[0], ta + 0.85, -a[1]);
      }
    }
  }
  const wallMesh = (pos: number[], color: number, name: string) => {
    if (!pos.length) return;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.computeVertexNormals();
    g.computeBoundingSphere();
    mesh(g, new THREE.MeshStandardMaterial({ color, roughness: 0.9, side: THREE.DoubleSide }), name);
  };
  wallMesh(fascia, 0x868b92, 'deck-fascia');
  wallMesh(rail, 0xb3b7bd, 'deck-parapet');
  const piers = (map.piers ?? []).filter((p) => p.length >= 5 && p[2] > DECK + 2.2);
  if (!piers.length) return;
  // wall pier: ~1.1 m thick along the road, half the deck wide, ground to deck underside
  const geo = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
  const mat = new THREE.MeshStandardMaterial({ color: 0x8f949a, roughness: 0.9 });
  const im = new THREE.InstancedMesh(geo, mat, piers.length);
  const q = new THREE.Quaternion();
  const up = new THREE.Vector3(0, 1, 0);
  const pos = new THREE.Vector3();
  const sc = new THREE.Vector3();
  const M = new THREE.Matrix4();
  piers.forEach(([x, y, z, w, h], i) => {
    pos.set(x, Y.ground, -y);
    q.setFromAxisAngle(up, h);
    sc.set(1.1, z - DECK - Y.ground, Math.max(1.6, w * 0.5));
    im.setMatrixAt(i, M.compose(pos, q, sc));
  });
  im.computeBoundingSphere();
  add(im, 'piers');
}

/**
 * Structures on a terrain map (`map.decks` holds the edges of real bridges / viaducts / ramps on structure
 * only): a parapet along each edge and a deck-depth fascia under it. Where the deck is low over the ground
 * (an abutment) the gap is closed down to the ground, never below it; in between, the closure tapers up to
 * the deck's underside. Piers stand on the ground and stop at the soffit. Nothing is drawn anywhere else.
 */
function buildDecksTerrain(
  map: MapData,
  T: Terrain,
  road: TriIndex,
  mesh: (geo: THREE.BufferGeometry, mat: THREE.Material, name: string, order?: number) => THREE.Mesh,
  add: (obj: THREE.InstancedMesh, name: string) => unknown,
): void {
  const fascia: number[] = [];
  const rail: number[] = [];
  /** bottom of the wall under a deck edge at height z over ground g: the ground while the deck is low, the soffit once it is up */
  const bottom = (z: number, g: number): number => {
    const c = z - g;
    const up = Math.min(c - DECK, 2.5 * (c - 2.5));
    return up > 0 ? g + up : g - 0.04;
  };
  for (const d of map.decks ?? []) {
    const pts = d.pts ?? [];
    const z = d.z ?? [];
    for (let i = 0; i + 1 < pts.length && i + 1 < z.length; i++) {
      const a = pts[i];
      const c = pts[i + 1];
      const L = Math.hypot(c[0] - a[0], c[1] - a[1]);
      if (L < 0.02) continue;
      const n = Math.max(1, Math.ceil(L / 4));
      let px = a[0];
      let py = a[1];
      let pz = z[i];
      let pb = bottom(pz, T.at(px, py));
      for (let k = 1; k <= n; k++) {
        const t = k / n;
        const qx = a[0] + (c[0] - a[0]) * t;
        const qy = a[1] + (c[1] - a[1]) * t;
        const qz = z[i] + (z[i + 1] - z[i]) * t;
        const qb = bottom(qz, T.at(qx, qy));
        const ta = pz + Y.raised;
        const tc = qz + Y.raised;
        wallQ(fascia, px, py, qx, qy, Math.min(pb, ta), Math.min(qb, tc), ta, tc);
        wallQ(rail, px, py, qx, qy, ta, tc, ta + 0.85, tc + 0.85);
        px = qx;
        py = qy;
        pz = qz;
        pb = qb;
      }
    }
  }
  const wallMesh = (pos: number[], color: number, name: string) => {
    if (!pos.length) return;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.computeVertexNormals();
    g.computeBoundingSphere();
    mesh(g, new THREE.MeshStandardMaterial({ color, roughness: 0.9, side: THREE.DoubleSide }), name);
  };
  wallMesh(fascia, 0x868b92, 'deck-fascia');
  wallMesh(rail, 0xb3b7bd, 'deck-parapet');
  // piers: [x, y, deck z, deck width, heading, ground z]; from the ground to the soffit of the deck drawn above
  const list: [number, number, number, number, number, number][] = [];
  for (const p of map.piers ?? []) {
    if (p.length < 5) continue;
    const given = p.length > 5 && Number.isFinite(p[5]) ? p[5] : 0;
    const ground = Math.min(given, T.at(p[0], p[1]));
    const rz = road.at(p[0], p[1], p[2]);
    const top = (rz === rz && Math.abs(rz - p[2]) < 2 ? rz : p[2]) - DECK;
    if (top - ground > 1.0) list.push([p[0], p[1], ground, top, p[3], p[4]]);
  }
  if (!list.length) return;
  // wall pier: ~1.1 m thick along the road, half the deck wide
  const geo = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
  const mat = new THREE.MeshStandardMaterial({ color: 0x8f949a, roughness: 0.9 });
  const im = new THREE.InstancedMesh(geo, mat, list.length);
  const q = new THREE.Quaternion();
  const up = new THREE.Vector3(0, 1, 0);
  const pos = new THREE.Vector3();
  const sc = new THREE.Vector3();
  const M = new THREE.Matrix4();
  list.forEach(([x, y, ground, top, w, h], i) => {
    pos.set(x, ground - 0.6, -y);
    q.setFromAxisAngle(up, h);
    sc.set(1.1, top - ground + 0.6, Math.max(1.6, w * 0.5));
    im.setMatrixAt(i, M.compose(pos, q, sc));
  });
  im.computeBoundingSphere();
  add(im, 'piers');
}
