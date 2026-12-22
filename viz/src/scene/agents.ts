import * as THREE from 'three';
import type { AgentRec, Pose, Timeline } from '../frames';
import { F_BLINK_L, F_BLINK_R, F_BRAKE, F_CRASHED, F_ERRATIC_ANY, F_WARN, KINDS, K_ANIMAL, isPedKind, K_CHILD, K_DEBRIS, K_PED, WARN_NAMES, lerpPose } from '../frames';
import type { AgentId } from '../types';
import { L_BOTH, L_CAMS, L_MAIN } from './layers';
import {
  NOMINAL,
  animalGeometry,
  bikeGeometry,
  busGeometry,
  carGeometry,
  childGeometry,
  dashedOutlineGeometry,
  debrisGeometry,
  pedGeometry,
  radialTexture,
  truckGeometry,
} from './models';
import { PALETTE } from './palette';

type Kind = keyof typeof NOMINAL;
const MAX_LABELS = 16;

/** label styles: blue (focus), red (warn / wrong-way / crashed), orange (erratic family), grey (occluded) */
const S_FOCUS = 0;
const S_WARN = 1;
const S_ERRATIC = 2;
const S_GHOST = 3;
const LABEL_BG = ['rgba(14,40,80,0.85)', 'rgba(120,20,16,0.88)', 'rgba(150,78,0,0.9)', 'rgba(40,44,52,0.85)'];

export interface AgentPose extends Pose {
  kind: number;
  flags: number;
  stamp: number;
  /** footprint and model height (m), for camera bounding boxes */
  l: number;
  w: number;
  ht: number;
  /** perceived by the car (tracked = visible or coasting) */
  tracked: boolean;
}

interface LabelSlot {
  key: AgentId;
  x: number;
  y: number;
  h: number;
  style: number;
  kind: number;
  flags: number;
  occluded: boolean;
}

/** an agent whose kind is scaled to its l × w (vehicles, debris); others use fixed-size models */
const scaled = (k: number) => k <= 2 || k === K_DEBRIS;

/** Growable InstancedMesh wrapper. */
class Pool {
  mesh: THREE.InstancedMesh;
  n = 0;
  private cap: number;

  constructor(
    private geo: THREE.BufferGeometry,
    private mat: THREE.Material,
    private parent: THREE.Object3D,
    cap: number,
    private colored: boolean,
    private name: string,
    private layer: number = L_BOTH,
  ) {
    this.cap = cap;
    this.mesh = this.make(cap);
  }

  private make(cap: number): THREE.InstancedMesh {
    const m = new THREE.InstancedMesh(this.geo, this.mat, cap);
    m.name = this.name;
    m.frustumCulled = false;
    m.count = 0;
    m.visible = false;
    m.layers.set(this.layer);
    m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    if (this.colored) {
      m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(cap * 3).fill(1), 3);
      m.instanceColor.setUsage(THREE.DynamicDrawUsage);
    }
    this.parent.add(m);
    return m;
  }

  begin(): void {
    this.n = 0;
  }

  push(m: THREE.Matrix4, c?: THREE.Color): void {
    if (this.n >= this.cap) this.grow();
    this.mesh.setMatrixAt(this.n, m);
    if (c && this.colored) this.mesh.setColorAt(this.n, c);
    this.n++;
  }

  end(): void {
    const m = this.mesh;
    m.visible = this.n > 0;
    if (this.n === 0 && m.count === 0) return;
    m.count = this.n;
    m.instanceMatrix.clearUpdateRanges();
    m.instanceMatrix.addUpdateRange(0, this.n * 16);
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) {
      m.instanceColor.clearUpdateRanges();
      m.instanceColor.addUpdateRange(0, this.n * 3);
      m.instanceColor.needsUpdate = true;
    }
  }

  private grow(): void {
    const old = this.mesh;
    this.cap *= 2;
    const m = this.make(this.cap);
    (m.instanceMatrix.array as Float32Array).set(old.instanceMatrix.array as Float32Array);
    if (old.instanceColor && m.instanceColor) (m.instanceColor.array as Float32Array).set(old.instanceColor.array as Float32Array);
    this.parent.remove(old);
    old.dispose();
    this.mesh = m;
  }

  dispose(): void {
    this.parent.remove(this.mesh);
    this.mesh.dispose();
  }
}

interface IdLabel {
  sprite: THREE.Sprite;
  text: string;
  style: number;
}

/**
 * All non-ego agents: one InstancedMesh per kind (merged multi-part low-poly model with vertex colours),
 * plus instanced brake lights, focus/warning rings and blob shadows. Poses come from the shared Timeline
 * (sim-time interpolation), and the per-frame path allocates nothing.
 *
 * Perception (v1.2): agents the car tracks are drawn normally (coasting ones dimmed); agents it does not
 * perceive are drawn ghosted in the main view (translucent grey + dashed footprint) and solid in the ego's
 * camera views (they are physically there, the car just doesn't see them).
 */
export class AgentLayer {
  readonly group = new THREE.Group();
  /** latest interpolated poses, by id (minimap, camera boxes, diagnostics); pose objects are reused */
  readonly poses = new Map<AgentId, AgentPose>();
  /** surface height under a point (sidewalks are raised); pedestrians stand on it */
  groundAt: (x: number, y: number) => number = () => 0;
  /** counts for the HUD (main-view perception) */
  seeing = 0;
  hidden = 0;
  private bodies: Pool[];
  private ghosts: Pool[];
  private camBodies: Pool[];
  private outlines: Pool[];
  private brakes: Pool;
  private blinkL: Pool;
  private blinkR: Pool;
  private rings: Pool;
  private shadows: Pool;
  private labels: IdLabel[] = [];
  private labelTex = new Map<string, THREE.CanvasTexture>();
  private labelText = new Map<AgentId, { f: number; k: number; o: boolean; s: string }>();
  private slots: LabelSlot[] = [];
  private occSlots: LabelSlot[] = [];
  private disposables: { dispose(): void }[] = [];
  private stamp = 0;
  private lastSeq = -1;

  private m = new THREE.Matrix4();
  private q = new THREE.Quaternion();
  private p = new THREE.Vector3();
  private s = new THREE.Vector3();
  private up = new THREE.Vector3(0, 1, 0);
  private tmpPose: Pose = { x: 0, y: 0, h: 0 };
  private cWhite = new THREE.Color(1, 1, 1);
  private cCoast = new THREE.Color(0.5, 0.53, 0.58);
  private cFocus = new THREE.Color(0.62, 0.95, 1.9);
  private cWarn = new THREE.Color(1.9, 0.5, 0.42);
  private cErratic = new THREE.Color(1.9, 1.05, 0.3);
  private cCrash = new THREE.Color(2.6, 0.18, 0.14);
  private cRingFocus = new THREE.Color(PALETTE.focus);
  private cRingWarn = new THREE.Color(PALETTE.warn);
  private cRingErratic = new THREE.Color(PALETTE.erratic);
  private cRingCrash = new THREE.Color(0xff1a10);

  constructor() {
    this.group.name = 'agents';
    const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.5, metalness: 0.15 });
    const ghostMat = new THREE.MeshBasicMaterial({ color: PALETTE.ghost, transparent: true, opacity: 0.22, depthWrite: false });
    const outlineMat = new THREE.MeshBasicMaterial({ color: PALETTE.ghost, transparent: true, opacity: 0.75, depthWrite: false, side: THREE.DoubleSide });
    this.disposables.push(mat, ghostMat, outlineMat);
    const geos: Record<Kind, THREE.BufferGeometry> = {
      car: carGeometry(PALETTE.car),
      truck: truckGeometry(PALETTE.truck),
      bus: busGeometry(PALETTE.bus),
      bike: bikeGeometry(PALETTE.bike),
      ped: pedGeometry(PALETTE.ped),
      debris: debrisGeometry(PALETTE.debris),
      child: childGeometry(PALETTE.ped),
      animal: animalGeometry(PALETTE.animal),
    };
    const outlineGeos = KINDS.map((k) => {
      const n = NOMINAL[k];
      const ped = k === 'ped' || k === 'child';
      return dashedOutlineGeometry(ped ? 0.6 : n.l, ped ? 0.6 : n.w, ped ? 0.25 : 0.35, ped ? 0.3 : 0.5, ped ? 0.22 : 0.32);
    });
    this.disposables.push(...Object.values(geos), ...outlineGeos);
    const cap = (k: string) => (k === 'car' ? 256 : 48);
    this.bodies = KINDS.map((k) => new Pool(geos[k], mat, this.group, cap(k), true, `agents:${k}`, L_BOTH));
    this.ghosts = KINDS.map((k) => new Pool(geos[k], ghostMat, this.group, cap(k), false, `agents:ghost:${k}`, L_MAIN));
    this.camBodies = KINDS.map((k) => new Pool(geos[k], mat, this.group, 32, true, `agents:cam:${k}`, L_CAMS));
    this.outlines = KINDS.map((k, i) => new Pool(outlineGeos[i], outlineMat, this.group, cap(k), false, `agents:outline:${k}`, L_MAIN));
    for (const p of this.ghosts) p.mesh.renderOrder = 4;
    for (const p of this.outlines) p.mesh.renderOrder = 4;

    // brake lights, normalized to a 1x1 footprint and scaled by l, w per instance
    const brakeGeo = new THREE.BoxGeometry(0.02, 0.13, 0.2);
    const bl = brakeGeo.clone().translate(-0.505, 0.86, 0.33);
    const br = brakeGeo.clone().translate(-0.505, 0.86, -0.33);
    const brake = mergeTwo(bl, br);
    brakeGeo.dispose();
    const brakeMat = new THREE.MeshBasicMaterial({ color: 0xff2020, toneMapped: false });
    this.brakes = new Pool(brake, brakeMat, this.group, 128, false, 'agents:brakes');
    // turn signals (front + rear corner lamps on one side), same 1x1 normalised footprint; left = -z
    const lampGeo = new THREE.BoxGeometry(0.05, 0.1, 0.09);
    const lampL = mergeTwo(lampGeo.clone().translate(0.5, 0.8, -0.47), lampGeo.clone().translate(-0.505, 0.86, -0.47));
    const lampR = mergeTwo(lampGeo.clone().translate(0.5, 0.8, 0.47), lampGeo.clone().translate(-0.505, 0.86, 0.47));
    lampGeo.dispose();
    const amber = new THREE.MeshBasicMaterial({ color: 0xffa31a, toneMapped: false });
    this.blinkL = new Pool(lampL, amber, this.group, 64, false, 'agents:blinkL');
    this.blinkR = new Pool(lampR, amber, this.group, 64, false, 'agents:blinkR');
    this.disposables.push(lampL, lampR, amber);

    const ringGeo = new THREE.RingGeometry(0.86, 1.0, 48).rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.95, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false });
    this.rings = new Pool(ringGeo, ringMat, this.group, 32, true, 'agents:rings', L_MAIN);

    const shadowTex = radialTexture('rgba(0,0,0,0.75)', 'rgba(0,0,0,0)');
    const shadowGeo = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
    const shadowMat = new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false });
    this.shadows = new Pool(shadowGeo, shadowMat, this.group, 256, false, 'agents:shadows');
    this.shadows.mesh.renderOrder = 3;
    this.disposables.push(brake, brakeMat, ringGeo, ringMat, shadowTex, shadowGeo, shadowMat);
    const slot = (): LabelSlot => ({ key: 0, x: 0, y: 0, h: 0, style: 0, kind: 0, flags: 0, occluded: false });
    for (let i = 0; i < MAX_LABELS; i++) {
      this.slots.push(slot());
      this.occSlots.push(slot());
    }
  }

  update(tl: Timeline, showLabels: boolean, timeS: number): void {
    const a = tl.a;
    const b = tl.b;
    if (!a || !b) return;
    const alpha = a === b ? 1 : tl.alpha;
    const shown = tl.shown;
    const focus = shown?.focus;
    const per = shown?.perception;
    // no perception block, or ground-truth mode: everything counts as perceived
    const perOn = !!per && per.on && per.mode !== 'truth';
    const stamp = ++this.stamp;
    for (let k = 0; k < this.bodies.length; k++) {
      this.bodies[k].begin();
      this.ghosts[k].begin();
      this.camBodies[k].begin();
      this.outlines[k].begin();
    }
    this.brakes.begin();
    this.blinkL.begin();
    this.blinkR.begin();
    const blinkOn = timeS % 0.66 < 0.36;
    this.rings.begin();
    this.shadows.begin();
    let nLabels = 0;
    let nOcc = 0;
    const pulse = 1 + 0.18 * Math.sin(timeS * 9);

    const list = b.list;
    for (let i = 0; i < list.length; i++) {
      const cur = list[i];
      const prev = a === b ? undefined : a.agents.get(cur.key);
      const pose = prev ? lerpPose(prev.x, prev.y, prev.h, cur.x, cur.y, cur.h, alpha, this.tmpPose, prev.z, cur.z) : this.setPose(cur);
      // flags / kind follow the frame nearest in time
      const src: AgentRec = prev && alpha < 0.5 ? prev : cur;
      const flags = src.flags;
      const kindIdx = cur.kind;
      const kind = KINDS[kindIdx];
      const nom = NOMINAL[kind];
      const isScaled = scaled(kindIdx);
      const l = isScaled ? positive(cur.l, nom.l) : nom.l;
      const w = isScaled ? positive(cur.w, nom.w) : nom.w;
      const vehicle = kindIdx <= 2;

      const tracked = !perOn || per!.tracked.has(cur.key);
      const visible = !perOn || per!.visible.has(cur.key);
      const occluded = perOn && per!.occluded.has(cur.key);

      let ap = this.poses.get(cur.key);
      if (!ap) {
        ap = { x: 0, y: 0, h: 0, kind: 0, flags: 0, stamp: 0, l: 0, w: 0, ht: 0, tracked: true };
        this.poses.set(cur.key, ap);
      }
      ap.x = pose.x;
      ap.y = pose.y;
      ap.h = pose.h;
      ap.z = pose.z ?? 0;
      ap.kind = kindIdx;
      ap.flags = flags;
      ap.stamp = stamp;
      ap.l = l;
      ap.w = w;
      ap.ht = nom.h;
      ap.tracked = tracked;

      const crashed = (flags & F_CRASHED) !== 0;
      const warn = (flags & F_WARN) !== 0;
      const erratic = (flags & F_ERRATIC_ANY) !== 0;
      const isFocus = focus ? focus.has(cur.key) : false;

      // height: the bridge deck / ramp the agent is on (server), peds on the ground step up onto sidewalks
      const pz = pose.z ?? 0;
      const gy = isPedKind(kindIdx) ? (pz > 0.05 ? pz + 0.14 : this.groundAt(pose.x, pose.y)) : pz;
      this.p.set(pose.x, gy, -pose.y);
      this.q.setFromAxisAngle(this.up, pose.h);
      if (isScaled) this.s.set(clamp(l / nom.l, 0.3, 3), 1, clamp(w / nom.w, 0.4, 3));
      else this.s.set(1, 1, 1);
      this.m.compose(this.p, this.q, this.s);
      if (tracked) {
        const c = crashed ? this.cCrash : warn ? this.cWarn : erratic ? this.cErratic : isFocus ? this.cFocus : visible ? this.cWhite : this.cCoast;
        this.bodies[kindIdx].push(this.m, c);
      } else {
        this.ghosts[kindIdx].push(this.m);
        this.camBodies[kindIdx].push(this.m, this.cWhite);
        this.p.y = gy + 0.035;
        this.m.compose(this.p, this.q, this.s);
        this.outlines[kindIdx].push(this.m);
      }

      // shadow (perceived agents only; a ghost has no weight)
      if (tracked) {
        this.p.y = gy + 0.02;
        this.s.set(isScaled ? l * 1.18 : kindIdx === K_ANIMAL ? 1.6 : 0.95, 1, isScaled ? w * 1.5 : kindIdx === K_ANIMAL ? 0.7 : 0.95);
        this.m.compose(this.p, this.q, this.s);
        this.shadows.push(this.m);
      }

      if (tracked && vehicle && (flags & F_BRAKE) !== 0) {
        this.p.y = gy;
        this.s.set(l, kindIdx === 0 ? 1 : 1.1, w);
        this.m.compose(this.p, this.q, this.s);
        this.brakes.push(this.m);
      }
      if (tracked && vehicle && blinkOn && (flags & (F_BLINK_L | F_BLINK_R)) !== 0) {
        this.p.y = gy;
        this.s.set(l, kindIdx === 0 ? 1 : 1.1, w);
        this.m.compose(this.p, this.q, this.s);
        if (flags & F_BLINK_L) this.blinkL.push(this.m);
        if (flags & F_BLINK_R) this.blinkR.push(this.m);
      }
      if (crashed || warn || erratic || isFocus) {
        this.p.y = gy + 0.05;
        const k = crashed ? pulse * 1.25 : 1;
        if (isScaled || kindIdx === K_ANIMAL) this.s.set((l * 0.58 + 0.7) * k, 1, (w * 0.6 + 0.9) * k);
        else this.s.set(1.1 * k, 1, 1.1 * k);
        this.m.compose(this.p, this.q, this.s);
        this.rings.push(this.m, crashed ? this.cRingCrash : warn ? this.cRingWarn : erratic ? this.cRingErratic : this.cRingFocus);
        if (showLabels && nLabels < MAX_LABELS) {
          const style = crashed || warn ? S_WARN : erratic ? S_ERRATIC : tracked ? S_FOCUS : S_GHOST;
          this.fillSlot(this.slots[nLabels++], cur.key, pose, gy + (vehicle ? nom.h : nom.h + 0.2), style, kindIdx, flags, occluded);
        }
      } else if (occluded && showLabels && nOcc < MAX_LABELS) {
        this.fillSlot(this.occSlots[nOcc++], cur.key, pose, gy + nom.h + 0.2, S_GHOST, kindIdx, flags, true);
      }
    }
    for (let k = 0; k < this.bodies.length; k++) {
      this.bodies[k].end();
      this.ghosts[k].end();
      this.camBodies[k].end();
      this.outlines[k].end();
    }
    this.brakes.end();
    this.blinkL.end();
    this.blinkR.end();
    this.rings.end();
    this.shadows.end();
    // occluded tags fill whatever label slots are left
    for (let i = 0; i < nOcc && nLabels < MAX_LABELS; i++) {
      const t = this.slots[nLabels];
      this.slots[nLabels++] = this.occSlots[i];
      this.occSlots[i] = t;
    }
    this.updateLabels(nLabels);
    this.seeing = perOn ? per!.visible.size : list.length;
    this.hidden = perOn ? per!.occluded.size : 0;

    // drop poses of agents that left (only when the displayed frame changes)
    if (b.seq !== this.lastSeq) {
      this.lastSeq = b.seq;
      for (const [k, v] of this.poses) if (v.stamp !== stamp) this.poses.delete(k);
      if (this.labelText.size > 400) this.labelText.clear();
    }
  }

  private fillSlot(sl: LabelSlot, key: AgentId, pose: Pose, h: number, style: number, kind: number, flags: number, occluded: boolean): void {
    sl.key = key;
    sl.x = pose.x;
    sl.y = pose.y;
    sl.h = h;
    sl.style = style;
    sl.kind = kind;
    sl.flags = flags;
    sl.occluded = occluded;
  }

  private setPose(r: AgentRec): Pose {
    this.tmpPose.x = r.x;
    this.tmpPose.y = r.y;
    this.tmpPose.h = r.h;
    this.tmpPose.z = r.z;
    return this.tmpPose;
  }

  private textFor(sl: LabelSlot): string {
    let c = this.labelText.get(sl.key);
    if (c && c.f === sl.flags && c.k === sl.kind && c.o === sl.occluded) return c.s;
    let tag =
      sl.kind === K_PED ? ' ped' : sl.kind === K_CHILD ? ' child' : sl.kind === K_ANIMAL ? ' animal' : sl.kind === K_DEBRIS ? ' debris' : '';
    for (const [bit, name] of WARN_NAMES) {
      if (sl.flags & bit) {
        tag = ' ' + name;
        break;
      }
    }
    const s = `#${sl.key}${tag}${sl.occluded ? ' · occluded' : ''}`;
    if (!c) {
      c = { f: sl.flags, k: sl.kind, o: sl.occluded, s };
      this.labelText.set(sl.key, c);
    } else {
      c.f = sl.flags;
      c.k = sl.kind;
      c.o = sl.occluded;
      c.s = s;
    }
    return s;
  }

  private updateLabels(n: number): void {
    while (this.labels.length < n) {
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ transparent: true, depthWrite: false, depthTest: false }));
      sprite.renderOrder = 10;
      sprite.center.set(0.5, 0);
      sprite.layers.set(L_MAIN);
      this.group.add(sprite);
      this.labels.push({ sprite, text: '', style: -1 });
    }
    for (let i = 0; i < this.labels.length; i++) {
      const L = this.labels[i];
      if (i >= n) {
        L.sprite.visible = false;
        continue;
      }
      const it = this.slots[i];
      const text = this.textFor(it);
      if (L.text !== text || L.style !== it.style) {
        L.text = text;
        L.style = it.style;
        const mat = L.sprite.material;
        mat.map = this.texFor(text, it.style);
        mat.needsUpdate = true;
        const img = mat.map.image as HTMLCanvasElement;
        L.sprite.scale.set((0.55 * img.width) / img.height, 0.55, 1);
      }
      L.sprite.visible = true;
      L.sprite.position.set(it.x, it.h + 0.5, -it.y);
    }
  }

  private texFor(text: string, style: number): THREE.CanvasTexture {
    const key = `${style}:${text}`;
    let t = this.labelTex.get(key);
    if (t) return t;
    const c = document.createElement('canvas');
    const g = c.getContext('2d')!;
    const font = '600 30px "Inter", system-ui, sans-serif';
    g.font = font;
    const w = Math.ceil(g.measureText(text).width + 24);
    c.width = w;
    c.height = 44;
    g.font = font;
    g.fillStyle = LABEL_BG[style] ?? LABEL_BG[0];
    g.beginPath();
    g.roundRect(1, 1, w - 2, 42, 10);
    g.fill();
    if (style === S_GHOST) {
      g.setLineDash([7, 5]);
      g.strokeStyle = 'rgba(200,208,220,0.9)';
      g.lineWidth = 2;
      g.stroke();
    }
    g.fillStyle = style === S_GHOST ? '#cfd5df' : '#fff';
    g.textBaseline = 'middle';
    g.fillText(text, 12, 23);
    t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    if (this.labelTex.size > 200) {
      for (const v of this.labelTex.values()) v.dispose();
      this.labelTex.clear();
      for (const l of this.labels) l.text = '';
    }
    this.labelTex.set(key, t);
    return t;
  }

  clear(): void {
    for (const p of [...this.bodies, ...this.ghosts, ...this.camBodies, ...this.outlines, this.brakes, this.rings, this.shadows]) {
      p.begin();
      p.end();
    }
    for (const l of this.labels) l.sprite.visible = false;
    this.poses.clear();
    this.labelText.clear();
    this.lastSeq = -1;
    this.seeing = this.hidden = 0;
  }

  dispose(): void {
    for (const p of [...this.bodies, ...this.ghosts, ...this.camBodies, ...this.outlines]) p.dispose();
    this.brakes.dispose();
    this.rings.dispose();
    this.shadows.dispose();
    for (const l of this.labels) l.sprite.material.dispose();
    for (const t of this.labelTex.values()) t.dispose();
    for (const d of this.disposables) d.dispose();
  }
}

function positive(v: number, fallback: number): number {
  return Number.isFinite(v) && v > 0.05 ? v : fallback;
}

function clamp(v: number, a: number, b: number): number {
  return v < a ? a : v > b ? b : v;
}

function mergeTwo(a: THREE.BufferGeometry, b: THREE.BufferGeometry): THREE.BufferGeometry {
  const pa = a.toNonIndexed();
  const pb = b.toNonIndexed();
  const pos = new Float32Array(pa.attributes.position.array.length + pb.attributes.position.array.length);
  pos.set(pa.attributes.position.array as Float32Array, 0);
  pos.set(pb.attributes.position.array as Float32Array, pa.attributes.position.array.length);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.computeVertexNormals();
  [a, b, pa, pb].forEach((x) => x.dispose());
  return g;
}
