import * as THREE from 'three';
import { carGeometry, radialTexture } from './models';
import { PALETTE } from './palette';

/** The ego car: brighter, glossier model with a blue under-glow, brake lights and blinkers. */
export class EgoCar {
  readonly group = new THREE.Group();
  private body: THREE.Mesh;
  private tail: THREE.Group;
  private blinkL: THREE.Mesh[] = [];
  private blinkR: THREE.Mesh[] = [];
  private tailOn: THREE.MeshBasicMaterial;
  private tailOff: THREE.MeshBasicMaterial;
  private disposables: { dispose(): void }[] = [];
  private L = 4.7;
  private W = 1.9;

  constructor() {
    this.group.name = 'ego';
    const geo = carGeometry(PALETTE.ego, this.L, this.W);
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.28,
      metalness: 0.35,
      emissive: new THREE.Color(0x0b1a33),
    });
    this.body = new THREE.Mesh(geo, mat);
    this.group.add(this.body);

    this.tailOn = new THREE.MeshBasicMaterial({ color: 0xff2424, toneMapped: false });
    this.tailOff = new THREE.MeshBasicMaterial({ color: 0x5c1416 });
    const tailGeo = new THREE.BoxGeometry(0.06, 0.12, 0.42);
    const tl = new THREE.Mesh(tailGeo, this.tailOff);
    tl.position.set(-this.L / 2 - 0.02, 0.86, this.W / 2 - 0.3);
    const tr = tl.clone();
    tr.position.z = -tl.position.z;
    this.tail = new THREE.Group();
    this.tail.add(tl, tr);
    this.group.add(this.tail);

    const amber = new THREE.MeshBasicMaterial({ color: 0xffa31a, toneMapped: false });
    const blinkGeo = new THREE.BoxGeometry(0.12, 0.1, 0.16);
    for (const [x, side] of [
      [this.L / 2 - 0.05, 1],
      [-this.L / 2 - 0.03, 1],
      [this.L / 2 - 0.05, -1],
      [-this.L / 2 - 0.03, -1],
    ] as const) {
      const m = new THREE.Mesh(blinkGeo, amber);
      // map left = three -z
      m.position.set(x, 0.92, -side * (this.W / 2 - 0.02));
      m.visible = false;
      (side === 1 ? this.blinkL : this.blinkR).push(m);
      this.group.add(m);
    }

    const glowTex = radialTexture('rgba(70,150,255,0.55)', 'rgba(40,110,255,0)');
    const glowMat = new THREE.MeshBasicMaterial({ map: glowTex, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
    const glow = new THREE.Mesh(new THREE.PlaneGeometry(this.L * 1.9, this.W * 3.2).rotateX(-Math.PI / 2), glowMat);
    glow.position.y = 0.04;
    glow.renderOrder = 3;
    this.group.add(glow);

    const shadowTex = radialTexture('rgba(0,0,0,0.8)', 'rgba(0,0,0,0)');
    const shadowMat = new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false });
    const shadow = new THREE.Mesh(new THREE.PlaneGeometry(this.L * 1.2, this.W * 1.5).rotateX(-Math.PI / 2), shadowMat);
    shadow.position.y = 0.03;
    shadow.renderOrder = 3;
    this.group.add(shadow);

    this.disposables.push(geo, mat, this.tailOn, this.tailOff, tailGeo, amber, blinkGeo, glowTex, glowMat, glow.geometry, shadowTex, shadowMat, shadow.geometry);
    this.group.visible = false;
  }

  update(x: number, y: number, h: number, l: number, w: number, braking: boolean, blinker: 'left' | 'right' | null, timeMs: number, z = 0): void {
    this.group.visible = true;
    this.group.position.set(x, z, -y);
    this.group.rotation.y = h;
    const sl = Number.isFinite(l) && l > 1 ? l / this.L : 1;
    const sw = Number.isFinite(w) && w > 0.5 ? w / this.W : 1;
    this.group.scale.set(sl, 1, sw);
    const mat = braking ? this.tailOn : this.tailOff;
    for (const c of this.tail.children) (c as THREE.Mesh).material = mat;
    const on = timeMs % 750 < 420;
    for (const m of this.blinkL) m.visible = blinker === 'left' && on;
    for (const m of this.blinkR) m.visible = blinker === 'right' && on;
  }

  hide(): void {
    this.group.visible = false;
  }

  dispose(): void {
    for (const d of this.disposables) d.dispose();
  }
}
