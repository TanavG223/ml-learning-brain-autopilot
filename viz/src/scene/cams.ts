import * as THREE from 'three';
import type { CameraDef } from '../types';
import { L_BOTH, L_CAMS } from './layers';
import { PALETTE } from './palette';

const DEG = Math.PI / 180;

/**
 * Mount heights and pitch. The protocol gives the mount position in the ground plane and the yaw; the rest is
 * a typical vision-only rig: front camera behind the windshield (~1.4 m), side repeaters in the mirror
 * housings (~1.05 m, tilted down to see the adjacent lanes and kerb), rear camera at the bumper (~0.85 m).
 */
const MOUNT: Record<string, { z: number; pitch: number }> = {
  front: { z: 1.4, pitch: -2 * DEG },
  rear: { z: 0.85, pitch: -9 * DEG },
  left: { z: 1.05, pitch: -14 * DEG },
  right: { z: 1.05, pitch: -14 * DEG },
};

/**
 * Lenses wider than this can't be a single perspective camera. They are rendered as an equidistant fisheye
 * (r = f·θ) post-pass over two perspective faces (one per half of the image).
 */
const FISHEYE_OVER = 150 * DEG;

export interface CamSpec {
  def: CameraDef;
  name: string;
  /** mount in vehicle frame (m): x forward, y left, z up */
  x: number;
  y: number;
  z: number;
  /** yaw (rad, + left) and pitch (rad, + up) relative to the vehicle */
  yaw: number;
  pitch: number;
  hfov: number;
  fisheye: boolean;
  color: number;
  /** "3840×2160" */
  resText: string;
  /** vehicle / pedestrian detection range (m) */
  range: number;
  pedRange: number;
}

export function camSpecs(defs: CameraDef[] | null | undefined): CamSpec[] {
  if (!Array.isArray(defs)) return [];
  const out: CamSpec[] = [];
  for (const d of defs) {
    if (!d || typeof d.name !== 'string') continue;
    const m = MOUNT[d.name] ?? { z: 1.2, pitch: -5 * DEG };
    const hfov = Math.min(359, Math.max(10, Number(d.hfov_deg) || 90)) * DEG;
    const r = d.ranges_m ?? {};
    const range = Number(r.vehicle) || 80;
    out.push({
      def: d,
      name: d.name,
      x: Number(d.x) || 0,
      y: Number(d.y) || 0,
      z: m.z,
      yaw: (Number(d.yaw_deg) || 0) * DEG,
      pitch: m.pitch,
      hfov,
      fisheye: hfov > FISHEYE_OVER,
      color: PALETTE.cams[d.name] ?? 0x9fb3d1,
      resText: Array.isArray(d.res) && d.res.length === 2 ? `${d.res[0]}×${d.res[1]}` : '',
      range,
      pedRange: Number(r.pedestrian) || range * 0.55,
    });
  }
  return out;
}

export interface EgoPose {
  x: number;
  y: number;
  h: number;
  z?: number;
}

interface Face {
  cam: THREE.PerspectiveCamera;
  /** rotation of the face about the camera's own up axis */
  qOff: THREE.Quaternion;
  rt: THREE.WebGLRenderTarget;
  /** yaw offset of this face about the camera's up axis (rad, + left) */
  yawOff: number;
  tanH: number;
  tanV: number;
}

const VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

/** shared bits: rounded-corner mask in tile pixels */
const MASK = /* glsl */ `
uniform vec2 uSize;
uniform float uRadius;
float cornerMask(vec2 uv) {
  vec2 p = uv * uSize;
  vec2 q = min(p, uSize - p);
  if (q.x < uRadius && q.y < uRadius) {
    float d = length(vec2(uRadius) - q);
    return 1.0 - smoothstep(uRadius - 1.0, uRadius, d);
  }
  return 1.0;
}`;

const FRAG_BLIT = /* glsl */ `
uniform sampler2D tA;
varying vec2 vUv;
${MASK}
void main() {
  float m = cornerMask(vUv);
  if (m <= 0.0) discard;
  gl_FragColor = vec4(texture2D(tA, vUv).rgb, m);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

/**
 * Equidistant fisheye: output pixel -> ray (θ = |p|·θmax, azimuth ψ), then sample whichever perspective face
 * covers that ray. Outside the image circle (θ > θmax) fades to black like a real fisheye.
 */
const FRAG_FISHEYE = /* glsl */ `
uniform sampler2D tA;
uniform sampler2D tB;
uniform float uThetaMax;
uniform float uAspect;
uniform vec4 uFaceA; // yawOff, tanH, tanV, -
uniform vec4 uFaceB;
varying vec2 vUv;
${MASK}
vec3 sampleFace(sampler2D t, vec4 f, vec3 d) {
  // rotate the ray into the face frame (face yawed by f.x about +y; camera looks down -z)
  float c = cos(f.x), s = sin(f.x);
  vec3 r = vec3(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
  float z = max(-r.z, 1e-3);
  vec2 ndc = vec2(r.x / z / f.y, r.y / z / f.z);
  vec2 uv = ndc * 0.5 + 0.5;
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return vec3(0.02, 0.025, 0.03);
  return texture2D(t, uv).rgb;
}
void main() {
  float m = cornerMask(vUv);
  if (m <= 0.0) discard;
  vec2 p = vec2(vUv.x - 0.5, (vUv.y - 0.5) / uAspect) * 2.0;
  float rr = length(p);
  float theta = rr * uThetaMax;
  float psi = atan(p.y, p.x);
  vec3 d = vec3(sin(theta) * cos(psi), sin(theta) * sin(psi), -cos(theta));
  vec3 col = d.x < 0.0 ? sampleFace(tA, uFaceA, d) : sampleFace(tB, uFaceB, d);
  // lens vignette + image circle edge
  float edge = 1.0 - smoothstep(0.97, 1.0, rr);
  col *= mix(0.55, 1.0, 1.0 - smoothstep(0.55, 1.0, rr)) * edge;
  gl_FragColor = vec4(col, m);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

/** fullscreen-quad compositor shared by all camera views */
export class Compositor {
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  readonly blit: THREE.ShaderMaterial;
  readonly fisheye: THREE.ShaderMaterial;
  private quad: THREE.Mesh;

  constructor() {
    const common = { uSize: { value: new THREE.Vector2(1, 1) }, uRadius: { value: 0 } };
    this.blit = new THREE.ShaderMaterial({
      uniforms: { ...common, tA: { value: null } },
      vertexShader: VERT,
      fragmentShader: FRAG_BLIT,
      depthTest: false,
      depthWrite: false,
      transparent: true,
    });
    this.fisheye = new THREE.ShaderMaterial({
      uniforms: {
        uSize: { value: new THREE.Vector2(1, 1) },
        uRadius: { value: 0 },
        tA: { value: null },
        tB: { value: null },
        uThetaMax: { value: 1 },
        uAspect: { value: 1 },
        uFaceA: { value: new THREE.Vector4() },
        uFaceB: { value: new THREE.Vector4() },
      },
      vertexShader: VERT,
      fragmentShader: FRAG_FISHEYE,
      depthTest: false,
      depthWrite: false,
      transparent: true,
    });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.blit);
    this.quad.frustumCulled = false;
    this.scene.add(this.quad);
  }

  /** draw `view` into the canvas rectangle (CSS px, bottom-left origin) */
  draw(renderer: THREE.WebGLRenderer, view: CamView, x: number, y: number, w: number, h: number, radius: number): void {
    const mat = view.spec.fisheye ? this.fisheye : this.blit;
    const u = mat.uniforms;
    (u.uSize.value as THREE.Vector2).set(w, h);
    u.uRadius.value = radius;
    u.tA.value = view.faces[0].rt.texture;
    if (view.spec.fisheye) {
      const [A, B] = view.faces;
      u.tB.value = B.rt.texture;
      u.uThetaMax.value = view.thetaMax;
      u.uAspect.value = view.aspect;
      (u.uFaceA.value as THREE.Vector4).set(A.yawOff, A.tanH, A.tanV, 0);
      (u.uFaceB.value as THREE.Vector4).set(B.yawOff, B.tanH, B.tanV, 0);
    }
    this.quad.material = mat;
    renderer.setViewport(x, y, w, h);
    renderer.setScissor(x, y, w, h);
    renderer.setScissorTest(true);
    renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.blit.dispose();
    this.fisheye.dispose();
    this.quad.geometry.dispose();
  }
}

const _v = new THREE.Vector3();

/**
 * One ego camera: renders the scene from the camera mount into one (perspective) or two (fisheye) render
 * targets, and projects world points into its image for 2D boxes. Allocation-free per frame.
 */
export class CamView {
  readonly faces: Face[] = [];
  /** output image size (px) and aspect */
  outW = 0;
  outH = 0;
  aspect = 1;
  /** fisheye: half-width angle (rad) of the image */
  thetaMax = 1;
  /** last time (ms) this view was rendered */
  renderedAt = -1e9;
  /** the virtual (unrotated) camera: pose of the optical axis */
  private axis = new THREE.PerspectiveCamera();
  private inv = new THREE.Matrix4();
  private tanH = 1;
  private tanV = 1;

  constructor(
    readonly spec: CamSpec,
    samples = 0,
  ) {
    this.axis.rotation.order = 'YXZ';
    const n = spec.fisheye ? 2 : 1;
    // fisheye faces: each covers one half (≈100° + margin) of the 190° lens
    const off = spec.fisheye ? spec.hfov / 4 : 0;
    for (let i = 0; i < n; i++) {
      const cam = new THREE.PerspectiveCamera(60, 1, 0.3, 700);
      cam.layers.set(L_BOTH);
      cam.layers.enable(L_CAMS);
      const rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples, depthBuffer: true, stencilBuffer: true });
      rt.texture.minFilter = THREE.LinearFilter;
      rt.texture.magFilter = THREE.LinearFilter;
      rt.texture.generateMipmaps = false;
      const yawOff = n === 1 ? 0 : i === 0 ? off : -off;
      const qOff = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), yawOff);
      this.faces.push({ cam, qOff, rt, yawOff, tanH: 1, tanV: 1 });
    }
  }

  /** output size in px; face render targets are sized to match their share of the image */
  setSize(w: number, h: number): void {
    w = Math.max(16, Math.round(w));
    h = Math.max(16, Math.round(h));
    if (w === this.outW && h === this.outH) return;
    this.outW = w;
    this.outH = h;
    this.aspect = w / h;
    const s = this.spec;
    if (!s.fisheye) {
      const f = this.faces[0];
      this.tanH = Math.tan(s.hfov / 2);
      this.tanV = this.tanH / this.aspect;
      f.tanH = this.tanH;
      f.tanV = this.tanV;
      f.cam.aspect = this.aspect;
      f.cam.fov = (2 * Math.atan(this.tanV)) / DEG;
      f.cam.updateProjectionMatrix();
      f.rt.setSize(w, h);
      this.axis.fov = f.cam.fov;
      this.axis.aspect = this.aspect;
      return;
    }
    this.thetaMax = s.hfov / 2;
    // find the tan extents each face needs by walking the image border, axes and diagonals
    for (const f of this.faces) {
      f.tanH = 0.2;
      f.tanV = 0.2;
    }
    const N = 48;
    for (let i = 0; i <= N; i++) {
      const t = i / N;
      const pts = [
        [t, 0],
        [t, 1],
        [0, t],
        [1, t],
        [t, 0.5],
        [0.5, t],
        [t, t],
        [t, 1 - t],
      ];
      for (const [u, v] of pts) this.extendFaces(u, v);
    }
    for (const f of this.faces) {
      f.tanH = Math.min(f.tanH * 1.02, 6);
      f.tanV = Math.min(f.tanV * 1.02, 6);
      f.cam.aspect = f.tanH / f.tanV;
      f.cam.fov = (2 * Math.atan(f.tanV)) / DEG;
      f.cam.updateProjectionMatrix();
      // pixels: keep the face's angular resolution close to the output's at the image centre
      const pxPerRad = w / 2 / this.thetaMax;
      const fw = Math.min(1024, Math.max(32, Math.round(pxPerRad * Math.atan(f.tanH) * 2 * 0.95)));
      const fh = Math.min(1024, Math.max(32, Math.round((fw * f.tanV) / f.tanH)));
      f.rt.setSize(fw, fh);
    }
  }

  private extendFaces(u: number, v: number): void {
    const px = (u - 0.5) * 2;
    const py = ((v - 0.5) * 2) / this.aspect;
    const rr = Math.hypot(px, py);
    if (rr > 1) return; // outside the image circle: black
    const th = rr * this.thetaMax;
    const psi = Math.atan2(py, px);
    const dx = Math.sin(th) * Math.cos(psi);
    const dy = Math.sin(th) * Math.sin(psi);
    const dz = -Math.cos(th);
    const f = dx < 0 ? this.faces[0] : this.faces[1];
    const c = Math.cos(f.yawOff);
    const s = Math.sin(f.yawOff);
    const rx = c * dx - s * dz;
    const rz = s * dx + c * dz;
    const z = Math.max(-rz, 0.05);
    f.tanH = Math.max(f.tanH, Math.abs(rx / z));
    f.tanV = Math.max(f.tanV, Math.abs(dy / z));
  }

  /** place the camera(s) on the ego at `pose` (map frame) */
  place(pose: EgoPose): void {
    const s = this.spec;
    const c = Math.cos(pose.h);
    const sn = Math.sin(pose.h);
    const wx = pose.x + s.x * c - s.y * sn;
    const wy = pose.y + s.x * sn + s.y * c;
    const yaw = pose.h + s.yaw - Math.PI / 2;
    this.axis.position.set(wx, s.z + (pose.z ?? 0), -wy);
    this.axis.rotation.set(s.pitch, yaw, 0);
    this.axis.updateMatrixWorld(true);
    this.inv.copy(this.axis.matrixWorld).invert();
    for (const f of this.faces) {
      f.cam.position.copy(this.axis.position);
      f.cam.quaternion.copy(this.axis.quaternion).multiply(f.qOff);
      f.cam.updateMatrixWorld(true);
    }
  }

  /** render the scene into the face targets (caller handles fog / visibility) */
  render(renderer: THREE.WebGLRenderer, scene: THREE.Scene): void {
    for (const f of this.faces) {
      renderer.setRenderTarget(f.rt);
      renderer.render(scene, f.cam);
    }
    renderer.setRenderTarget(null);
  }

  /**
   * Project a world point (three.js coords) into the output image: normalised (0..1, y down) in `out`.
   * Returns false when the point is behind the camera (perspective) or outside the lens (fisheye).
   */
  project(x: number, y: number, z: number, out: { x: number; y: number }): boolean {
    _v.set(x, y, z).applyMatrix4(this.inv);
    if (!this.spec.fisheye) {
      const d = -_v.z;
      if (d < 0.05) return false;
      out.x = 0.5 + (0.5 * _v.x) / d / this.tanH;
      out.y = 0.5 - (0.5 * _v.y) / d / this.tanV;
      return true;
    }
    const len = _v.length() || 1;
    const th = Math.acos(Math.min(1, Math.max(-1, -_v.z / len)));
    if (th > this.thetaMax * 1.02) return false;
    const r = th / this.thetaMax;
    const psi = Math.atan2(_v.y, _v.x);
    out.x = 0.5 + 0.5 * r * Math.cos(psi);
    out.y = 0.5 - 0.5 * r * Math.sin(psi) * this.aspect;
    return true;
  }

  dispose(): void {
    for (const f of this.faces) f.rt.dispose();
  }
}
