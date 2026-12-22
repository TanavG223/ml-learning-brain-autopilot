import * as THREE from 'three';
import { PALETTE } from './palette';

/**
 * Gradient sky dome: zenith → horizon (= fog colour, so distant geometry fades into the sky) with a faint warm
 * city glow just above the horizon. It follows whichever camera is rendering and is scaled inside that
 * camera's far plane, so it works for the main view and for every ego camera view.
 */
export class SkyDome {
  readonly mesh: THREE.Mesh;

  constructor() {
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uZenith: { value: new THREE.Color(PALETTE.zenith) },
        uHorizon: { value: new THREE.Color(PALETTE.horizon) },
        uGlow: { value: new THREE.Color(0x3a3442) },
      },
      vertexShader: /* glsl */ `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: /* glsl */ `
        uniform vec3 uZenith;
        uniform vec3 uHorizon;
        uniform vec3 uGlow;
        varying vec3 vDir;
        void main() {
          float h = clamp(vDir.y, 0.0, 1.0);
          vec3 c = mix(uHorizon, uZenith, pow(h, 0.45));
          c += uGlow * exp(-h * 18.0) * 0.6;
          gl_FragColor = vec4(c, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: false,
      fog: false,
    });
    this.mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 16), mat);
    this.mesh.name = 'sky';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = -100;
    this.mesh.onBeforeRender = (_r, _s, camera) => {
      const cam = camera as THREE.PerspectiveCamera;
      this.mesh.position.copy(cam.position);
      this.mesh.scale.setScalar((cam.far || 1000) * 0.8);
      this.mesh.updateMatrixWorld();
      this.mesh.modelViewMatrix.multiplyMatrices(cam.matrixWorldInverse, this.mesh.matrixWorld);
    };
  }
}
