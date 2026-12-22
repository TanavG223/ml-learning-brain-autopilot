import * as THREE from 'three';

// Procedural textures (generated once per session, shared by every map). All tile seamlessly, use mipmaps and
// anisotropic filtering so road surfaces and facades don't shimmer at distance.

let maxAniso = 8;
/** call once with the renderer so textures use the GPU's anisotropy limit */
export function setMaxAnisotropy(n: number): void {
  maxAniso = Math.max(1, Math.min(16, n));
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

/** tileable value noise (wraps at `period` cells) */
function valueNoise(size: number, period: number, r: () => number): Float32Array {
  const grid = new Float32Array(period * period);
  for (let i = 0; i < grid.length; i++) grid[i] = r();
  const out = new Float32Array(size * size);
  const s = (t: number) => t * t * (3 - 2 * t);
  for (let y = 0; y < size; y++) {
    const fy = (y / size) * period;
    const y0 = Math.floor(fy);
    const ty = s(fy - y0);
    for (let x = 0; x < size; x++) {
      const fx = (x / size) * period;
      const x0 = Math.floor(fx);
      const tx = s(fx - x0);
      const g = (ix: number, iy: number) => grid[(iy % period) * period + (ix % period)];
      const a = g(x0, y0) + (g(x0 + 1, y0) - g(x0, y0)) * tx;
      const b = g(x0, y0 + 1) + (g(x0 + 1, y0 + 1) - g(x0, y0 + 1)) * tx;
      out[y * size + x] = a + (b - a) * ty;
    }
  }
  return out;
}

function finish(c: HTMLCanvasElement, srgb = true): THREE.CanvasTexture {
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = maxAniso;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.generateMipmaps = true;
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** greyscale-ish surface: base colour modulated by multi-octave noise + fine grain */
function surface(seed: number, base: [number, number, number], octaves: [number, number][], grain: number, size = 512): HTMLCanvasElement {
  const r = rng(seed);
  const layers = octaves.map(([period, amp]) => ({ n: valueNoise(size, period, r), amp }));
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d')!;
  const img = g.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    let v = 0;
    for (const L of layers) v += (L.n[i] - 0.5) * L.amp;
    v += (r() - 0.5) * grain;
    const k = 1 + v;
    img.data[i * 4] = Math.max(0, Math.min(255, base[0] * k));
    img.data[i * 4 + 1] = Math.max(0, Math.min(255, base[1] * k));
    img.data[i * 4 + 2] = Math.max(0, Math.min(255, base[2] * k));
    img.data[i * 4 + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  return c;
}

const cache = new Map<string, THREE.Texture>();
function cached(key: string, make: () => THREE.Texture): THREE.Texture {
  let t = cache.get(key);
  if (!t) cache.set(key, (t = make()));
  return t;
}

/** asphalt: low-frequency patching + aggregate grain (tile ≈ 16 m) */
export const asphaltTexture = () =>
  cached('asphalt', () =>
    finish(
      surface(
        11,
        [58, 61, 67],
        [
          [3, 0.16],
          [9, 0.1],
          [34, 0.07],
        ],
        0.16,
      ),
    ),
  );

/** concrete sidewalk with slab joints (tile ≈ 6 m) */
export const concreteTexture = () =>
  cached('concrete', () => {
    const c = surface(
      23,
      [104, 108, 114],
      [
        [4, 0.08],
        [16, 0.05],
      ],
      0.08,
      256,
    );
    const g = c.getContext('2d')!;
    g.strokeStyle = 'rgba(20,22,26,0.55)';
    g.lineWidth = 2;
    for (let i = 0; i <= 4; i++) {
      const p = (i * 256) / 4;
      g.beginPath();
      g.moveTo(p, 0);
      g.lineTo(p, 256);
      g.moveTo(0, p);
      g.lineTo(256, p);
      g.stroke();
    }
    return finish(c);
  });

/** soft grass / ground (tile ≈ 40 m) */
export const grassTexture = () =>
  cached('grass', () =>
    finish(
      surface(
        37,
        [36, 52, 40],
        [
          [3, 0.28],
          [8, 0.18],
          [24, 0.1],
        ],
        0.12,
      ),
    ),
  );

/** building facade: colour map (walls + dark windows) and an emissive map (lit windows) */
export function facadeTextures(): { map: THREE.Texture; emissive: THREE.Texture } {
  const map = cached('facade', () => {
    const c = document.createElement('canvas');
    c.width = c.height = 256;
    const g = c.getContext('2d')!;
    g.fillStyle = '#8d929a';
    g.fillRect(0, 0, 256, 256);
    const r = rng(5);
    for (let i = 0; i < 1400; i++) {
      g.fillStyle = `rgba(${r() < 0.5 ? 0 : 255},${r() < 0.5 ? 0 : 255},255,${r() * 0.04})`;
      g.fillRect(r() * 256, r() * 256, 3, 3);
    }
    g.fillStyle = '#1b2029';
    for (let row = 0; row < 8; row++) for (let col = 0; col < 8; col++) g.fillRect(col * 32 + 9, row * 32 + 10, 14, 13);
    return finish(c);
  });
  const emissive = cached('facade-emissive', () => {
    const c = document.createElement('canvas');
    c.width = c.height = 256;
    const g = c.getContext('2d')!;
    g.fillStyle = '#000';
    g.fillRect(0, 0, 256, 256);
    const r = rng(9);
    for (let row = 0; row < 8; row++)
      for (let col = 0; col < 8; col++) {
        const v = r();
        if (v > 0.2) continue;
        g.fillStyle = v < 0.04 ? '#9fb6dd' : v < 0.12 ? '#e0b47e' : '#8f6c44';
        g.fillRect(col * 32 + 9, row * 32 + 10, 14, 13);
      }
    return finish(c);
  });
  return { map, emissive };
}

/** soft round falloff (light pools, glows) */
export const poolTexture = () =>
  cached('pool', () => {
    const c = document.createElement('canvas');
    c.width = c.height = 128;
    const g = c.getContext('2d')!;
    const grad = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    grad.addColorStop(0, 'rgba(255,210,150,0.55)');
    grad.addColorStop(0.45, 'rgba(255,190,120,0.2)');
    grad.addColorStop(1, 'rgba(255,170,100,0)');
    g.fillStyle = grad;
    g.fillRect(0, 0, 128, 128);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  });
