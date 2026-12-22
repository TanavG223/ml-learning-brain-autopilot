import * as THREE from 'three';
import type { WorldEnv } from '../types';
import { PALETTE } from './palette';

/** How a generated world looks: its ground, plants and buildings (biome) and its light (time of day). */
export type Plant = 'broadleaf' | 'conifer' | 'cactus' | 'palm' | 'shrub';
export interface BiomeLook {
  /** ground colour (what is seen, not a tint) */
  ground: number;
  park: number;
  /** plants and how often each one stands there */
  plants: [Plant, number][];
  /** crown colours to draw from */
  leaves: number[];
  /** open-country plants kept, 0..1.6 (1 = as many as the plain look) */
  wild: number;
  walls: number[] | null;
}

const BRICK = [0xa39c90, 0xb3ada2, 0x96705c, 0xbdb7ab, 0x868e97, 0x8f7a6a];
const ADOBE = [0xc79a6b, 0xb98558, 0xd6b48a, 0xc9a27c, 0xa87850];
const TIMBER = [0x7a5b43, 0x8f6d50, 0x9b8a78, 0x6a5040, 0x7f8a80];
const PASTEL = [0xe6c9b8, 0xc8dcd8, 0xe8dcb4, 0xd4c4dc, 0xf0ead8, 0xb8d0dc];
const FARM = [0x8e3b2f, 0xd8d2c4, 0xb8ada0, 0x7e4a3c, 0xcfc7b4];

const LOOKS: Record<string, BiomeLook> = {
  metro: { ground: 0x3c453f, park: 0x3f6b3a, plants: [['broadleaf', 1]], leaves: [0x2a5034, 0x33603e], wild: 0.5, walls: null },
  temperate: { ground: 0x3f5c35, park: 0x4a7a3c, plants: [['broadleaf', 5], ['conifer', 1]], leaves: [0x2f5c34, 0x3d6e3c, 0x4a7a40], wild: 1.2, walls: BRICK },
  desert: { ground: 0xb08d5c, park: 0x6f8148, plants: [['cactus', 3], ['shrub', 4], ['palm', 1]], leaves: [0x6f7f4a, 0x7f8a55], wild: 0.8, walls: ADOBE },
  canyon: { ground: 0xa3532f, park: 0x7d7a45, plants: [['shrub', 5], ['conifer', 1], ['cactus', 1]], leaves: [0x6d7444, 0x58683e], wild: 0.7, walls: ADOBE },
  alpine: { ground: 0x5f7056, park: 0x4f7044, plants: [['conifer', 1]], leaves: [0x1f4030, 0x28503a, 0x33593f], wild: 1.6, walls: TIMBER },
  forest: { ground: 0x2f4a2c, park: 0x3c6434, plants: [['conifer', 4], ['broadleaf', 1]], leaves: [0x1d4529, 0x275432, 0x305f35], wild: 1.6, walls: TIMBER },
  autumn: { ground: 0x6d6132, park: 0x7a6a34, plants: [['broadleaf', 6], ['conifer', 1]], leaves: [0xc2571f, 0xd98a22, 0xa8321f, 0xd4a72c, 0x8a5a28], wild: 1.5, walls: BRICK },
  farmland: { ground: 0x8d8440, park: 0x5f7a3a, plants: [['broadleaf', 2], ['shrub', 2]], leaves: [0x4c6b34, 0x5f7c3c], wild: 0.45, walls: FARM },
  tropical: { ground: 0x4b7a3c, park: 0x3f8040, plants: [['palm', 5], ['broadleaf', 1]], leaves: [0x3f8a44, 0x4c9a4c], wild: 1.2, walls: PASTEL },
  coast: { ground: 0x8f8a5c, park: 0x5c7f48, plants: [['shrub', 2], ['conifer', 1], ['palm', 1]], leaves: [0x4c6f48, 0x5d7d50], wild: 0.8, walls: PASTEL },
  tundra: { ground: 0xc9d2da, park: 0xb4c4c4, plants: [['conifer', 3], ['shrub', 1]], leaves: [0x3a5648, 0x557064, 0x8fa39c], wild: 0.7, walls: TIMBER },
};

export function biomeOf(env: WorldEnv | null | undefined): BiomeLook | null {
  return (env && LOOKS[env.biome]) || null;
}

export interface Light {
  horizon: number;
  zenith: number;
  glow: number;
  sky: number;
  bounce: number;
  hemi: number;
  key: number;
  keyI: number;
  fill: number;
  fillI: number;
  /** strength of lit windows and of the pools under the streetlights */
  windows: number;
  pools: number;
}

/** the app's own look: what every map without an `env` gets */
export const DUSK: Light = {
  horizon: PALETTE.horizon, zenith: PALETTE.zenith, glow: 0x3a3442, sky: 0xaebfe6, bounce: 0x1c2218, hemi: 1.35,
  key: 0xdfe6ff, keyI: 1.35, fill: 0xffc89a, fillI: 0.35, windows: 0.55, pools: 0.55,
};
const LIGHTS: Record<string, Light> = {
  dusk: { ...DUSK, horizon: 0x3a3450, zenith: 0x0b1024, glow: 0x7a3c28, fillI: 0.7 },
  dawn: { horizon: 0xb08a86, zenith: 0x3c5078, glow: 0x8a4a28, sky: 0xd6cfe6, bounce: 0x4a4038, hemi: 1.5, key: 0xffd2a4, keyI: 1.7, fill: 0xa8b8e0, fillI: 0.5, windows: 0.3, pools: 0.25 },
  day: { horizon: 0xa9c0d6, zenith: 0x3568b0, glow: 0x000000, sky: 0xdfe9ff, bounce: 0x6b6656, hemi: 1.7, key: 0xfff1d8, keyI: 2.2, fill: 0xc4d6ff, fillI: 0.5, windows: 0.05, pools: 0.05 },
  overcast: { horizon: 0x8b949c, zenith: 0x66707a, glow: 0x000000, sky: 0xd2dae2, bounce: 0x55564e, hemi: 1.7, key: 0xe6ebf0, keyI: 0.9, fill: 0xc8d0d8, fillI: 0.3, windows: 0.2, pools: 0.12 },
  night: { horizon: 0x0d1220, zenith: 0x02030a, glow: 0x1c1a26, sky: 0x7f92c4, bounce: 0x10141a, hemi: 0.85, key: 0xaebcf0, keyI: 0.7, fill: 0xffc89a, fillI: 0.25, windows: 0.8, pools: 0.8 },
};

export function lightOf(env: WorldEnv | null | undefined): Light {
  return (env && LIGHTS[env.time]) || DUSK;
}

/** the grass texture is dark green (36, 52, 40 on average): the multiplier that makes it read as `target` */
export function groundTint(target: number): THREE.Color {
  const base = new THREE.Color('rgb(36,52,40)');
  const c = new THREE.Color(target);
  return new THREE.Color().setRGB(c.r / base.r, c.g / base.g, c.b / base.b, THREE.LinearSRGBColorSpace);
}
