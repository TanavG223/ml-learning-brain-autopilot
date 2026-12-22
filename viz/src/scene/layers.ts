import type * as THREE from 'three';

/**
 * Render layers. The main 3D view renders BOTH + MAIN; the ego's camera views (strip / camera main view)
 * render BOTH + CAMS. So HUD-ish 3D content (labels, rings, plan ribbons, FOV wedges, ghosted agents, the
 * ego model) never shows in a camera image, and agents the car does not perceive still appear in the
 * camera images as the solid objects they physically are.
 */
export const L_BOTH = 0;
export const L_MAIN = 1;
export const L_CAMS = 2;

/** put `obj` and all its descendants on exactly one layer */
export function setLayer(obj: THREE.Object3D, layer: number): void {
  obj.traverse((o) => o.layers.set(layer));
}
