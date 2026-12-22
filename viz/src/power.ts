import type { WebGLRenderer } from 'three';

/**
 * How hard the page may work. The scene itself only changes 20 times a second (the frames in between are
 * interpolated), so drawing at a 120 Hz display's full rate and at every device pixel costs twice the GPU for
 * no visible gain. Without a graphics chip (a hidden / headless browser draws WebGL on the CPU, where this
 * scene would take ten cores) it drops to a light mode and says so.
 */
const FPS = 60;
const FPS_SOFTWARE = 12;
const MAX_DPR = 1.5;
const DPR_SOFTWARE = 0.5;

export function isSoftware(r: WebGLRenderer): boolean {
  const gl = r.getContext();
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const name = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) ?? '');
  return /swiftshader|llvmpipe|softpipe|software|basic render/i.test(name);
}

export function pixelRatio(software: boolean): number {
  return software ? DPR_SOFTWARE : Math.min(window.devicePixelRatio || 1, MAX_DPR);
}

/** Lets through at most `fps` animation frames a second, evenly spaced. */
export class Pacer {
  private next = 0;
  private readonly gap: number;

  constructor(software: boolean) {
    this.gap = 1000 / (software ? FPS_SOFTWARE : FPS);
  }

  due(now: number): boolean {
    if (now < this.next - 1.5) return false; // (display ticks jitter by a fraction of a millisecond)
    this.next = Math.max(this.next + this.gap, now);
    return true;
  }
}

export function softwareNotice(host: HTMLElement, start: () => void): void {
  const el = document.createElement('div');
  el.className = 'soft-notice';
  el.setAttribute('role', 'status');
  el.textContent = `Paused: this window has no access to the graphics chip, so the 3D view would run on the processor. Open ${location.origin} in the browser panel or your own browser for the live view. `;
  const go = document.createElement('button');
  go.type = 'button';
  go.textContent = 'Show it here anyway (slow)';
  go.addEventListener('click', () => {
    el.remove();
    start();
  });
  el.appendChild(go);
  host.appendChild(el);
}
