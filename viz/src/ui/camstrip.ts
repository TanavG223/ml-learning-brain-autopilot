import type { FramePerception } from '../frames';
import { F_ERRATIC_ANY, F_WRONGWAY, KINDS } from '../frames';
import type { AgentPose } from '../scene/agents';
import type { CamSpec, CamView, EgoPose } from '../scene/cams';
import type { CamSystem } from '../scene/camsys';
import type { AgentId } from '../types';
import { $, el } from './format';

/** display order and on-screen aspect of each tile ("front wider") */
const ORDER = ['left', 'front', 'right', 'rear'];
const ASPECT: Record<string, number> = { front: 2.2, left: 1.45, right: 1.45, rear: 1.75 };
const GAP = 8;
const MAX_H = 150;
const MIN_H = 64;

const KIND_COLOR = ['#38c6ff', '#38c6ff', '#38c6ff', '#3ddc84', '#ffd84a', '#ff9a1f', '#ffd84a', '#ff9a1f'];
const KIND_NAME = ['car', 'truck', 'bus', 'bike', 'ped', 'debris', 'child', 'animal'];

interface Tile {
  spec: CamSpec;
  el: HTMLDivElement;
  aspect: number;
  /** CSS px in the strip */
  x: number;
  y: number;
  w: number;
  h: number;
}

const hex = (c: number) => `#${c.toString(16).padStart(6, '0')}`;

/** where `getPose`/`getPerception` come from (the World / Timeline), so the strip draws the displayed instant */
export interface StripSource {
  poses: Map<AgentId, AgentPose>;
  perception(): FramePerception | null;
  ego(): EgoPose | null;
}

/**
 * Camera strip UI: four picture-in-picture tiles (left · front · right · rear) whose images are composited by
 * the CamSystem into the main WebGL canvas underneath these DOM frames, a 2D canvas of detection boxes over
 * them, and the main-view box overlay when a camera is the main view. Click a tile to make it the main view.
 */
export class CamStrip {
  private root = $('#camstrip');
  private boxes = $<HTMLCanvasElement>('#camstrip-boxes');
  private mainBoxes = $<HTMLCanvasElement>('#cam-main-boxes');
  private mainTag = $('#cam-main-tag');
  private viewport = $('#viewport');
  private g: CanvasRenderingContext2D;
  private gm: CanvasRenderingContext2D;
  private tiles: Tile[] = [];
  private on = true;
  private dpr = 1;
  private pt = { x: 0, y: 0 };
  private stripW = 0;
  onPickMain: (name: string | null) => void = () => {};

  constructor(
    private cams: CamSystem,
    private src: StripSource,
  ) {
    this.g = this.boxes.getContext('2d')!;
    this.gm = this.mainBoxes.getContext('2d')!;
    cams.onRendered = (v, main) => (main ? this.drawMainBoxes(v) : this.drawTileBoxes(v));
    new ResizeObserver(() => this.layout()).observe(this.viewport);
    this.root.addEventListener('click', (e) => {
      const t = (e.target as HTMLElement).closest<HTMLElement>('.camtile');
      if (!t) return;
      const name = t.dataset.cam!;
      this.onPickMain(this.cams.mainName === name ? null : name);
    });
  }

  get visible(): boolean {
    return this.on;
  }

  setVisible(on: boolean): void {
    this.on = on;
    this.cams.stripOn = on && this.tiles.length > 0;
    this.layout();
  }

  /** rebuild tiles for the map's rig */
  setRig(): void {
    const specs = [...this.cams.specs].sort((a, b) => rank(a.name) - rank(b.name));
    for (const t of this.tiles) t.el.remove();
    this.tiles = specs.map((spec) => {
      const div = el('div', 'camtile');
      div.dataset.cam = spec.name;
      div.style.setProperty('--cam', hex(spec.color));
      const d = spec.def;
      const vr = spec.range;
      const head = el('div', 'camtile-head');
      head.append(el('b', undefined, spec.name.toUpperCase()), el('span', undefined, [spec.resText, `${Math.round(vr)} m`].filter(Boolean).join(' · ')));
      const lens = el('div', 'camtile-lens', `${d.lens ?? `${Math.round(d.hfov_deg)}° HFOV`}${spec.fisheye ? ' (equidistant)' : ''}`);
      div.append(head, lens);
      div.title = [
        `${spec.name} camera — click to make it the main view`,
        d.model,
        d.lens,
        `ranges: vehicle ${Math.round(spec.range)} m · pedestrian ${Math.round(spec.pedRange)} m${d.ranges_m?.cyclist ? ` · cyclist ${Math.round(d.ranges_m.cyclist)} m` : ''}`,
        spec.fisheye ? `rendered as an equidistant fisheye (r = f·θ) over two perspective faces` : `rendered as a ${Math.round(d.hfov_deg)}° rectilinear camera`,
      ]
        .filter(Boolean)
        .join('\n');
      this.root.insertBefore(div, this.boxes);
      return { spec, el: div, aspect: ASPECT[spec.name] ?? 1.6, x: 0, y: 0, w: 0, h: 0 };
    });
    this.cams.stripOn = this.on && this.tiles.length > 0;
    this.layout();
    this.syncMain();
  }

  /** highlight the tile that is the main view + main-view tag */
  syncMain(): void {
    const name = this.cams.mainName;
    for (const t of this.tiles) t.el.classList.toggle('main', t.spec.name === name);
    this.viewport.classList.toggle('cam-main', !!name);
    const s = name ? this.cams.spec(name) : null;
    this.mainTag.hidden = !s;
    if (s) {
      this.mainTag.textContent = `${s.name.toUpperCase()} CAMERA · ${s.def.lens ?? `${Math.round(s.def.hfov_deg)}°`}${s.resText ? ` · ${s.resText}` : ''} · click the tile or press C to exit`;
      this.mainTag.style.setProperty('--cam', hex(s.color));
    }
    if (!s) this.gm.clearRect(0, 0, this.mainBoxes.width, this.mainBoxes.height);
    this.layout();
  }

  /** size tiles to the viewport and hand their canvas rectangles to the CamSystem */
  layout(): void {
    const vw = this.viewport.clientWidth;
    const vh = this.viewport.clientHeight;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    const show = this.on && this.tiles.length > 0;
    this.root.hidden = !show;
    this.viewport.classList.toggle('strip-on', show);
    this.cams.rects.clear();
    // main-view box canvas follows the viewport
    const mw = Math.round(vw * this.dpr);
    const mh = Math.round(vh * this.dpr);
    if (this.mainBoxes.width !== mw || this.mainBoxes.height !== mh) {
      this.mainBoxes.width = mw;
      this.mainBoxes.height = mh;
    }
    if (!show) return;
    const n = this.tiles.length;
    const sumA = this.tiles.reduce((a, t) => a + t.aspect, 0);
    const avail = vw - 24 - GAP * (n - 1);
    const h = Math.round(Math.max(MIN_H, Math.min(MAX_H, vh * 0.2, avail / sumA)));
    let x = 0;
    for (const t of this.tiles) {
      t.w = Math.round(h * t.aspect);
      t.h = h;
      t.x = x;
      t.y = 0;
      t.el.style.width = `${t.w}px`;
      t.el.style.height = `${t.h}px`;
      x += t.w + GAP;
    }
    this.stripW = x - GAP;
    this.root.style.width = `${this.stripW}px`;
    this.root.style.height = `${h}px`;
    this.viewport.style.setProperty('--strip-h', `${h}px`);
    this.boxes.width = Math.round(this.stripW * this.dpr);
    this.boxes.height = Math.round(h * this.dpr);
    // strip is centred at the bottom of the viewport (12 px margin)
    const left = Math.round((vw - this.stripW) / 2);
    const top = vh - 12 - h;
    for (const t of this.tiles) this.cams.rects.set(t.spec.name, { x: left + t.x, y: top + t.y, w: t.w, h: t.h });
    // force a refresh of every view at the new size
    for (const v of this.cams.views.values()) v.renderedAt = -1e9;
  }

  private drawTileBoxes(v: CamView): void {
    const t = this.tiles.find((x) => x.spec === v.spec || x.spec.name === v.spec.name);
    if (!t) return;
    const d = this.dpr;
    const g = this.g;
    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(t.x - 1, t.y - 1, t.w + 2, t.h + 2);
    g.save();
    g.beginPath();
    g.roundRect(t.x, t.y, t.w, t.h, 8);
    g.clip();
    const n = this.drawBoxes(g, v, t.x, t.y, t.w, t.h, false);
    // detections counter (bottom-right)
    g.font = '600 10px Inter, system-ui, sans-serif';
    g.textBaseline = 'alphabetic';
    const txt = n ? `${n} detected` : 'no detections';
    const tw = g.measureText(txt).width;
    g.fillStyle = 'rgba(0,0,0,0.55)';
    g.fillRect(t.x + t.w - tw - 12, t.y + t.h - 17, tw + 8, 14);
    g.fillStyle = n ? '#e8ecf2' : '#8a94a6';
    g.fillText(txt, t.x + t.w - tw - 8, t.y + t.h - 6);
    g.restore();
  }

  private drawMainBoxes(v: CamView): void {
    const d = this.dpr;
    const g = this.gm;
    const w = this.mainBoxes.width / d;
    const h = this.mainBoxes.height / d;
    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(0, 0, w, h);
    this.drawBoxes(g, v, 0, 0, w, h, true);
  }

  /** 2D boxes for every agent the camera currently detects (`per_cam`); hidden agents are never boxed */
  private drawBoxes(g: CanvasRenderingContext2D, v: CamView, ox: number, oy: number, w: number, h: number, big: boolean): number {
    const per = this.src.perception();
    const ego = this.src.ego();
    if (!per || !ego) return 0;
    // ground truth mode, or a server without per-camera lists: nothing is "detected" by a specific camera
    const ids = per.on ? per.perCam.get(v.spec.name) : undefined;
    if (!ids || ids.size === 0) return 0;
    const poses = this.src.poses;
    const p = this.pt;
    let count = 0;
    g.lineWidth = big ? 2 : 1.25;
    g.font = big ? '600 12px Inter, system-ui, sans-serif' : '600 9px Inter, system-ui, sans-serif';
    g.textBaseline = 'bottom';
    for (const id of ids) {
      const a = poses.get(id);
      if (!a) continue;
      const c = Math.cos(a.h);
      const s = Math.sin(a.h);
      const hl = a.l / 2;
      const hw = a.w / 2;
      let x0 = Infinity;
      let y0 = Infinity;
      let x1 = -Infinity;
      let y1 = -Infinity;
      let ok = 0;
      for (let k = 0; k < 8; k++) {
        const lx = k & 1 ? hl : -hl;
        const ly = k & 2 ? hw : -hw;
        const z = k & 4 ? a.ht : 0;
        const mx = a.x + lx * c - ly * s;
        const my = a.y + lx * s + ly * c;
        if (!v.project(mx, z, -my, p)) continue;
        ok++;
        if (p.x < x0) x0 = p.x;
        if (p.x > x1) x1 = p.x;
        if (p.y < y0) y0 = p.y;
        if (p.y > y1) y1 = p.y;
      }
      if (ok === 0 || x1 < 0 || x0 > 1 || y1 < 0 || y0 > 1) continue;
      x0 = ox + Math.max(0, x0) * w;
      x1 = ox + Math.min(1, x1) * w;
      y0 = oy + Math.max(0, y0) * h;
      y1 = oy + Math.min(1, y1) * h;
      if (x1 - x0 < 2 || y1 - y0 < 2) continue;
      count++;
      const kind = a.kind;
      const col = a.flags & F_WRONGWAY ? '#ff4a3d' : a.flags & F_ERRATIC_ANY ? '#ff9a1f' : (KIND_COLOR[kind] ?? KIND_COLOR[0]);
      g.strokeStyle = col;
      g.strokeRect(x0, y0, x1 - x0, y1 - y0);
      // label: kind · id · distance (small views: only when the box is big enough)
      if (big || x1 - x0 > 14) {
        const dist = Math.hypot(a.x - ego.x, a.y - ego.y);
        const name = KIND_NAME[kind] ?? KINDS[kind] ?? 'obj';
        const txt = big ? `${name} #${id} · ${Math.round(dist)} m` : `${name} ${Math.round(dist)}m`;
        const tw = g.measureText(txt).width + 6;
        const th = big ? 16 : 12;
        const ly = y0 - th < oy ? y0 + th : y0;
        g.fillStyle = col;
        g.globalAlpha = 0.85;
        g.fillRect(x0, ly - th, tw, th);
        g.globalAlpha = 1;
        g.fillStyle = '#05070a';
        g.fillText(txt, x0 + 3, ly - (big ? 2 : 1.5));
      }
    }
    return count;
  }
}

function rank(name: string): number {
  const i = ORDER.indexOf(name);
  return i < 0 ? ORDER.length : i;
}

