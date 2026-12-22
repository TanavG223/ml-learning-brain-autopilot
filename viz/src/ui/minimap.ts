import type { AgentPose } from '../scene/agents';
import { F_CRASHED, F_WARN, K_PED } from '../frames';
import type { AgentId, Destination, MapData, StateMsg } from '../types';

const VIEW_SPAN_MAX = 800; // metres; larger maps get an ego-centred window
const EGO_WINDOW = 500;

/** 2D canvas minimap: lanes, route, destinations, agents, ego. Click → nearest destination. */
export class Minimap {
  private ctx: CanvasRenderingContext2D;
  private map: MapData | null = null;
  private dpr = 1;
  private size = 190;
  // world→canvas transform
  private cx = 0;
  private cy = 0;
  private scale = 1;
  /** lanes pre-rendered once per map/size at the current scale */
  private laneCache: { canvas: HTMLCanvasElement; x0: number; y1: number; scale: number } | null = null;
  onPick: (d: Destination) => void = () => {};

  constructor(private canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext('2d')!;
    canvas.addEventListener('click', (e) => this.click(e));
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  private resize(): void {
    const r = this.canvas.getBoundingClientRect();
    this.size = Math.max(60, Math.min(r.width, r.height) || 190);
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(this.size * this.dpr);
    this.canvas.height = Math.round(this.size * this.dpr);
    this.laneCache = null;
  }

  setMap(map: MapData): void {
    this.map = map;
    this.laneCache = null;
  }

  private lanes(): NonNullable<Minimap['laneCache']> | null {
    if (!this.map) return null;
    if (this.laneCache && this.laneCache.scale === this.scale) return this.laneCache;
    const [x0, y0, x1, y1] = this.map.bounds;
    const k = Math.min(this.scale * this.dpr, 4096 / Math.max(1, x1 - x0), 4096 / Math.max(1, y1 - y0));
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.ceil((x1 - x0) * k) + 2);
    c.height = Math.max(1, Math.ceil((y1 - y0) * k) + 2);
    const g = c.getContext('2d')!;
    g.lineCap = 'round';
    g.lineJoin = 'round';
    for (const lane of this.map.lanes ?? []) {
      if (!lane.pts?.length) continue;
      g.strokeStyle = lane.kind === 'bike' ? 'rgba(61,220,132,0.28)' : 'rgba(180,195,220,0.32)';
      g.lineWidth = Math.max(1, (lane.width ?? 3.5) * k * 0.85);
      g.beginPath();
      lane.pts.forEach(([x, y], i) => (i ? g.lineTo((x - x0) * k, (y1 - y) * k) : g.moveTo((x - x0) * k, (y1 - y) * k)));
      g.stroke();
    }
    this.laneCache = { canvas: c, x0, y1, scale: this.scale };
    return this.laneCache;
  }

  private fit(egoX: number | null, egoY: number | null): void {
    if (!this.map) return;
    const [x0, y0, x1, y1] = this.map.bounds;
    const span = Math.max(x1 - x0, y1 - y0, 1);
    if (span <= VIEW_SPAN_MAX || egoX === null || egoY === null) {
      this.cx = (x0 + x1) / 2;
      this.cy = (y0 + y1) / 2;
      this.scale = (this.size - 12) / span;
    } else {
      this.cx = egoX;
      this.cy = egoY;
      this.scale = (this.size - 12) / EGO_WINDOW;
    }
  }

  private X(x: number): number {
    return (this.size / 2 + (x - this.cx) * this.scale) * this.dpr;
  }
  private Y(y: number): number {
    return (this.size / 2 - (y - this.cy) * this.scale) * this.dpr;
  }

  draw(s: StateMsg | null, ego: { x: number; y: number; h: number } | null, poses: Map<AgentId, AgentPose>, focus: Set<AgentId> | null): void {
    const g = this.ctx;
    const W = this.canvas.width;
    g.clearRect(0, 0, W, W);
    if (!this.map) return;
    this.fit(ego?.x ?? null, ego?.y ?? null);
    const d = this.dpr;

    // lanes (cached)
    const lc = this.lanes();
    if (lc) {
      const [x0, y0, x1, y1] = this.map.bounds;
      g.drawImage(lc.canvas, this.X(x0), this.Y(y1), (x1 - x0) * this.scale * d, (y1 - y0) * this.scale * d);
    }
    g.lineCap = 'round';
    g.lineJoin = 'round';

    // route
    const rpts = s?.route?.pts ?? [];
    if (rpts.length > 1) {
      g.strokeStyle = 'rgba(47,134,255,0.95)';
      g.lineWidth = 3 * d;
      g.beginPath();
      rpts.forEach(([x, y], i) => (i ? g.lineTo(this.X(x), this.Y(y)) : g.moveTo(this.X(x), this.Y(y))));
      g.stroke();
    }

    // destinations
    const destName = s?.route?.dest ?? null;
    for (const dst of this.map.destinations ?? []) {
      const active = dst.name === destName;
      const px = this.X(dst.x);
      const py = this.Y(dst.y);
      g.fillStyle = active ? '#ff5a5a' : 'rgba(255,90,90,0.55)';
      g.beginPath();
      g.arc(px, py - 5 * d, (active ? 4.5 : 3.5) * d, 0, Math.PI * 2);
      g.fill();
      g.beginPath();
      g.moveTo(px - 3 * d, py - 4 * d);
      g.lineTo(px + 3 * d, py - 4 * d);
      g.lineTo(px, py + 1 * d);
      g.fill();
    }

    // agents (interpolated poses)
    for (const [id, a] of poses) {
      const px = this.X(a.x);
      const py = this.Y(a.y);
      if (px < -5 || py < -5 || px > W + 5 || py > W + 5) continue;
      const kind = a.kind;
      g.fillStyle =
        a.flags & F_CRASHED ? '#ff2a1a' : a.flags & F_WARN ? '#ff5a4a' : focus?.has(id) ? '#5aa8ff' : kind === K_PED ? '#e6e9ef' : kind === 3 ? '#9fe6bf' : '#aab3c2';
      const r = (kind === K_PED || kind === 3 ? 1.4 : kind === 0 ? 2 : 2.6) * d;
      g.fillRect(px - r, py - r, r * 2, r * 2);
    }

    // ego arrow
    if (ego) {
      const px = this.X(ego.x);
      const py = this.Y(ego.y);
      g.save();
      g.translate(px, py);
      g.rotate(-ego.h);
      g.fillStyle = '#fff';
      g.strokeStyle = '#2f86ff';
      g.lineWidth = 2 * d;
      g.beginPath();
      g.moveTo(7 * d, 0);
      g.lineTo(-5 * d, 5 * d);
      g.lineTo(-2.5 * d, 0);
      g.lineTo(-5 * d, -5 * d);
      g.closePath();
      g.stroke();
      g.fill();
      g.restore();
    }
  }

  private click(e: MouseEvent): void {
    if (!this.map?.destinations?.length) return;
    const r = this.canvas.getBoundingClientRect();
    const sx = ((e.clientX - r.left) / r.width) * this.size;
    const sy = ((e.clientY - r.top) / r.height) * this.size;
    const wx = this.cx + (sx - this.size / 2) / this.scale;
    const wy = this.cy - (sy - this.size / 2) / this.scale;
    let best: Destination | null = null;
    let bd = Infinity;
    for (const d of this.map.destinations) {
      const dd = Math.hypot(d.x - wx, d.y - wy);
      if (dd < bd) {
        bd = dd;
        best = d;
      }
    }
    if (best) this.onPick(best);
  }
}
