// True-render inspector: builds the SAME static scene as the live app (World + buildMap + signals + sky), in
// clear daylight, with no websocket and no animation loop. Renders each requested view exactly once into a
// tile of one contact-sheet canvas, then sets document.title = 'inspect:done' and window.__inspectDone.
//
//   inspect.html?map=<url of map JSON>&views=<url of [{name, pos:[x,y,z], target:[x,y,z], fov?}]>
//                [&tw=640&th=400&cols=3] [&look=day|dusk] [&state=<url of one state message>]
//                [&post=<url>]   the finished sheet is POSTed there as a PNG (eval/inspect3d.py)
//                [&done=<url>]   pinged with ?info=<json> when finished (or failed)
//
// Positions are simulator coordinates (x east, y north, z up, metres); three.js is (x, z, -y).
import * as THREE from 'three';
import { Timeline } from './frames';
import { L_MAIN } from './scene/layers';
import { World } from './scene/world';
import type { MapData, SignalState, StateMsg } from './types';

interface View {
  name?: string;
  pos: [number, number, number];
  target: [number, number, number];
  fov?: number;
}

interface Info {
  ok: boolean;
  error?: string;
  views: number;
  tile: [number, number];
  sheet: [number, number];
  buildMs?: number;
  renderMs?: number[];
  stats?: unknown;
  gl?: string;
  tris?: number[];
}

const q = new URLSearchParams(location.search);
const int = (k: string, d: number) => {
  const v = Number.parseInt(q.get(k) ?? '', 10);
  return Number.isFinite(v) && v > 0 ? v : d;
};
const TW = int('tw', 640);
const TH = int('th', 400);
const COLS = int('cols', 3);

const sheet = document.getElementById('sheet') as HTMLCanvasElement;
const host = document.getElementById('scene-host') as HTMLDivElement;
const info: Info = { ok: false, views: 0, tile: [TW, TH], sheet: [COLS * TW, TH] };

function label(g: CanvasRenderingContext2D, x: number, y: number, text: string, color = '#ffffff'): void {
  g.font = '600 15px "SF Mono", Menlo, Consolas, monospace';
  g.textBaseline = 'top';
  const w = Math.ceil(g.measureText(text).width) + 12;
  g.fillStyle = 'rgba(8,10,14,0.78)';
  g.fillRect(x, y, w, 24);
  g.fillStyle = color;
  g.fillText(text, x + 6, y + 5);
}

async function getJson<T>(url: string | null, what: string): Promise<T> {
  if (!url) throw new Error(`missing URL parameter "${what}"`);
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${what}: HTTP ${r.status} for ${url}`);
  return (await r.json()) as T;
}

async function run(): Promise<void> {
  const [rawMap, views, state] = await Promise.all([
    getJson<MapData | { map: MapData }>(q.get('map'), 'map'),
    getJson<View[]>(q.get('views'), 'views'),
    q.get('state') ? getJson<StateMsg>(q.get('state'), 'state') : Promise.resolve(null),
  ]);
  const map: MapData = (rawMap as { map?: MapData }).map ?? (rawMap as MapData);
  if (!Array.isArray(views) || !views.length) throw new Error('views: expected a non-empty JSON array');

  const rows = Math.ceil(views.length / COLS);
  sheet.width = COLS * TW;
  sheet.height = rows * TH;
  sheet.style.width = `${sheet.width}px`;
  sheet.style.height = `${sheet.height}px`;
  info.views = views.length;
  info.sheet = [sheet.width, sheet.height];
  const g = sheet.getContext('2d')!;
  g.fillStyle = '#0b0e13';
  g.fillRect(0, 0, sheet.width, sheet.height);

  host.style.width = `${TW}px`;
  host.style.height = `${TH}px`;
  // everything from here to the last drawImage is one synchronous task: the scene is built once and each
  // view is rendered once and copied out immediately (no render loop, no resize in between)
  const t0 = performance.now();
  const world = new World(host);
  world.setLook(q.get('look') === 'dusk' ? 'dusk' : 'day');
  world.renderer.setPixelRatio(1);
  world.renderer.setSize(TW, TH, false);
  world.setMap(map);
  // lamps: show a plausible phase so the heads read as signals
  const phase: Record<string, SignalState> = {};
  for (const s of map.signals ?? []) phase[s.id] = { ns: 'G', ns_left: 'R', ew: 'R', ew_left: 'R' };
  world.signals.update(phase);
  if (state) world.freeze(state, new Timeline());
  info.buildMs = Math.round(performance.now() - t0);
  info.stats = world.mapStats();
  const gl = world.renderer.getContext();
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  info.gl = String(dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));

  const cam = new THREE.PerspectiveCamera(55, TW / TH, 0.5, 9000);
  cam.layers.enable(L_MAIN);
  info.renderMs = [];
  info.tris = [];
  views.forEach((v, i) => {
    const t1 = performance.now();
    cam.fov = Number(v.fov) > 0 ? Number(v.fov) : 55;
    cam.up.set(0, 1, 0);
    cam.position.set(v.pos[0], v.pos[2], -v.pos[1]);
    const tx = v.target[0];
    const ty = v.target[2];
    const tz = -v.target[1];
    // straight down: pick a stable "up" (north)
    if (Math.hypot(tx - cam.position.x, tz - cam.position.z) < 1e-3) cam.up.set(0, 0, -1);
    cam.lookAt(tx, ty, tz);
    cam.updateProjectionMatrix();
    world.renderer.render(world.scene, cam);
    const x = (i % COLS) * TW;
    const y = Math.floor(i / COLS) * TH;
    g.drawImage(world.renderer.domElement, x, y, TW, TH);
    g.strokeStyle = '#0b0e13';
    g.lineWidth = 2;
    g.strokeRect(x + 1, y + 1, TW - 2, TH - 2);
    label(g, x + 6, y + 6, v.name ?? `view ${i}`);
    info.renderMs!.push(Math.round(performance.now() - t1));
    info.tris!.push(world.renderer.info.render.triangles);
  });
  info.ok = true;
  (window as unknown as { __inspect: unknown }).__inspect = { world, map, views };
}

async function finish(): Promise<void> {
  const post = q.get('post');
  if (post) {
    const blob = await new Promise<Blob | null>((res) => sheet.toBlob(res, 'image/png'));
    if (blob) await fetch(post, { method: 'POST', body: blob, headers: { 'Content-Type': 'image/png' } }).catch(() => undefined);
  }
  const done = q.get('done');
  if (done) await fetch(`${done}${done.includes('?') ? '&' : '?'}info=${encodeURIComponent(JSON.stringify(info))}`).catch(() => undefined);
  (window as unknown as { __inspectInfo: Info }).__inspectInfo = info;
  (window as unknown as { __inspectDone: boolean }).__inspectDone = true;
  document.title = info.ok ? 'inspect:done' : 'inspect:error';
}

run()
  .catch((e: unknown) => {
    const msg = e instanceof Error ? `${e.message}\n${e.stack ?? ''}` : String(e);
    info.error = msg;
    console.error('[inspect]', msg);
    if (!sheet.width || sheet.width < 600) {
      sheet.width = COLS * TW;
      sheet.height = TH;
    }
    const g = sheet.getContext('2d')!;
    g.fillStyle = '#300';
    g.fillRect(0, 0, sheet.width, sheet.height);
    msg.split('\n').slice(0, 14).forEach((line, i) => label(g, 8, 8 + i * 26, line.slice(0, 200), '#ffb0a8'));
  })
  .finally(finish);
