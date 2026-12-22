import './style.css';
import { Timeline } from './frames';
import { SimSocket } from './net';
import { Pacer, softwareNotice } from './power';
import { World } from './scene/world';
import type { CamMode } from './scene/camera';
import type { MapData, ServerMsg, StateMsg } from './types';
import { CamStrip } from './ui/camstrip';
import { Controls } from './ui/controls';
import { IncidentList } from './ui/incidents';
import { Brain2Strip } from './ui/brain2';
import { $ } from './ui/format';
import { Hud } from './ui/hud';
import { Minimap } from './ui/minimap';
import { ScenarioBanner } from './ui/scenario';
import { StatusView } from './ui/status';
import { ThinkingPanel } from './ui/thinking';

const CAM_LABEL: Record<CamMode, string> = { chase: 'Chase cam · C', top: 'Top-down · C', orbit: 'Free orbit · C' };

const socket = new SimSocket();
const timeline = new Timeline();
const world = new World($('#scene-host'));
const hud = new Hud();
const thinking = new ThinkingPanel();
const status = new StatusView(socket.url);
const minimap = new Minimap($<HTMLCanvasElement>('#minimap'));
const camBtn = $<HTMLButtonElement>('#cam-btn');
const crashFlash = $('#crash-flash');

const strip = new CamStrip(world.cams, {
  poses: world.agents.poses,
  perception: () => timeline.shown?.perception ?? null,
  ego: () => world.egoPose,
});

const camLabel = () => {
  const c = world.cams.mainName;
  camBtn.textContent = c ? `${c[0].toUpperCase()}${c.slice(1)} camera · C` : CAM_LABEL[world.rig.mode];
};
/** C: leave a camera main view, else cycle the 3D rig */
const cycleCamera = () => {
  if (world.cams.mainName) world.cams.setMain(null);
  else world.rig.cycle();
  strip.syncMain();
  camLabel();
};
camBtn.addEventListener('click', cycleCamera);
strip.onPickMain = (name) => {
  world.cams.setMain(name);
  strip.syncMain();
  camLabel();
};

const controls = new Controls((c) => socket.send(c), {
  cycleCamera,
  setShowCandidates: (on) => {
    world.overlays.showCandidates = on;
    world.refreshPlan(timeline);
  },
  setShowPredictions: (on) => {
    world.overlays.showPredictions = on;
    world.refreshPlan(timeline);
  },
  setShowStrip: (on) => strip.setVisible(on),
  setShowFov: (on) => (world.coverage.group.visible = on),
});
minimap.onPick = (d) => controls.pickDestination(d.id);
new IncidentList((c) => socket.send(c));
new Brain2Strip();
const banner = new ScenarioBanner(
  (c) => socket.send(c),
  () => controls.resetCurrent(),
);

world.onCrash = () => {
  // restart the CSS flash animation
  crashFlash.classList.remove('go');
  void crashFlash.offsetWidth;
  crashFlash.classList.add('go');
};

let map: MapData | null = null;
let last = performance.now();
let fps = 60;
let lastStatus = 0;

function onMap(m: MapData): void {
  map = m;
  timeline.clear();
  world.setMap(m);
  strip.setRig();
  camLabel();
  minimap.setMap(m);
  controls.setMap(m);
  thinking.reset(m.name);
  status.mapReady();
  // everything is drawn: the raw shapes of the city (most of what was sent) are not needed any more
  const raw = m as unknown as Record<string, unknown>;
  for (const k of ['surfaces', 'marks', 'crosswalks', 'stoplines', 'buildings', 'building_z', 'terrain', 'piers', 'decks']) delete raw[k];
}

/** arrival: buffer the frame; deltas (events) and toggles are applied immediately */
function onState(s: StateMsg): void {
  if (!map) return; // state before the first map can't be placed; wait
  timeline.push(s);
  if (s.events?.length) {
    thinking.addEvents(s.events);
    for (const ev of s.events) if (ev.kind === 'collision') world.noteCollision(ev.t);
  }
  controls.sync(s);
}

/** the displayed (time-aligned) frame changed: refresh HUD, panels and minimap */
function onShown(now: number): void {
  const f = timeline.shown;
  if (!f) return;
  const s = f.state;
  hud.update(s);
  hud.perception(f.perception);
  banner.update(s.scenario);
  thinking.update(s, now);
  minimap.draw(s, world.egoPose ?? s.ego, world.agents.poses, f.focus);
}

socket.onMessage = (msg: ServerMsg) => {
  switch (msg.type) {
    case 'hello':
      controls.setHello(msg);
      break;
    case 'map':
      if (msg.map) onMap(msg.map);
      break;
    case 'state':
      onState(msg);
      break;
    default:
      break;
  }
};
/** nobody can see a hidden tab: let the sim rest until it is shown again */
const tellWatching = () => socket.send({ cmd: 'watching', on: !document.hidden });
document.addEventListener('visibilitychange', tellWatching);
/** the server came back (it was restarted after a change): if the page itself changed too, load the new one */
let opened = 0;
async function reloadIfNewBuild(): Promise<void> {
  try {
    const html = await (await fetch('/', { cache: 'no-store' })).text();
    const theirs = html.match(/assets\/main-[\w-]+\.js/)?.[0];
    const mine = Array.from(document.scripts, (s) => s.src).find((s) => /assets\/main-/.test(s));
    if (theirs && mine && !mine.endsWith(theirs)) location.reload();
  } catch {
    // offline or mid-restart: the next reconnect checks again
  }
}
socket.onStatus = (s) => {
  updateStatus(performance.now());
  if (s === 'open' && document.hidden) tellWatching();
  if (s === 'open' && opened++ > 0) void reloadIfNewBuild();
};

// the scene's vertices live on the graphics chip only: if the system takes it away, load again
document.querySelector('#scene-host canvas')?.addEventListener('webglcontextrestored', () => location.reload());

// ── render loop

function updateStatus(now: number): void {
  status.update(socket.status, socket.retryAt, timeline.hz, fps, timeline.age(now));
}

/** per-frame main-thread CPU time of the render loop (ms), ring buffer for diagnostics: fsd.perf */
const perf = { cpu: new Float32Array(1024), n: 0 };

const pacer = new Pacer(world.software);

function loop(now: number): void {
  requestAnimationFrame(loop);
  if (!pacer.due(now)) return;
  const c0 = performance.now();
  const dt = Math.min(0.1, Math.max(0.001, (now - last) / 1000));
  last = now;
  fps += (1 / dt - fps) * 0.05;
  if (world.frame(dt, now, timeline)) onShown(now);
  hud.tick(timeline.shown?.state ?? null, now, world.egoPose?.v ?? null);
  if (now - lastStatus > 250) {
    lastStatus = now;
    updateStatus(now);
  }
  perf.cpu[perf.n++ & 1023] = performance.now() - c0;
}
/**
 * A window without a graphics chip (a hidden / headless browser) would draw this city on the processor and
 * take several cores doing it, with nobody looking. There the page stays parked: no connection (so the
 * simulation rests too) and no drawing, until someone asks for it.
 */
function start(): void {
  socket.connect();
  requestAnimationFrame(loop);
}
if (world.software && !new URLSearchParams(location.search).has('soft')) softwareNotice($('#scene-host'), start);
else start();

// debug handle for the console / automated checks
(window as unknown as { fsd: unknown }).fsd = { world, timeline, frames: timeline, socket, controls, hud, banner, strip, perf };
