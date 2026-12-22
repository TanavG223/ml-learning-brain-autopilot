// 2nd Brain — an Obsidian-style force graph of the vault (brain2/), polled live from the sim server.
import './brain.css';

type GNode = {
  id: string; kind: string; title: string; confidence: number | null; status: string;
  updated: number; hits: number; tag?: string | null;
};
type GEdge = { src: string; dst: string; rel: string; w: number };
type Graph = { nodes: GNode[]; edges: GEdge[]; stats: { by_kind: Record<string, number>; revisions: number; superseded: number; updated: number | null } };
type Link = { id: string; rel: string; dir: 'in' | 'out'; title: string; kind: string; status: string };
type Rev = { ts: number; title: string; body: string; confidence: number | null; status: string; reason: string };
type Note = GNode & { body: string; data: Record<string, unknown>; created: number; links: Link[]; revisions: Rev[] };

type SimNode = GNode & { x: number; y: number; vx: number; vy: number; deg: number; fixed: boolean; born: number };

// Which notes change how the car drives. Everything else is a record for people to read.
const DRIVES = new Set(['belief:blinker_then_lc', 'belief:hardbrake_repeat']);
const role = (n: { id: string; kind: string }) =>
  DRIVES.has(n.id) ? 'Used while driving' : n.kind === 'model' ? 'About a model the car uses' : 'Log only: does not affect driving';

const KIND: Record<string, { color: string; label: string }> = {
  hub: { color: '#e8ecf2', label: 'Hubs' },
  crash: { color: '#ff5a5a', label: 'Crashes' },
  variant: { color: '#7986cb', label: 'Re-runs / variants' },
  lesson: { color: '#3ddc84', label: 'Lessons' },
  belief: { color: '#c792ea', label: 'Beliefs' },
  concept: { color: '#ffd166', label: 'Concepts' },
  thought: { color: '#9aa4b6', label: 'Thoughts' },
  cause: { color: '#ff8a65', label: 'Causes' },
  family: { color: '#5aa8ff', label: 'Scenario families' },
  real_crash: { color: '#ffb020', label: 'Real-world crashes' },
  model: { color: '#4dd0e1', label: 'Models' },
  exam: { color: '#26a69a', label: 'Exams' },
  run: { color: '#90a4ae', label: 'Stress runs' },
  category: { color: '#f06292', label: 'Verdicts' },
  agent_kind: { color: '#aed581', label: 'Road users' },
};
const STATUS_COLOR: Record<string, string> = {
  open: '#ff5a5a', fixed: '#3ddc84', fixed_partly: '#9be36b', unavoidable: '#ffb020', regressed: '#ff4fd8',
  sim_bug: '#90a4ae', unclear: '#b0b8c6', pass: '#3ddc84', fail: '#ff5a5a', superseded: '#5c6370',
};
const API = (p: string) => new URL(`api/brain2/${p}`, location.href.replace(/brain\.html.*$/, '')).toString();

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('b-canvas');
const ctx = canvas.getContext('2d')!;
const tip = $<HTMLDivElement>('b-tip');

const nodes = new Map<string, SimNode>();
let edges: { a: SimNode; b: SimNode; rel: string }[] = [];
const adj = new Map<string, Set<string>>();
const hidden = new Set<string>(['thought']); // thoughts are many: start hidden, toggle on
let search = '';
let hover: SimNode | null = null;
let selected: string | null = null;
let alpha = 1;
let view = { x: 0, y: 0, k: 0.6 };
let dpr = 1;
let lastStats = '';
let firstLoad = true;

// ---------------------------------------------------------------- data
async function load() {
  const live = $<HTMLSpanElement>('b-live');
  try {
    const r = await fetch(API('graph?limit=3000'));
    const g = (await r.json()) as Graph;
    merge(g);
    live.classList.remove('off');
  } catch {
    live.classList.add('off');
  }
}

function merge(g: Graph) {
  const now = performance.now();
  const seen = new Set<string>();
  let added = 0;
  for (const n of g.nodes) {
    seen.add(n.id);
    const cur = nodes.get(n.id);
    if (cur) {
      if (cur.updated !== n.updated && !firstLoad) cur.born = now; // pulse: it just learned something here
      Object.assign(cur, n);
    } else {
      const nb = g.edges.find((e) => e.src === n.id || e.dst === n.id);
      const anchor = nb ? nodes.get(nb.src === n.id ? nb.dst : nb.src) : undefined;
      const a = Math.random() * Math.PI * 2;
      const r0 = anchor ? 30 : 300 * Math.sqrt(Math.random());
      nodes.set(n.id, {
        ...n, x: (anchor?.x ?? 0) + Math.cos(a) * r0, y: (anchor?.y ?? 0) + Math.sin(a) * r0, vx: 0, vy: 0,
        deg: 0, fixed: false, born: firstLoad ? -1e9 : now,
      });
      added++;
    }
  }
  for (const id of [...nodes.keys()]) if (!seen.has(id)) nodes.delete(id);
  edges = [];
  adj.clear();
  for (const n of nodes.values()) n.deg = 0;
  for (const e of g.edges) {
    const a = nodes.get(e.src), b = nodes.get(e.dst);
    if (!a || !b) continue;
    edges.push({ a, b, rel: e.rel });
    a.deg++; b.deg++;
    (adj.get(a.id) ?? adj.set(a.id, new Set()).get(a.id)!).add(b.id);
    (adj.get(b.id) ?? adj.set(b.id, new Set()).get(b.id)!).add(a.id);
  }
  if (added) alpha = Math.max(alpha, firstLoad ? 1 : 0.35);
  const s = g.stats;
  const txt = `${g.nodes.length} notes · ${g.edges.length} links · ${s.revisions} revisions · ${s.superseded} overridden`;
  if (txt !== lastStats) { $('b-stats').textContent = txt; lastStats = txt; }
  renderKinds(s.by_kind);
  if (firstLoad) { firstLoad = false; setTimeout(fit, 1600); }
}

async function loadFeed() {
  try {
    const r = await fetch(API('recent?n=24'));
    const { items } = (await r.json()) as { items: { node_id: string; ts: number; reason: string; title: string; kind: string }[] };
    const ul = $<HTMLUListElement>('b-feed-list');
    ul.replaceChildren(...items.map((it) => {
      const li = document.createElement('li');
      const dot = document.createElement('i');
      dot.style.background = KIND[it.kind]?.color ?? '#888';
      const t = document.createElement('span');
      t.className = 'when';
      t.textContent = ago(it.ts);
      const b = document.createElement('b');
      b.textContent = it.title;
      const r2 = document.createElement('small');
      r2.textContent = it.reason;
      li.append(dot, t, b, r2);
      li.onclick = () => select(it.node_id, true);
      return li;
    }));
  } catch { /* server restarting */ }
}

function ago(ts: number) {
  const s = Date.now() / 1000 - ts;
  if (s < 60) return `${Math.max(0, Math.round(s))}s`;
  if (s < 3600) return `${Math.round(s / 60)}m`;
  if (s < 86400) return `${Math.round(s / 3600)}h`;
  return `${Math.round(s / 86400)}d`;
}

// ---------------------------------------------------------------- kinds filter
let kindsKey = '';
function renderKinds(by: Record<string, number>) {
  const key = JSON.stringify(by) + [...hidden].join();
  if (key === kindsKey) return;
  kindsKey = key;
  const nav = $('b-kinds');
  nav.replaceChildren(...Object.keys(KIND).filter((k) => by[k]).map((k) => {
    const b = document.createElement('button');
    b.className = 'chip' + (hidden.has(k) ? ' off' : '');
    b.style.setProperty('--c', KIND[k].color);
    b.innerHTML = `<i></i>${KIND[k].label} <small>${by[k]}</small>`;
    b.onclick = () => { hidden.has(k) ? hidden.delete(k) : hidden.add(k); kindsKey = ''; renderKinds(by); alpha = Math.max(alpha, 0.3); };
    return b;
  }));
}

const visible = (n: SimNode) => !hidden.has(n.kind) || n.id === selected;
const matches = (n: SimNode) => !search || n.title.toLowerCase().includes(search) || n.id.toLowerCase().includes(search);

// ---------------------------------------------------------------- physics
function radius(n: SimNode) {
  if (n.kind === 'hub') return 9;
  if (n.kind === 'thought' || n.kind === 'variant') return 2.6 + Math.sqrt(n.deg) * 0.5;
  return 3.4 + Math.sqrt(n.deg) * 1.25;
}

function tick() {
  if (alpha < 0.005) return;
  const arr = [...nodes.values()].filter(visible);
  const n = arr.length;
  // repulsion (grid-bucketed: only near neighbours, plus a weak global pull to centre)
  const cell = 90;
  const grid = new Map<string, SimNode[]>();
  for (const p of arr) {
    const key = `${Math.floor(p.x / cell)},${Math.floor(p.y / cell)}`;
    (grid.get(key) ?? grid.set(key, []).get(key)!).push(p);
  }
  for (const p of arr) {
    const gx = Math.floor(p.x / cell), gy = Math.floor(p.y / cell);
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      const bucket = grid.get(`${gx + dx},${gy + dy}`);
      if (!bucket) continue;
      for (const q of bucket) {
        if (q === p) continue;
        let ddx = p.x - q.x, ddy = p.y - q.y;
        let d2 = ddx * ddx + ddy * ddy;
        if (d2 < 0.01) { ddx = Math.random() - 0.5; ddy = Math.random() - 0.5; d2 = 0.5; }
        if (d2 > cell * cell) continue;
        const f = (900 * alpha) / d2;
        p.vx += ddx * f * 0.5; p.vy += ddy * f * 0.5;
      }
    }
    p.vx -= p.x * 0.0035 * alpha; p.vy -= p.y * 0.0035 * alpha;
  }
  // springs
  for (const e of edges) {
    if (!visible(e.a) || !visible(e.b)) continue;
    const dx = e.b.x - e.a.x, dy = e.b.y - e.a.y;
    const d = Math.sqrt(dx * dx + dy * dy) || 1;
    const rest = e.a.kind === 'hub' || e.b.kind === 'hub' ? 110 : 46;
    const hubby = Math.max(e.a.deg, e.b.deg);
    const k = (0.045 / Math.sqrt(Math.max(1, Math.min(e.a.deg, e.b.deg)))) * alpha * (hubby > 40 ? 0.6 : 1);
    const f = (d - rest) * k;
    const fx = (dx / d) * f, fy = (dy / d) * f;
    e.a.vx += fx; e.a.vy += fy; e.b.vx -= fx; e.b.vy -= fy;
  }
  for (const p of arr) {
    if (p.fixed) { p.vx = p.vy = 0; continue; }
    p.vx *= 0.6; p.vy *= 0.6;
    const sp = Math.hypot(p.vx, p.vy);
    if (sp > 30) { p.vx *= 30 / sp; p.vy *= 30 / sp; }
    p.x += p.vx; p.y += p.vy;
  }
  alpha *= n > 600 ? 0.985 : 0.99;
}

// ---------------------------------------------------------------- drawing
function resize() {
  dpr = Math.min(2, window.devicePixelRatio || 1);
  const r = canvas.getBoundingClientRect();
  canvas.width = Math.round(r.width * dpr);
  canvas.height = Math.round(r.height * dpr);
}

function toWorld(sx: number, sy: number) {
  const r = canvas.getBoundingClientRect();
  return [(sx - r.width / 2) / view.k - view.x, (sy - r.height / 2) / view.k - view.y];
}

function draw() {
  const W = canvas.width, H = canvas.height;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.setTransform(dpr * view.k, 0, 0, dpr * view.k, dpr * (W / dpr / 2 + view.x * view.k), dpr * (H / dpr / 2 + view.y * view.k));
  const focus = hover?.id ?? selected;
  const near = focus ? adj.get(focus) ?? new Set<string>() : null;
  const now = performance.now();
  // edges
  ctx.lineWidth = 0.8 / view.k;
  for (const e of edges) {
    if (!visible(e.a) || !visible(e.b)) continue;
    const lit = focus && (e.a.id === focus || e.b.id === focus);
    const dim = (focus && !lit) || (search && !(matches(e.a) || matches(e.b)));
    ctx.strokeStyle = lit ? 'rgba(160,190,255,0.85)' : dim ? 'rgba(255,255,255,0.03)'
      : e.rel === 'supersedes' ? 'rgba(199,146,234,0.55)' : 'rgba(255,255,255,0.10)';
    if (e.rel === 'supersedes') ctx.setLineDash([4 / view.k, 3 / view.k]);
    ctx.beginPath(); ctx.moveTo(e.a.x, e.a.y); ctx.lineTo(e.b.x, e.b.y); ctx.stroke();
    ctx.setLineDash([]);
  }
  // nodes
  const labels: SimNode[] = [];
  for (const n of nodes.values()) {
    if (!visible(n)) continue;
    const r = radius(n);
    const isF = n.id === focus || n.id === selected;
    const dim = (near && !isF && !near.has(n.id)) || (search && !matches(n));
    const col = KIND[n.kind]?.color ?? '#888';
    ctx.globalAlpha = dim ? 0.12 : 1;
    const age = now - n.born;
    if (age < 6000) { // just learned: pulse ring
      const t = age / 6000;
      ctx.strokeStyle = col; ctx.lineWidth = 2 / view.k; ctx.globalAlpha = (1 - t) * 0.9;
      ctx.beginPath(); ctx.arc(n.x, n.y, r + 4 + t * 22, 0, Math.PI * 2); ctx.stroke();
      ctx.globalAlpha = dim ? 0.12 : 1;
    }
    if (n.status === 'superseded') {
      ctx.strokeStyle = '#6b7280'; ctx.lineWidth = 1.4 / view.k; ctx.setLineDash([2 / view.k, 2 / view.k]);
      ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    } else {
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, Math.PI * 2); ctx.fill();
      const sc = STATUS_COLOR[n.status];
      if (sc && (n.kind === 'crash' || n.kind === 'variant') ) {
        ctx.strokeStyle = sc; ctx.lineWidth = 2 / view.k;
        ctx.beginPath(); ctx.arc(n.x, n.y, r + 2 / view.k + 1, 0, Math.PI * 2); ctx.stroke();
      }
    }
    if (isF) {
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5 / view.k;
      ctx.beginPath(); ctx.arc(n.x, n.y, r + 3, 0, Math.PI * 2); ctx.stroke();
    }
    const showLabel = isF || (near && near.has(n.id)) || n.kind === 'hub' || (search && matches(n))
      || view.k > 1.6 || (view.k > 0.9 && n.deg > 6);
    if (showLabel && !dim) labels.push(n);
  }
  ctx.globalAlpha = 1;
  ctx.font = `${11 / view.k}px Inter, -apple-system, system-ui, sans-serif`;
  ctx.textAlign = 'center';
  for (const n of labels) {
    const t = n.title.length > 46 ? n.title.slice(0, 44) + '…' : n.title;
    const y = n.y + radius(n) + 12 / view.k;
    ctx.fillStyle = 'rgba(7,9,13,0.75)';
    const w = ctx.measureText(t).width;
    ctx.fillRect(n.x - w / 2 - 2 / view.k, y - 10 / view.k, w + 4 / view.k, 13 / view.k);
    ctx.fillStyle = n.status === 'superseded' ? '#8a94a6' : n.kind === 'hub' ? '#fff' : '#cfd6e2';
    ctx.fillText(t, n.x, y);
    if (n.status === 'superseded') {
      ctx.strokeStyle = '#8a94a6'; ctx.lineWidth = 1 / view.k;
      ctx.beginPath(); ctx.moveTo(n.x - w / 2, y - 3.5 / view.k); ctx.lineTo(n.x + w / 2, y - 3.5 / view.k); ctx.stroke();
    }
  }
}

function frame() {
  tick();
  draw();
  requestAnimationFrame(frame);
}

function fit() {
  const arr = [...nodes.values()].filter(visible);
  if (!arr.length) return;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const n of arr) { x0 = Math.min(x0, n.x); y0 = Math.min(y0, n.y); x1 = Math.max(x1, n.x); y1 = Math.max(y1, n.y); }
  const r = canvas.getBoundingClientRect();
  view.k = Math.min(2.2, 0.9 * Math.min(r.width / Math.max(80, x1 - x0), r.height / Math.max(80, y1 - y0)));
  view.x = -(x0 + x1) / 2; view.y = -(y0 + y1) / 2;
}

// ---------------------------------------------------------------- interaction
function pick(sx: number, sy: number): SimNode | null {
  const [wx, wy] = toWorld(sx, sy);
  let best: SimNode | null = null, bd = Infinity;
  for (const n of nodes.values()) {
    if (!visible(n)) continue;
    const d = Math.hypot(n.x - wx, n.y - wy);
    const r = radius(n) + 5 / view.k;
    if (d < r && d < bd) { best = n; bd = d; }
  }
  return best;
}

let drag: { node: SimNode | null; sx: number; sy: number; vx: number; vy: number; moved: boolean } | null = null;
canvas.addEventListener('pointerdown', (e) => {
  const r = canvas.getBoundingClientRect();
  const sx = e.clientX - r.left, sy = e.clientY - r.top;
  const n = pick(sx, sy);
  drag = { node: n, sx, sy, vx: view.x, vy: view.y, moved: false };
  if (n) { n.fixed = true; alpha = Math.max(alpha, 0.2); }
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointermove', (e) => {
  const r = canvas.getBoundingClientRect();
  const sx = e.clientX - r.left, sy = e.clientY - r.top;
  if (drag) {
    if (Math.hypot(sx - drag.sx, sy - drag.sy) > 3) drag.moved = true;
    if (drag.node) {
      const [wx, wy] = toWorld(sx, sy);
      drag.node.x = wx; drag.node.y = wy; alpha = Math.max(alpha, 0.15);
    } else {
      view.x = drag.vx + (sx - drag.sx) / view.k; view.y = drag.vy + (sy - drag.sy) / view.k;
    }
    return;
  }
  const n = pick(sx, sy);
  hover = n;
  canvas.style.cursor = n ? 'pointer' : 'grab';
  if (n) {
    tip.hidden = false;
    tip.style.left = `${sx + 14}px`; tip.style.top = `${sy + 10}px`;
    tip.innerHTML = `<i style="background:${KIND[n.kind]?.color}"></i><b></b><small>${KIND[n.kind]?.label ?? n.kind}${n.status !== 'active' ? ' · ' + n.status : ''}${n.confidence != null ? ` · ${(n.confidence * 100).toFixed(0)}%` : ''}</small>`;
    tip.querySelector('b')!.textContent = n.title;
  } else tip.hidden = true;
});
canvas.addEventListener('pointerup', () => {
  if (drag?.node) { drag.node.fixed = false; if (!drag.moved) select(drag.node.id, false); }
  else if (drag && !drag.moved) { selected = null; showEmpty(); }
  drag = null;
});
canvas.addEventListener('pointerleave', () => { hover = null; tip.hidden = true; });
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  const r = canvas.getBoundingClientRect();
  const sx = e.clientX - r.left, sy = e.clientY - r.top;
  const [wx, wy] = toWorld(sx, sy);
  view.k = Math.max(0.08, Math.min(6, view.k * Math.exp(-e.deltaY * 0.0015)));
  view.x = (sx - r.width / 2) / view.k - wx; view.y = (sy - r.height / 2) / view.k - wy;
}, { passive: false });

$<HTMLInputElement>('b-search').addEventListener('input', (e) => {
  search = (e.target as HTMLInputElement).value.trim().toLowerCase();
});
$('b-fit').onclick = fit;
$('b-ingest').onclick = async () => {
  const b = $<HTMLButtonElement>('b-ingest');
  b.disabled = true; b.textContent = 'Ingesting…';
  try { await fetch(API('ingest'), { method: 'POST' }); } catch { /* */ }
  setTimeout(() => { b.disabled = false; b.textContent = 'Ingest'; load(); loadFeed(); }, 4000);
};
window.addEventListener('resize', resize);

// ---------------------------------------------------------------- note panel
const panel = $('b-note');
function showEmpty() {
  panel.querySelector('.b-empty')?.removeAttribute('hidden');
  panel.querySelector('.b-card')?.remove();
}

async function select(id: string, center: boolean) {
  selected = id;
  const n = nodes.get(id);
  if (n && hidden.has(n.kind)) { hidden.delete(n.kind); kindsKey = ''; }
  if (center && n) { view.x = -n.x; view.y = -n.y; view.k = Math.max(view.k, 1.2); }
  let note: Note;
  try {
    note = (await (await fetch(API(`note?id=${encodeURIComponent(id)}`))).json()) as Note;
  } catch { return; }
  if (selected !== id || !note || (note as unknown as { error?: string }).error) return;
  panel.querySelector('.b-empty')?.setAttribute('hidden', '');
  panel.querySelector('.b-card')?.remove();
  const card = document.createElement('div');
  card.className = 'b-card';
  const col = KIND[note.kind]?.color ?? '#888';
  const conf = note.confidence;
  card.innerHTML = `
    <div class="b-kind" style="--c:${col}"><i></i>${KIND[note.kind]?.label ?? note.kind}
      <span class="b-status" style="--s:${STATUS_COLOR[note.status] ?? '#3a4150'}">${note.status}</span></div>
    <h2 class="${note.status === 'superseded' ? 'struck' : ''}"></h2>
    ${conf != null ? `<div class="b-conf" title="${note.kind === 'concept' ? 'how often no collision followed; not a measure of whether the idea was good' : 'confidence'}"><span style="width:${Math.round(conf * 100)}%"></span><small>${(conf * 100).toFixed(0)}% ${note.kind === 'concept' || note.kind === 'thought' ? 'no collision within 4 s' : 'confidence'}</small></div>` : ''}
    <div class="b-role${DRIVES.has(note.id) ? ' on' : ''}">${role(note)}</div>
    <div class="b-meta">created ${ago(note.created)} ago · updated ${ago(note.updated)} ago · seen ${note.hits}×</div>
    <div class="b-body"></div>
    <h3>Links <small>${note.links.length}</small></h3>
    <ul class="b-links"></ul>
    <h3>History <small>${note.revisions.length} revision${note.revisions.length === 1 ? '' : 's'}</small></h3>
    <ol class="b-revs"></ol>`;
  card.querySelector('h2')!.textContent = note.title;
  card.querySelector('.b-body')!.innerHTML = md(note.body || '');
  const ul = card.querySelector('.b-links')!;
  const groups = new Map<string, Link[]>();
  for (const l of note.links) {
    const k = `${l.dir === 'out' ? '' : '← '}${l.rel.replace(/_/g, ' ')}`;
    (groups.get(k) ?? groups.set(k, []).get(k)!).push(l);
  }
  for (const [rel, ls] of groups) {
    const li = document.createElement('li');
    li.innerHTML = `<small>${rel}</small>`;
    for (const l of ls.slice(0, 40)) {
      const a = document.createElement('a');
      a.href = '#';
      a.className = l.status === 'superseded' ? 'struck' : '';
      a.style.setProperty('--c', KIND[l.kind]?.color ?? '#888');
      a.textContent = l.title;
      a.onclick = (ev) => { ev.preventDefault(); select(l.id, true); };
      li.append(a);
    }
    if (ls.length > 40) li.append(Object.assign(document.createElement('small'), { textContent: ` +${ls.length - 40} more` }));
    ul.append(li);
  }
  const ol = card.querySelector('.b-revs')!;
  for (const r of note.revisions) {
    const li = document.createElement('li');
    li.className = r.status === 'superseded' ? 'sup' : '';
    li.innerHTML = `<span class="when">${new Date(r.ts * 1000).toLocaleString()}</span><b></b>${r.confidence != null ? `<small>${(r.confidence * 100).toFixed(0)}%</small>` : ''}<div></div>`;
    li.querySelector('b')!.textContent = r.reason || 'updated';
    li.querySelector('div')!.textContent = r.title;
    ol.append(li);
  }
  panel.append(card);
  panel.scrollTop = 0;
}

function esc(s: string) {
  return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
}
function inline(s: string) {
  return esc(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
    .replace(/\[\[([^\]]+)\]\]/g, '<a class="wl" data-id="$1" href="#">$1</a>');
}
function md(src: string) {
  const out: string[] = [];
  const blocks = src.split(/```/);
  blocks.forEach((b, i) => {
    if (i % 2 === 1) { out.push(`<pre>${esc(b.replace(/^\w*\n/, ''))}</pre>`); return; }
    let list = false;
    for (const raw of b.split('\n')) {
      const line = raw.trimEnd();
      if (/^- /.test(line)) { if (!list) { out.push('<ul>'); list = true; } out.push(`<li>${inline(line.slice(2))}</li>`); continue; }
      if (list) { out.push('</ul>'); list = false; }
      if (!line.trim()) continue;
      if (line.startsWith('### ')) out.push(`<h4>${inline(line.slice(4))}</h4>`);
      else if (line.startsWith('> ')) out.push(`<blockquote>${inline(line.slice(2))}</blockquote>`);
      else out.push(`<p>${inline(line)}</p>`);
    }
    if (list) out.push('</ul>');
  });
  return out.join('');
}

// ---------------------------------------------------------------- go
resize();
canvas.style.cursor = 'grab';
load().then(() => loadFeed());
setInterval(load, 4000);
setInterval(loadFeed, 5000);
requestAnimationFrame(frame);
const q = new URLSearchParams(location.search).get('note');
if (q) setTimeout(() => select(q, true), 2200);
