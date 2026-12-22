#!/usr/bin/env node
/**
 * Mock simulator for the FSD visualizer.
 *
 * Speaks server/PROTOCOL.md (v1) over WebSocket at ws://localhost:8765/ws with fake but
 * plausible data, so viz/ can be developed without the Python sim:
 *   - "city": 2x2 signalized grid, 2 lanes each way, bike lanes, sidewalks, crosswalks,
 *     cars/trucks/buses queueing at lights, peds using crosswalks on WALK, bikes, and an
 *     ego car looping the centre block with right turns.
 *   - "highway": 3+3 lane interstate with two exits; ego keeps right, passes, takes exits.
 *   - stress "normal": stalled car, jaywalkers, cut-ins. "extreme": ~200 agents, red-light
 *     runners, frequent jaywalkers/cut-ins (use it to check rendering performance).
 *
 * Usage: node mock/mock-server.mjs [--port 8765]   (or PORT=8765)
 */
import { WebSocketServer } from 'ws';

const argPort = process.argv.indexOf('--port');
const PORT = Number(argPort > 0 ? process.argv[argPort + 1] : process.env.MOCK_PORT || process.env.PORT || 8765);
// MOCK_JITTER=1 mimics the real server: frames every ~50 ms of wall time with jitter/stalls, each carrying
// however many 0.05 s ticks have accrued (so `t` advances in uneven steps).
const JITTER = process.env.MOCK_JITTER === '1';
const DT = 0.05; // sim tick (s); also the broadcast period at sim_speed 1
const MPH = 0.44704;

// ───────────────────────────── helpers ─────────────────────────────
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const r2 = (v) => Math.round(v * 100) / 100;
const r3 = (v) => Math.round(v * 1000) / 1000;
const mod = (a, n) => ((a % n) + n) % n;
const wrapPi = (a) => {
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a <= -Math.PI) a += 2 * Math.PI;
  return a;
};
const mph = (v) => Math.round(v / MPH);
const fmtDist = (m) => (m < 160 ? `${Math.round(m * 3.28084 / 10) * 10} ft` : `${(m / 1609.34).toFixed(1)} mi`);

function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Path {
  constructor(pts, opts = {}) {
    this.closed = !!opts.closed;
    this.pts = this.closed ? [...pts, pts[0]] : pts.slice();
    this.cum = [0];
    for (let i = 1; i < this.pts.length; i++) {
      const [ax, ay] = this.pts[i - 1];
      const [bx, by] = this.pts[i];
      this.cum.push(this.cum[i - 1] + Math.hypot(bx - ax, by - ay));
    }
    this.len = this.cum[this.cum.length - 1];
    this.id = opts.id;
    this.road = opts.road ?? null;
    this.kind = opts.kind ?? 'drive';
    this.stops = []; // {s, sig, group, name}
    this.left = null; // adjacent same-direction lane paths
    this.right = null;
  }
  norm(s) {
    return this.closed ? mod(s, this.len) : clamp(s, 0, this.len);
  }
  sample(s) {
    s = this.norm(s);
    let lo = 0;
    let hi = this.cum.length - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (this.cum[m] <= s) lo = m;
      else hi = m;
    }
    const a = this.pts[lo];
    const b = this.pts[hi];
    const L = this.cum[hi] - this.cum[lo] || 1;
    const t = (s - this.cum[lo]) / L;
    return { x: a[0] + (b[0] - a[0]) * t, y: a[1] + (b[1] - a[1]) * t, h: Math.atan2(b[1] - a[1], b[0] - a[0]) };
  }
  pose(s, d) {
    const p = this.sample(s);
    return { x: p.x - Math.sin(p.h) * d, y: p.y + Math.cos(p.h) * d, h: p.h };
  }
  project(x, y) {
    let best = Infinity;
    let bs = 0;
    for (let i = 0; i < this.pts.length - 1; i++) {
      const [ax, ay] = this.pts[i];
      const [bx, by] = this.pts[i + 1];
      const dx = bx - ax;
      const dy = by - ay;
      const L2 = dx * dx + dy * dy || 1;
      const t = clamp(((x - ax) * dx + (y - ay) * dy) / L2, 0, 1);
      const px = ax + dx * t;
      const py = ay + dy * t;
      const d2 = (px - x) ** 2 + (py - y) ** 2;
      if (d2 < best) {
        best = d2;
        bs = this.cum[i] + Math.sqrt(L2) * t;
      }
    }
    return { s: bs, dist: Math.sqrt(best) };
  }
  /** distance along the path from s0 forward to s1 (wraps on closed paths) */
  ahead(s0, s1) {
    if (!this.closed) return s1 - s0;
    let d = mod(s1 - s0, this.len);
    if (d > this.len - 0.6) d -= this.len;
    return d;
  }
  polyline(s0, s1, step = 4, d = 0) {
    const out = [];
    const n = Math.max(1, Math.ceil(Math.abs(s1 - s0) / step));
    for (let i = 0; i <= n; i++) {
      const p = this.pose(s0 + ((s1 - s0) * i) / n, d);
      out.push([r2(p.x), r2(p.y)]);
    }
    return out;
  }
}

function bezier(p0, p1, p2, p3, n) {
  const out = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const u = 1 - t;
    out.push([
      u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
      u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1],
    ]);
  }
  return out;
}

function offsetPolyline(pts, d) {
  return pts.map((p, i) => {
    const a = pts[Math.max(0, i - 1)];
    const b = pts[Math.min(pts.length - 1, i + 1)];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const L = Math.hypot(dx, dy) || 1;
    return [r2(p[0] - (dy / L) * d), r2(p[1] + (dx / L) * d)];
  });
}

const rect = (x0, y0, x1, y1) => [
  [x0, y0],
  [x1, y0],
  [x1, y1],
  [x0, y1],
];

/** SAT overlap test for two oriented boxes {x,y,h,l,w} */
function obbOverlap(a, b) {
  const axes = [a.h, a.h + Math.PI / 2, b.h, b.h + Math.PI / 2];
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  for (const ang of axes) {
    const ux = Math.cos(ang);
    const uy = Math.sin(ang);
    const proj = (o) =>
      (Math.abs(Math.cos(o.h) * ux + Math.sin(o.h) * uy) * o.l) / 2 +
      (Math.abs(-Math.sin(o.h) * ux + Math.cos(o.h) * uy) * o.w) / 2;
    if (Math.abs(dx * ux + dy * uy) > proj(a) + proj(b)) return false;
  }
  return true;
}

// ───────────────────────────── signals ─────────────────────────────
const PHASES = [
  { d: 5, s: { ns_left: 'G' } },
  { d: 2, s: { ns_left: 'Y' } },
  { d: 14, s: { ns: 'G' }, walk: 'walk_ns' },
  { d: 3, s: { ns: 'Y' } },
  { d: 1.5, s: {} },
  { d: 5, s: { ew_left: 'G' } },
  { d: 2, s: { ew_left: 'Y' } },
  { d: 14, s: { ew: 'G' }, walk: 'walk_ew' },
  { d: 3, s: { ew: 'Y' } },
  { d: 1.5, s: {} },
];
const CYCLE = PHASES.reduce((a, p) => a + p.d, 0);
function signalAt(t) {
  let tt = mod(t, CYCLE);
  for (const p of PHASES) {
    if (tt < p.d) {
      const st = { ns: 'R', ns_left: 'R', ew: 'R', ew_left: 'R', walk_ns: 'DW', walk_ew: 'DW', ...p.s };
      if (p.walk) st[p.walk] = tt < p.d - 6 ? 'WALK' : 'FDW';
      return st;
    }
    tt -= p.d;
  }
  return { ns: 'R', ns_left: 'R', ew: 'R', ew_left: 'R', walk_ns: 'DW', walk_ew: 'DW' };
}

/** seconds until `group`'s ball colour changes, at cycle time t */
function signalTimeLeft(t, group) {
  let tt = mod(t, CYCLE);
  let i = 0;
  while (i < PHASES.length && tt >= PHASES[i].d) tt -= PHASES[i++].d;
  const colorAt = (k) => PHASES[k % PHASES.length].s[group] ?? 'R';
  const c = colorAt(i);
  let left = PHASES[i].d - tt;
  for (let k = i + 1; k < i + PHASES.length && colorAt(k) === c; k++) left += PHASES[k % PHASES.length].d;
  return left;
}

const SCENARIOS = [
  { id: 'lead_brake', name: 'Lead car slams brakes', road: 'highway', desc: 'Highway at 58 mph: the car 38 m ahead brakes at 7.5 m/s² to a full stop.', description: 'Highway at 58 mph: the car 38 m ahead brakes at 7.5 m/s² to a full stop.', map: 'highway', nhtsa: '26 lead vehicle decelerating' },
  { id: 'ped_dart', name: 'Pedestrian darts out', road: 'city', desc: 'City street: a pedestrian runs out from between parked cars about 30 m ahead.', description: 'City street: a pedestrian runs out from between parked cars about 30 m ahead.', map: 'city', nhtsa: '13 pedestrian, no maneuver' },
  { id: 'ped_behind_bus', name: 'Pedestrian hidden behind a bus', road: 'city', desc: 'A bus is stopped at the kerb; a pedestrian waits behind it (occluded), then steps out.', description: 'A bus is stopped at the kerb; a pedestrian waits behind it (occluded), then steps out.', map: 'city', nhtsa: '13' },
  { id: 'zoo', name: 'Odd road users (render test)', road: 'city', desc: 'Debris, a child, a deer, a wrong-way car and an erratic driver around the ego.', description: 'Debris, a child, a deer, a wrong-way car and an erratic driver around the ego.', map: 'city', nhtsa: null },
];

// v1.2: the ego's camera rig (same shape as the real server's map.cameras)
const CAMERAS = [
  { name: 'front', x: 0.6, y: 0, yaw_deg: 0, hfov_deg: 120, res: [3840, 2160], ranges_m: { vehicle: 165, pedestrian: 91.7, cyclist: 91.7 }, model: '8.3 MP automotive HDR', lens: '120° HFOV' },
  { name: 'rear', x: -2.3, y: 0, yaw_deg: 180, hfov_deg: 100, res: [2880, 1860], ranges_m: { vehicle: 148.5, pedestrian: 82.5, cyclist: 82.5 }, model: '5.4 MP automotive HDR', lens: '100° HFOV' },
  { name: 'left', x: 0.8, y: 0.95, yaw_deg: 95, hfov_deg: 190, res: [1920, 1536], ranges_m: { vehicle: 52.1, pedestrian: 28.9, cyclist: 28.9 }, model: '3 MP automotive HDR', lens: '190° fisheye' },
  { name: 'right', x: 0.8, y: -0.95, yaw_deg: -95, hfov_deg: 190, res: [1920, 1536], ranges_m: { vehicle: 52.1, pedestrian: 28.9, cyclist: 28.9 }, model: '3 MP automotive HDR', lens: '190° fisheye' },
];

/** does segment (ax,ay)->(bx,by) cross the oriented box (cx,cy,h,l,w)? (2D slab test) */
function segHitsBox(ax, ay, bx, by, cx, cy, h, l, w) {
  const c = Math.cos(h);
  const sn = Math.sin(h);
  const tx = (x, y) => [(x - cx) * c + (y - cy) * sn, -(x - cx) * sn + (y - cy) * c];
  const [px, py] = tx(ax, ay);
  const [qx, qy] = tx(bx, by);
  const dx = qx - px;
  const dy = qy - py;
  let t0 = 0;
  let t1 = 1;
  for (const [p, d, e] of [
    [px, dx, l / 2],
    [py, dy, w / 2],
  ]) {
    if (Math.abs(d) < 1e-9) {
      if (p < -e || p > e) return false;
    } else {
      let ta = (-e - p) / d;
      let tb = (e - p) / d;
      if (ta > tb) [ta, tb] = [tb, ta];
      t0 = Math.max(t0, ta);
      t1 = Math.min(t1, tb);
      if (t0 > t1) return false;
    }
  }
  return true;
}

// ───────────────────────────── maps ─────────────────────────────
const CITY = { EXT: 240, HALF: 8.8, SWO: 11.8, STOP: 13.0, XS: [-80, 80], YS: [-80, 80] };

function buildCity() {
  const { EXT, HALF, SWO, STOP, XS, YS } = CITY;
  const nsNames = ['1st St', '2nd St'];
  const ewNames = ['Oak Ave', 'Pine Ave'];
  const surfaces = [{ kind: 'grass', poly: rect(-EXT, -EXT, EXT, EXT) }];
  const marks = [];
  const crosswalks = [];
  const stoplines = [];
  const signals = [];
  const lanes = [];
  const labels = [];
  const paths = []; // drive lane paths (traffic)
  const bikePaths = [];
  const walkPaths = [];
  const sigNames = {};
  let laneN = 0;

  // A street runs along axis 'x' (E-W, at y=c) or 'y' (N-S, at x=c). P(u, v): u along the street, v lateral.
  const streets = [
    ...YS.map((c, j) => ({ axis: 'x', c, idx: j, name: ewNames[j], cross: XS, group: 'ew' })),
    ...XS.map((c, i) => ({ axis: 'y', c, idx: i, name: nsNames[i], cross: YS, group: 'ns' })),
  ];
  for (const st of streets) {
    const P = (u, v) => (st.axis === 'x' ? [u, st.c + v] : [st.c + v, u]);
    const R = (u0, v0, u1, v1) => [P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)];
    // right-hand traffic: +u travel uses v<0 for E-W streets, v>0 for N-S streets
    const rs = st.axis === 'x' ? -1 : 1;
    const sigId = (k) => (st.axis === 'x' ? `sig_${k}_${st.idx}` : `sig_${st.idx}_${k}`);
    const ranges = [];
    let a = -EXT;
    for (const c of st.cross) {
      ranges.push([a, c - HALF]);
      a = c + HALF;
    }
    ranges.push([a, EXT]);
    for (const [u0, u1] of ranges) {
      surfaces.push({ kind: 'road', poly: R(u0, -7, u1, 7) });
      surfaces.push({ kind: 'bike', poly: R(u0, -HALF, u1, -7) });
      surfaces.push({ kind: 'bike', poly: R(u0, 7, u1, HALF) });
      surfaces.push({ kind: 'sidewalk', poly: R(u0, -SWO, u1, -HALF) });
      surfaces.push({ kind: 'sidewalk', poly: R(u0, HALF, u1, SWO) });
      const m0 = u0 === -EXT ? u0 : u0 + 4.6;
      const m1 = u1 === EXT ? u1 : u1 - 4.6;
      marks.push({ pts: [P(m0, 0), P(m1, 0)], color: 'yellow', style: 'double' });
      for (const v of [-3.5, 3.5]) marks.push({ pts: [P(m0, v), P(m1, v)], color: 'white', style: 'dashed' });
      for (const v of [-7, 7]) marks.push({ pts: [P(m0, v), P(m1, v)], color: 'white', style: 'solid' });
      if (u1 - u0 > 60) {
        const um = (u0 + u1) / 2;
        const [lx, ly] = P(um, 16);
        labels.push({ text: st.name, x: lx, y: ly, heading: st.axis === 'x' ? 0 : Math.PI / 2 });
      }
    }
    // stop lines (incoming half of the road, incl. bike lane)
    st.cross.forEach((c) => {
      stoplines.push({ pts: [P(c - STOP, rs * 0.3), P(c - STOP, rs * HALF)] });
      stoplines.push({ pts: [P(c + STOP, -rs * 0.3), P(c + STOP, -rs * HALF)] });
    });
    // lanes: 2 drive lanes each way + bike lane each way
    for (const dir of [1, -1]) {
      const side = dir * rs;
      const mk = (v, kind, width) => {
        const pts = dir === 1 ? [P(-EXT, side * v), P(EXT, side * v)] : [P(EXT, side * v), P(-EXT, side * v)];
        const id = `L${++laneN}`;
        lanes.push({ id, pts: pts.map(([x, y]) => [r2(x), r2(y)]), width, kind, road: st.name });
        const path = new Path(pts, { id, road: st.name, kind });
        st.cross.forEach((c, k) => {
          const stopU = dir === 1 ? c - STOP : c + STOP;
          path.stops.push({ s: dir === 1 ? stopU + EXT : EXT - stopU, sig: sigId(k), group: st.group });
        });
        path.stops.sort((p, q) => p.s - q.s);
        return path;
      };
      const inner = mk(1.75, 'drive', 3.5);
      const outer = mk(5.25, 'drive', 3.5);
      inner.right = outer;
      outer.left = inner;
      paths.push(inner, outer);
      bikePaths.push(mk(7.9, 'bike', 1.8));
      // sidewalk walking lines (not sent as lanes)
      for (const sv of [10.3]) {
        const pts = dir === 1 ? [P(-EXT, side * sv), P(EXT, side * sv)] : [P(EXT, side * sv), P(-EXT, side * sv)];
        const wp = new Path(pts, { id: `W${laneN}`, kind: 'walk' });
        st.cross.forEach((c, k) => {
          const entryU = dir === 1 ? c - 9.0 : c + 9.0;
          wp.stops.push({ s: dir === 1 ? entryU + EXT : EXT - entryU, sig: sigId(k), group: st.axis === 'x' ? 'walk_ew' : 'walk_ns' });
        });
        wp.stops.sort((p, q) => p.s - q.s);
        walkPaths.push(wp);
      }
    }
  }
  // intersections
  XS.forEach((X, i) =>
    YS.forEach((Y, j) => {
      const id = `sig_${i}_${j}`;
      sigNames[id] = `${ewNames[j]} & ${nsNames[i]}`;
      surfaces.push({ kind: 'intersection', poly: rect(X - HALF, Y - HALF, X + HALF, Y + HALF) });
      crosswalks.push({ id: `cw_${i}_${j}_n`, poly: rect(X - HALF, Y + 9, X + HALF, Y + 12) });
      crosswalks.push({ id: `cw_${i}_${j}_s`, poly: rect(X - HALF, Y - 12, X + HALF, Y - 9) });
      crosswalks.push({ id: `cw_${i}_${j}_e`, poly: rect(X + 9, Y - HALF, X + 12, Y + HALF) });
      crosswalks.push({ id: `cw_${i}_${j}_w`, poly: rect(X - 12, Y - HALF, X - 9, Y + HALF) });
      signals.push({
        id,
        heads: [
          { x: X + 10.5, y: Y - 3.5, heading: Math.PI, group: 'ew' }, // faces eastbound traffic
          { x: X - 10.5, y: Y + 3.5, heading: 0, group: 'ew' }, // faces westbound traffic
          { x: X + 3.5, y: Y + 10.5, heading: -Math.PI / 2, group: 'ns' }, // faces northbound
          { x: X - 3.5, y: Y - 10.5, heading: Math.PI / 2, group: 'ns' }, // faces southbound
        ],
      });
    }),
  );

  // ego loop: clockwise around the centre block in the outer (right) lane, right turns at each corner
  const half = 80 - 5.25;
  const Rc = 4.5;
  const loopPts = [];
  const corners = [
    { cx: half - Rc, cy: half - Rc, a0: Math.PI / 2, a1: 0, sig: 'sig_1_1', group: 'ew', stop: [80 - STOP, half], text: 'Turn right onto 2nd St' },
    { cx: half - Rc, cy: -half + Rc, a0: 0, a1: -Math.PI / 2, sig: 'sig_1_0', group: 'ns', stop: [half, -80 + STOP], text: 'Turn right onto Oak Ave' },
    { cx: -half + Rc, cy: -half + Rc, a0: -Math.PI / 2, a1: -Math.PI, sig: 'sig_0_0', group: 'ew', stop: [-80 + STOP, -half], text: 'Turn right onto 1st St' },
    { cx: -half + Rc, cy: half - Rc, a0: Math.PI, a1: Math.PI / 2, sig: 'sig_0_1', group: 'ns', stop: [-half, 80 - STOP], text: 'Turn right onto Pine Ave' },
  ];
  for (const c of corners) {
    for (let i = 0; i <= 12; i++) {
      const a = c.a0 + ((c.a1 - c.a0) * i) / 12;
      loopPts.push([c.cx + Rc * Math.cos(a), c.cy + Rc * Math.sin(a)]);
    }
  }
  const loop = new Path(loopPts, { closed: true, id: 'ego_loop' });
  loop.corners = corners.map((c) => {
    const s0 = loop.project(c.cx + Rc * Math.cos(c.a0), c.cy + Rc * Math.sin(c.a0)).s;
    const s1 = loop.project(c.cx + Rc * Math.cos(c.a1), c.cy + Rc * Math.sin(c.a1)).s;
    return { s0, s1, text: c.text };
  });
  loop.stops = corners.map((c) => ({ s: loop.project(c.stop[0], c.stop[1]).s, sig: c.sig, group: c.group })).sort((a, b) => a.s - b.s);

  const destinations = [
    { id: 'd_city_hall', name: 'City Hall (Pine Ave)', x: 30, y: 70 },
    { id: 'd_library', name: 'Public Library (2nd St)', x: 70, y: -15 },
    { id: 'd_market', name: 'Farmers Market (Oak Ave)', x: -10, y: -70 },
    { id: 'd_school', name: 'Lincoln Elementary (1st St)', x: -70, y: 25 },
  ];

  return {
    msg: {
      name: 'city',
      bounds: [-EXT, -EXT, EXT, EXT],
      surfaces,
      marks,
      crosswalks,
      stoplines,
      signals,
      lanes,
      destinations,
      labels,
    },
    paths,
    bikePaths,
    walkPaths,
    loop,
    sigNames,
    speedLimit: 25 * MPH,
  };
}

const HWY = { XMIN: -1500, XMAX: 1500 };

function buildHighway() {
  const { XMIN, XMAX } = HWY;
  const surfaces = [
    { kind: 'grass', poly: rect(XMIN - 100, -260, XMAX + 100, 90) },
    { kind: 'median', poly: rect(XMIN, -3, XMAX, 3) },
    { kind: 'road', poly: rect(XMIN, -17.4, XMAX, -3) },
    { kind: 'road', poly: rect(XMIN, 3, XMAX, 17.4) },
  ];
  const marks = [];
  const lanes = [];
  const labels = [];
  const destinations = [];
  const exits = [
    { id: 'x41', num: 41, name: 'Exit 41 · Oak Rd', road: 'Oak Rd', X0: -300 },
    { id: 'x42', num: 42, name: 'Exit 42 · Airport Rd', road: 'Airport Rd', X0: 700 },
  ];
  // eastbound right edge broken at the exit gores
  const breaks = exits.map((e) => [e.X0 + 20, e.X0 + 190]);
  let xa = XMIN;
  for (const [b0, b1] of breaks) {
    marks.push({ pts: [[xa, -14.4], [b0, -14.4]], color: 'white', style: 'solid' });
    xa = b1;
  }
  marks.push({ pts: [[xa, -14.4], [XMAX, -14.4]], color: 'white', style: 'solid' });
  marks.push({ pts: [[XMIN, 14.4], [XMAX, 14.4]], color: 'white', style: 'solid' });
  for (const sgn of [-1, 1]) {
    marks.push({ pts: [[XMIN, sgn * 3.6], [XMAX, sgn * 3.6]], color: 'yellow', style: 'solid' });
    for (const y of [7.2, 10.8]) marks.push({ pts: [[XMIN, sgn * y], [XMAX, sgn * y]], color: 'white', style: 'dashed' });
  }
  const mkLane = (id, y, dir) => {
    const pts = dir === 1 ? [[XMIN, y], [XMAX, y]] : [[XMAX, y], [XMIN, y]];
    lanes.push({ id, pts, width: 3.6, kind: 'drive', road: dir === 1 ? 'I-80 E' : 'I-80 W' });
    return new Path(pts, { id, road: dir === 1 ? 'I-80 E' : 'I-80 W' });
  };
  const E = [mkLane('E0', -5.4, 1), mkLane('E1', -9.0, 1), mkLane('E2', -12.6, 1)];
  const W = [mkLane('W0', 5.4, -1), mkLane('W1', 9.0, -1), mkLane('W2', 12.6, -1)];
  for (const set of [E, W]) {
    set[0].right = set[1];
    set[1].left = set[0];
    set[1].right = set[2];
    set[2].left = set[1];
  }
  for (const ex of exits) {
    const X0 = ex.X0;
    const p3 = [X0 + 250, -40];
    const c1 = bezier([X0, -12.6], [X0 + 110, -12.6], [X0 + 190, -20], p3, 24);
    const c2 = bezier(p3, [X0 + 298, -56], [X0 + 330, -90], [X0 + 330, -140], 20);
    const center = [...c1, ...c2.slice(1)].map(([x, y]) => [r2(x), r2(y)]);
    const left = offsetPolyline(center, 3.0);
    const right = offsetPolyline(center, -3.0);
    surfaces.push({ kind: 'ramp', poly: [...left, ...right.slice().reverse()] });
    marks.push({ pts: offsetPolyline(center, -1.8), color: 'white', style: 'solid' });
    marks.push({ pts: offsetPolyline(center.slice(9), 1.8), color: 'white', style: 'solid' });
    // gore chevron-ish lines
    marks.push({ pts: [[X0 + 20, -14.4], [X0 + 150, -17.5]], color: 'white', style: 'solid' });
    const rampId = `R${ex.num}`;
    lanes.push({ id: rampId, pts: center, width: 3.6, kind: 'ramp', road: `${ex.name} ramp` });
    ex.path = new Path(center, { id: rampId, kind: 'ramp', road: ex.name });
    // surface road at the ramp's end
    surfaces.push({ kind: 'road', poly: rect(X0 + 150, -157, X0 + 520, -143) });
    marks.push({ pts: [[X0 + 150, -150], [X0 + 520, -150]], color: 'yellow', style: 'dashed' });
    labels.push({ text: `EXIT ${ex.num}`, x: X0 + 110, y: -24, heading: 0 });
    labels.push({ text: ex.road, x: X0 + 440, y: -165, heading: 0 });
    destinations.push({ id: `d_exit${ex.num}`, name: ex.name, x: X0 + 330, y: -150, exit: ex.id });
  }
  for (let x = XMIN + 150; x < XMAX; x += 300) {
    labels.push({ text: 'I-80 East', x, y: -26, heading: 0 });
    labels.push({ text: 'I-80 West', x: x + 150, y: 26, heading: Math.PI });
  }
  return {
    msg: {
      name: 'highway',
      bounds: [XMIN, -200, XMAX, 40],
      surfaces,
      marks,
      crosswalks: [],
      stoplines: [],
      signals: [],
      lanes,
      destinations: destinations.map(({ exit, ...d }) => d),
      labels,
    },
    E,
    W,
    exits,
    destExit: Object.fromEntries(destinations.map((d) => [d.id, d.exit])),
    speedLimit: 65 * MPH,
    rampLimit: 45 * MPH,
  };
}

// ───────────────────────────── simulation ─────────────────────────────
const PROFILES = {
  chill: { vf: 0.95, T: 1.8, a: 1.0, b: 1.8, k: 1.3 },
  normal: { vf: 1.0, T: 1.3, a: 1.5, b: 2.5, k: 1.0 },
  assertive: { vf: 1.05, T: 0.9, a: 2.2, b: 3.2, k: 0.75 },
};
const STRESS = {
  off: { cityCars: 14, peds: 6, bikes: 3, hwyCars: 22, stalled: false, runners: 0, jayEvery: 0, cutEvery: 0 },
  normal: { cityCars: 20, peds: 10, bikes: 4, hwyCars: 28, stalled: true, runners: 0, jayEvery: 30, cutEvery: 25 },
  extreme: { cityCars: 150, peds: 45, bikes: 14, hwyCars: 190, stalled: true, runners: 2, jayEvery: 12, cutEvery: 10 },
};

function idm(v, v0, gap, dv, p, s0 = 2.0) {
  let acc = p.a * (1 - Math.pow(v / Math.max(v0, 0.1), 4));
  if (gap !== null) {
    const ss = s0 + Math.max(0, v * p.T + (v * dv) / (2 * Math.sqrt(p.a * p.b)));
    acc -= p.a * (ss / Math.max(gap, 0.1)) ** 2;
  }
  return clamp(acc, -8, p.a);
}

const TRAFFIC_P = { T: 1.2, a: 1.6, b: 2.5 };

class Sim {
  constructor() {
    this.profile = 'normal';
    this.speedOffset = 0;
    this.simSpeed = 1;
    this.tour = false;
    this.scn = null;
    this.reset({ map: 'metro', stress: 'normal', seed: 7 });
  }

  reset({ map = 'city', stress = 'normal', seed = null } = {}) {
    this.mapName = map === 'highway' ? 'highway' : 'city';
    this.displayName = map === 'metro' ? 'metro' : this.mapName; // the mock's "metro" is the city grid
    this.scn = null;
    this.stress = STRESS[stress] ? stress : 'normal';
    this.cfg = STRESS[this.stress];
    this.seed = Number.isFinite(seed) ? seed : Math.floor(Math.random() * 1e6);
    this.rng = mulberry32(this.seed);
    this.t = 0;
    this.paused = false;
    this.stepQueue = 0;
    this.events = [];
    this.metrics = { distance_m: 0, collisions: 0, at_fault: 0, violations: 0, min_ttc: null, interventions: 0 };
    this.vehicles = [];
    this.peds = [];
    this.nextId = 1;
    this.colliding = new Set();
    this.speeding = 0;
    this.speedFlagged = false;
    this.destId = null;
    this.autoDestAt = null;
    this.exitPlan = null;
    this.skipped = null;
    this.lastReject = null;
    this.lastAutoLc = -99;
    this.jayAt = this.cfg.jayEvery ? 8 : Infinity;
    this.cutAt = this.cfg.cutEvery ? 10 : Infinity;
    this.sig = {};
    this.world = this.mapName === 'highway' ? buildHighway() : buildCity();
    this.mapMsg = { type: 'map', map: { ...this.world.msg, name: this.displayName, cameras: CAMERAS } };
    this.lastSeen = new Map();
    this.laneLookup = this.world.msg.lanes.filter((l) => l.kind !== 'bike').map((l) => new Path(l.pts, { id: l.id }));
    if (this.mapName === 'city') this.initCity();
    else this.initHighway();
    this.updateSignals();
    this.updatePoses();
    this.event('info', `Reset: ${this.mapName} · stress ${this.stress} · seed ${this.seed}`);
  }

  rand(a = 0, b = 1) {
    return a + (b - a) * this.rng();
  }
  pick(arr) {
    return arr[Math.floor(this.rng() * arr.length)];
  }
  event(kind, text) {
    this.events.push({ t: r2(this.t), kind, text });
  }

  makeVehicle(kind, path, s, v0, extra = {}) {
    const dims = {
      car: [this.rand(4.3, 4.9), this.rand(1.8, 1.95)],
      truck: [this.rand(8, 11), 2.5],
      bus: [12, 2.55],
      bike: [1.8, 0.6],
      debris: [1.0, 0.8],
    }[kind];
    return {
      id: this.nextId++,
      kind,
      l: dims[0],
      w: dims[1],
      path,
      s,
      d: 0,
      dT: 0,
      latRate: 1.2,
      yaw: 0,
      v: v0 * this.rand(0.7, 1),
      v0,
      a: 0,
      x: 0,
      y: 0,
      h: 0,
      hidden: false,
      stalled: false,
      runner: false,
      cutinUntil: -1,
      lcCool: this.rand(2, 8),
      ...extra,
    };
  }

  spaceFree(path, s, min = 14, self = null) {
    for (const o of this.vehicles) if (o !== self && !o.hidden && o.path === path && Math.abs(o.s - s) < min) return false;
    return true;
  }

  // ── city
  initCity() {
    const W = this.world;
    const cfg = this.cfg;
    this.ego = this.makeEgo(W.loop, W.loop.project(-74.75, -30).s);
    if (cfg.stalled) {
      const p = W.paths.find((pp) => pp.road === 'Pine Ave' && pp.pts[0][0] < 0 && Math.abs(pp.pts[0][1] - 74.75) < 0.1);
      const st = this.makeVehicle('car', p, -20 + CITY.EXT, 0, { stalled: true });
      st.v = 0;
      st.v0 = 0;
      this.vehicles.push(st);
    }
    let tries = 0;
    while (this.vehicles.length < cfg.cityCars + (cfg.stalled ? 1 : 0) && tries++ < 5000) {
      const path = this.pick(W.paths);
      const s = this.rand(5, path.len - 5);
      if (!this.spaceFree(path, s)) continue;
      const pos = path.pose(s, 0);
      const ep = this.ego.path.pose(this.ego.s, 0);
      if (Math.hypot(pos.x - ep.x, pos.y - ep.y) < 18) continue;
      const r = this.rng();
      const kind = r < 0.86 ? 'car' : r < 0.95 ? 'truck' : 'bus';
      const v0 = W.speedLimit * this.rand(0.85, 1.05) * (kind === 'car' ? 1 : 0.9);
      this.vehicles.push(this.makeVehicle(kind, path, s, v0));
    }
    for (let i = 0; i < cfg.runners; i++) {
      const cands = this.vehicles.filter((v) => !v.stalled && v.kind === 'car' && !v.runner);
      if (cands.length) this.pick(cands).runner = true;
    }
    for (let i = 0; i < cfg.bikes; i++) {
      const path = this.pick(W.bikePaths);
      this.vehicles.push(this.makeVehicle('bike', path, this.rand(5, path.len - 5), this.rand(4, 6.5)));
    }
    for (let i = 0; i < cfg.peds; i++) {
      const path = this.pick(W.walkPaths);
      this.peds.push(this.makePed(path, this.rand(0, path.len)));
    }
    this.destId = 'd_city_hall';
  }

  makePed(path, s, extra = {}) {
    const v0 = this.rand(1.1, 1.6);
    return { id: 1000 + this.nextId++, kind: 'ped', l: 0.5, w: 0.5, path, s, d: 0, v: v0, v0, a: 0, x: 0, y: 0, h: 0, jay: false, crossing: false, ...extra };
  }

  makeEgo(path, s) {
    return { id: 'ego', kind: 'car', l: 4.7, w: 1.9, path, s, d: 0, dT: 0, latRate: 1.3, yaw: 0, v: 6, v0: 0, a: 0, x: 0, y: 0, h: 0, mode: 'auto', blinker: null, lc: null, throttle: 0, throttleAt: 0, lcCool: 0 };
  }

  // ── highway
  initHighway() {
    const W = this.world;
    this.ego = this.makeEgo(W.E[1], -1200 - HWY.XMIN);
    this.ego.v = 26;
    const ex = -1200;
    if (this.cfg.stalled) {
      const st = this.makeVehicle('car', W.E[2], 300 - HWY.XMIN, 0, { stalled: true });
      st.v = 0;
      st.v0 = 0;
      this.vehicles.push(st);
    }
    let tries = 0;
    const n = this.cfg.hwyCars;
    while (this.vehicles.length < n && tries++ < 8000) {
      const east = this.rng() < 0.58;
      const lanes = east ? W.E : W.W;
      const li = Math.floor(this.rng() * 3);
      const path = lanes[li];
      const span = n > 60 ? [-600, 1100] : [-350, 700];
      const x = ex + this.rand(span[0], span[1]);
      if (x < HWY.XMIN + 5 || x > HWY.XMAX - 5) continue;
      const s = east ? x - HWY.XMIN : HWY.XMAX - x;
      if (!this.spaceFree(path, s, 22)) continue;
      if (path === this.ego.path && Math.abs(s - this.ego.s) < 40) continue;
      const r = this.rng();
      const kind = li === 2 && r < 0.3 ? 'truck' : r < 0.04 ? 'bus' : r < 0.1 ? 'truck' : 'car';
      const v0 = [this.rand(30, 33.5), this.rand(27, 31), this.rand(24, 28)][li] * (kind === 'car' ? 1 : 0.88);
      const veh = this.makeVehicle(kind, path, s, v0);
      veh.v = v0 * this.rand(0.92, 1);
      this.vehicles.push(veh);
    }
  }

  speedLimit() {
    if (this.mapName === 'city') return this.world.speedLimit;
    return this.ego.path.kind === 'ramp' ? this.world.rampLimit : this.world.speedLimit;
  }

  updateSignals() {
    if (this.mapName !== 'city') {
      this.sig = {};
      return;
    }
    for (const s of this.world.msg.signals) {
      const [, i, j] = s.id.split('_').map(Number);
      this.sig[s.id] = signalAt(this.t + (i * 7 + j * 13));
    }
  }

  updatePoses() {
    for (const o of [...this.vehicles, ...this.peds, this.ego]) {
      const p = o.path.pose(o.s, o.d);
      o.x = p.x;
      o.y = p.y;
      o.h = wrapPi(p.h + (o.yaw || 0));
    }
  }

  /** nearest thing ahead in our corridor */
  findLeader(self, range, list) {
    const c = Math.cos(self.h);
    const sn = Math.sin(self.h);
    let best = null;
    for (const o of list) {
      if (o === self || o.hidden) continue;
      const ex = o.x - self.x;
      const ey = o.y - self.y;
      if (Math.abs(ex) > range + 12 || Math.abs(ey) > range + 12) continue;
      const dx = c * ex + sn * ey;
      const dy = -sn * ex + c * ey;
      if (dx <= 0 || dx > range) continue;
      const isPed = o.kind === 'ped';
      const hw = isPed ? (o.crossing || o.jay ? self.w / 2 + 3.2 : self.w / 2 + 0.5) : self.w / 2 + o.w / 2 + 0.25;
      if (Math.abs(dy) > hw) continue;
      // ignore cars crossing perpendicular that will be gone before we arrive
      const rel = Math.cos(o.h - self.h);
      const gap = dx - self.l / 2 - (isPed ? 1.5 : o.l / 2);
      if (!isPed && rel < 0.3 && Math.abs(dy) > self.w / 2 + o.w / 2 && gap > 8) continue;
      if (!best || gap < best.gap) best = { gap, vl: isPed ? 0 : o.v * rel, o };
    }
    return best;
  }

  /** gap check for moving laterally by `shift` metres (left +) */
  gapCheck(self, shift, list) {
    const c = Math.cos(self.h);
    const sn = Math.sin(self.h);
    let front = null;
    let rear = null;
    for (const o of list) {
      if (o === self || o.hidden || o.kind === 'ped') continue;
      const ex = o.x - self.x;
      const ey = o.y - self.y;
      if (Math.abs(ex) > 120 || Math.abs(ey) > 120) continue;
      const dx = c * ex + sn * ey;
      const dy = -sn * ex + c * ey;
      if (Math.abs(dy - shift) > self.w / 2 + o.w / 2 + 0.3) continue;
      if (Math.cos(o.h - self.h) < 0.5) continue;
      const g = Math.abs(dx) - self.l / 2 - o.l / 2;
      if (dx >= 0) {
        if (!front || g < front.gap) front = { gap: g, o };
      } else if (!rear || g < rear.gap) rear = { gap: g, o };
    }
    const K = self === this.ego ? PROFILES[this.profile].k : 1;
    const fv = front ? front.o.v * Math.cos(front.o.h - self.h) : self.v;
    const reqF = (4 + self.v * 0.5 + Math.max(0, self.v - fv) * 1.5) * K;
    const rv = rear ? rear.o.v : 0;
    const reqR = (5 + Math.max(0, rv - self.v) * 2.2 + rv * 0.35) * K;
    let why = '';
    let worst = null;
    if (front && front.gap < reqF) {
      why = `RSS gap ${Math.max(0, front.gap).toFixed(1)} m < required ${reqF.toFixed(1)} m to vehicle #${front.o.id}`;
      worst = front.o;
    } else if (rear && rear.gap < reqR) {
      why = `RSS gap ${Math.max(0, rear.gap).toFixed(1)} m < required ${reqR.toFixed(1)} m to vehicle #${rear.o.id} (behind)`;
      worst = rear.o;
    }
    return { ok: !why, why, worst };
  }

  nextStop(veh) {
    const path = veh.path;
    if (!path.stops.length) return null;
    const front = veh.s + veh.l / 2;
    let best = null;
    for (const st of path.stops) {
      const d = path.ahead(front, st.s);
      if (d < -0.5) continue;
      if (!best || d < best.dist) best = { dist: d, st };
    }
    if (!best || best.dist > 80) return null;
    const light = this.sig[best.st.sig]?.[best.st.group] ?? 'G';
    return { ...best, light };
  }

  /** returns stop gap if we must stop for the signal */
  stopGap(veh) {
    const ns = this.nextStop(veh);
    if (!ns || ns.light === 'G') return null;
    if (ns.dist < 0.4 && veh.v > 0.5) return null; // already committed
    if (ns.light === 'Y' && ns.dist < (veh.v * veh.v) / (2 * 3.5) + 1) return null;
    return { gap: ns.dist, ns };
  }

  tick(dt) {
    this.updateSignals();
    const all = [...this.vehicles, ...this.peds, this.ego];
    const lookRange = this.mapName === 'city' ? 60 : 110;

    // traffic & bikes
    for (const veh of this.vehicles) {
      if (veh.hidden) {
        if (this.spaceFree(veh.path, veh.s, 16, veh)) veh.hidden = false;
        else continue;
      }
      if (veh.stalled) {
        veh.a = 0;
        veh.v = 0;
        continue;
      }
      if (veh.brakeAt !== undefined && this.t >= veh.brakeAt) {
        veh.a = veh.v > 0 ? -7.5 : 0;
        continue;
      }
      const lead = this.findLeader(veh, lookRange, all);
      let gap = lead ? lead.gap : null;
      let dv = lead ? veh.v - lead.vl : 0;
      let s0 = 2;
      veh.flagRunner = false;
      if (this.mapName === 'city') {
        const sg = this.stopGap(veh);
        if (sg && veh.runner) {
          if (sg.ns.light === 'R' && sg.gap < 40) veh.flagRunner = true;
        } else if (sg && (gap === null || sg.gap < gap)) {
          gap = sg.gap;
          dv = veh.v;
          s0 = 1;
        }
      }
      const p = veh.kind === 'bike' ? { T: 1.0, a: 1.0, b: 2.0 } : TRAFFIC_P;
      veh.a = idm(veh.v, veh.runner ? veh.v0 * 1.15 : veh.v0, gap, dv, p, s0);
      // lane changes
      veh.lcCool -= dt;
      if (veh.kind !== 'bike' && veh.lcCool <= 0 && Math.abs(veh.d) < 0.2 && lead && lead.o.kind !== 'ped' && lead.gap < 35 &&
        (lead.o.stalled || lead.vl < veh.v0 - 4)) {
        const nearStop = this.mapName === 'city' && (this.nextStop(veh)?.dist ?? 99) < 30;
        if (!nearStop) {
          for (const target of [veh.path.left, veh.path.right]) {
            if (!target) continue;
            const shift = target === veh.path.left ? 3.5 : -3.5;
            if (this.gapCheck(veh, shift, all).ok) {
              this.switchPath(veh, target);
              veh.lcCool = this.rand(6, 12);
              break;
            }
          }
        }
        if (veh.lcCool <= 0) veh.lcCool = 1.5;
      }
    }

    this.egoTick(dt, all);

    // integrate vehicles
    for (const veh of [...this.vehicles, this.ego]) {
      if (veh.hidden) continue;
      veh.v = Math.max(0, veh.v + veh.a * dt);
      veh.s += veh.v * dt;
      const err = veh.dT - veh.d;
      const dd = clamp(err * 1.6, -veh.latRate, veh.latRate);
      veh.d += dd * dt;
      veh.yaw = Math.atan2(dd, Math.max(veh.v, 3));
    }
    this.recycle();
    this.pedTick(dt);
    this.spawners();
    this.updatePoses();
    this.egoPost(dt);
    this.t += dt;
  }

  switchPath(veh, target, latRate = 1.2) {
    const old = veh.path.pose(veh.s, veh.d);
    const np = target.sample(veh.s);
    veh.path = target;
    veh.d = (old.x - np.x) * -Math.sin(np.h) + (old.y - np.y) * Math.cos(np.h);
    veh.dT = 0;
    veh.latRate = latRate;
  }

  recycle() {
    if (this.mapName === 'city') {
      for (const veh of this.vehicles) {
        if (veh.s >= veh.path.len - 0.5) {
          veh.s = 0;
          veh.d = 0;
          veh.hidden = !this.spaceFree(veh.path, 0, 16, veh) || veh.stalled;
          veh.v = veh.v0 * 0.9;
        }
      }
      return;
    }
    const ex = this.ego.x;
    const W = this.world;
    const dense = this.cfg.hwyCars > 60;
    const back = dense ? 650 : 380;
    const fwd = dense ? 1150 : 780;
    for (const veh of this.vehicles) {
      const east = W.E.includes(veh.path);
      const x = veh.x;
      let nx = null;
      if (veh.stalled) {
        if (x < ex - back) nx = Math.min(HWY.XMAX - 20, ex + 1200);
      } else if (x < ex - back) nx = ex + this.rand(fwd * 0.65, fwd * 0.95);
      else if (x > ex + fwd) nx = ex - this.rand(back * 0.8, back * 0.95);
      else if (veh.s >= veh.path.len - 1) nx = east ? ex - back * 0.9 : ex + fwd * 0.9;
      if (nx === null) continue;
      if (nx < HWY.XMIN + 5 || nx > HWY.XMAX - 5) {
        veh.hidden = true;
        veh.s = 0;
        continue;
      }
      const lanes = east ? W.E : W.W;
      const path = veh.stalled ? W.E[2] : this.pick(lanes);
      const s = east ? nx - HWY.XMIN : HWY.XMAX - nx;
      if (!this.spaceFree(path, s, 25, veh)) continue;
      veh.path = path;
      veh.s = s;
      veh.d = 0;
      veh.dT = 0;
      veh.hidden = false;
      if (!veh.stalled) veh.v = veh.v0 * this.rand(0.92, 1.0);
    }
  }

  pedTick(dt) {
    const keep = [];
    for (const p of this.peds) {
      if (p.jay) {
        if (p.goAt !== undefined) p.v = this.t >= p.goAt ? p.v0 : 0;
        p.s += p.v * dt;
        if (p.s >= p.path.len) continue; // finished crossing: removed
      } else {
        let stop = false;
        for (const st of p.path.stops) {
          const d = st.s - p.s;
          if (d >= 0 && d < 0.8) {
            const w = this.sig[st.sig]?.[st.group] ?? 'WALK';
            if (w !== 'WALK') stop = true;
          }
        }
        p.v = stop ? 0 : p.v0;
        p.s += p.v * dt;
        if (p.s >= p.path.len) p.s = 0;
      }
      const pose = p.path.pose(p.s, 0);
      p.crossing = this.onRoad(pose.x, pose.y);
      keep.push(p);
    }
    this.peds = keep;
  }

  onRoad(x, y) {
    if (this.mapName !== 'city') return false;
    const H = CITY.HALF;
    return CITY.YS.some((Y) => Math.abs(y - Y) < H) || CITY.XS.some((X) => Math.abs(x - X) < H);
  }

  spawners() {
    const e = this.ego;
    if (this.t >= this.jayAt && this.mapName === 'city') {
      this.jayAt = this.t + this.cfg.jayEvery * this.rand(0.8, 1.2);
      const L = e.path;
      const sAhead = e.s + this.rand(32, 42);
      const nextCorner = this.nextCorner();
      if (nextCorner && nextCorner.dist > 60) {
        const p = L.pose(sAhead, 0);
        const nx = -Math.sin(p.h);
        const ny = Math.cos(p.h);
        const cx = p.x + nx * 5.25;
        const cy = p.y + ny * 5.25;
        const path = new Path([
          [cx - nx * 10.3, cy - ny * 10.3],
          [cx + nx * 10.3, cy + ny * 10.3],
        ]);
        const ped = this.makePed(path, 0, { jay: true });
        ped.v = ped.v0 = 1.45;
        this.peds.push(ped);
        this.event('warn', `Pedestrian #${ped.id} jaywalking ahead`);
      }
    }
    if (this.t >= this.cutAt && this.mapName === 'highway') {
      this.cutAt = this.t + this.cfg.cutEvery * this.rand(0.8, 1.2);
      if (e.path.kind === 'ramp') return;
      const c = Math.cos(e.h);
      const sn = Math.sin(e.h);
      const cand = this.vehicles.find((o) => {
        if (o.hidden || o.stalled || (o.path !== e.path.left && o.path !== e.path.right) || Math.abs(o.d) > 0.3) return false;
        const dx = c * (o.x - e.x) + sn * (o.y - e.y);
        return dx > 7 && dx < 24;
      });
      if (cand) {
        this.switchPath(cand, e.path, 2.6);
        cand.cutinUntil = this.t + 4;
        cand.v = Math.min(cand.v, Math.max(0, e.v - 2.5));
        cand.lcCool = 10;
        this.event('warn', `Vehicle #${cand.id} cutting in`);
      }
    }
  }

  // ── ego
  nextCorner() {
    const e = this.ego;
    const L = e.path;
    if (!L.corners) return null;
    let best = null;
    for (const c of L.corners) {
      const inArc = L.ahead(c.s0, e.s) >= 0 && L.ahead(c.s0, e.s) <= L.ahead(c.s0, c.s1);
      const dist = inArc ? 0 : mod(c.s0 - e.s, L.len);
      if (!best || dist < best.dist) best = { ...c, dist, inArc };
    }
    return best;
  }

  exitTarget() {
    if (this.mapName !== 'highway') return null;
    const W = this.world;
    const ahead = (ex) => ex.X0 > this.ego.x - 2 && ex.id !== this.skipped;
    if (this.exitPlan) {
      const ex = W.exits.find((x) => x.id === this.exitPlan);
      if (ex && ahead(ex)) return ex;
    }
    if (this.destId) {
      const ex = W.exits.find((x) => x.id === W.destExit[this.destId]);
      if (ex && ahead(ex)) return ex;
    }
    return null;
  }

  nextExit() {
    if (this.mapName !== 'highway') return null;
    return this.world.exits.filter((x) => x.X0 > this.ego.x + 5).sort((a, b) => a.X0 - b.X0)[0] ?? null;
  }

  requestLaneChange(dir, source, why, all) {
    const e = this.ego;
    const reject = (msg) => {
      this.lastReject = { dir, why: msg, t: this.t };
      if (source === 'driver') this.event('warn', `Lane change ${dir} rejected: ${msg}`);
      return false;
    };
    if (e.lc) return reject('lane change already in progress');
    if (this.mapName === 'city') {
      if (dir === 'left' && e.dT > 0) return reject('no lane to the left (double yellow)');
      if (dir === 'right' && e.dT === 0) return reject('already in rightmost lane');
      const nc = this.nextCorner();
      if (dir === 'left' && nc && nc.dist < 50) return reject(`too close to turn (${Math.round(nc.dist)} m)`);
    } else {
      if (e.path.kind === 'ramp') return reject('on exit ramp');
      if (!(dir === 'left' ? e.path.left : e.path.right)) return reject(dir === 'left' ? 'no lane to the left' : 'already in rightmost lane');
    }
    const shift = dir === 'left' ? 3.5 : -3.5;
    const g = this.gapCheck(e, shift, all);
    if (!g.ok) return reject(g.why);
    e.lc = { dir, t0: this.t, phase: 'signal', source, why };
    e.blinker = dir;
    this.lastAutoLc = this.t;
    this.event('info', `Changing lanes ${dir}: ${why}`);
    return true;
  }

  egoTick(dt, all) {
    const e = this.ego;
    const P = PROFILES[this.profile];
    const limit = this.speedLimit();
    let v0 = limit * (1 + this.speedOffset) * P.vf;
    const info = { reason: '', focus: new Set(), lead: null, stop: null, corner: null };
    this.info = info;

    // curvature / corner speed (city)
    if (this.mapName === 'city') {
      const nc = this.nextCorner();
      info.corner = nc;
      if (nc) v0 = Math.min(v0, nc.inArc ? 5 : Math.sqrt(25 + 2 * 1.6 * Math.max(0, nc.dist - 3)));
    } else if (e.path.kind !== 'ramp' && this.exitTarget()) {
      const dist = this.exitTarget().X0 - e.x;
      if (dist < 600) v0 = Math.min(v0, Math.sqrt(this.world.rampLimit ** 2 + 2 * 1.2 * Math.max(0, dist)));
    } else if (e.path.kind === 'ramp') {
      const rem = e.path.len - e.s;
      v0 = Math.min(v0, Math.sqrt(64 + 2 * 1.5 * Math.max(0, rem - 10)));
    }

    const naive = this.scn?.driver === 'naive';
    const lead = this.findLeader(e, this.mapName === 'city' ? 70 : 120, naive ? all.filter((o) => !o.hazard) : all);
    info.lead = lead;
    const stop = this.mapName === 'city' ? this.stopGap(e) : null;
    info.stop = stop;
    info.nextStop = this.mapName === 'city' ? this.nextStop(e) : null;

    if (e.mode === 'manual') {
      if (Date.now() - e.throttleAt > 400) e.throttle = 0;
      const th = e.throttle;
      e.a = th > 0 ? 3 * th - 0.1 : th < 0 ? 7 * th : -0.25;
      info.reason = 'Manual control: driver has the wheel';
    } else {
      let gap = lead ? lead.gap : null;
      let dv = lead ? e.v - lead.vl : 0;
      let s0 = 2;
      let byStop = false;
      if (stop && (gap === null || stop.gap < gap)) {
        gap = stop.gap;
        dv = e.v;
        s0 = 1;
        byStop = true;
      }
      e.a = idm(e.v, v0, gap, dv, P, s0);
      info.byStop = byStop;
    }
    if (e.crashHold) {
      e.a = -12;
      info.reason = 'Collision: vehicle stopped';
    }

    // lane change state machine
    if (e.lc) {
      const lc = e.lc;
      const shift = lc.dir === 'left' ? 3.5 : -3.5;
      if (lc.phase === 'signal' && this.t - lc.t0 >= 1.0) {
        const g = this.gapCheck(e, shift, all);
        if (g.ok) {
          lc.phase = 'move';
          if (this.mapName === 'city') e.dT = lc.dir === 'left' ? 3.5 : 0;
          else this.switchPath(e, lc.dir === 'left' ? e.path.left : e.path.right, 1.3);
        } else if (this.t - lc.t0 > 4) {
          this.event('warn', `Lane change ${lc.dir} aborted: ${g.why}`);
          this.lastReject = { dir: lc.dir, why: g.why, t: this.t };
          e.lc = null;
          e.blinker = null;
        }
      } else if (lc.phase === 'move' && Math.abs(e.d - e.dT) < 0.08) {
        this.event('info', `Lane change ${lc.dir} complete`);
        e.lc = null;
        e.blinker = null;
        e.lcCool = 6;
      }
    }
    e.lcCool -= dt;

    if (e.mode === 'auto' && !e.lc && !this.scn && this.t - this.lastAutoLc > 2) {
      if (this.mapName === 'city') this.cityLaneLogic(all, info);
      else this.hwyLaneLogic(all, info);
    }
  }

  cityLaneLogic(all, info) {
    const e = this.ego;
    const nc = info.corner;
    const lead = info.lead;
    if (e.dT === 0 && lead && lead.o.stalled && lead.gap < 45 && (!nc || nc.dist > 60)) {
      if (this.requestLaneChange('left', 'auto', `pass stalled vehicle #${lead.o.id}`, all)) this.passing = lead.o.id;
      else this.lastAutoLc = this.t; // retry in 2 s
      return;
    }
    if (e.dT > 0) {
      const passed = !this.passing || (() => {
        const o = this.vehicles.find((v) => v.id === this.passing);
        if (!o) return true;
        const dx = Math.cos(e.h) * (o.x - e.x) + Math.sin(e.h) * (o.y - e.y);
        return dx < -9;
      })();
      const soon = nc && nc.dist < 95;
      if (passed && (this.passing || soon)) {
        const why = soon ? `prepare for ${nc.text.replace('Turn right', 'right turn')}` : 'return to right lane';
        if (this.requestLaneChange('right', 'auto', why, all)) this.passing = null;
        else this.lastAutoLc = this.t;
      }
    }
  }

  hwyLaneLogic(all, info) {
    const e = this.ego;
    if (e.path.kind === 'ramp') return;
    const target = this.exitTarget();
    const lead = info.lead;
    if (lead && (lead.o.stalled || lead.vl < 3) && lead.gap < 90) {
      const dir = e.path.left ? 'left' : 'right';
      this.requestLaneChange(dir, 'auto', `pass ${lead.o.stalled ? 'stalled' : 'stopped'} vehicle #${lead.o.id}`, all);
      this.lastAutoLc = this.t;
      return;
    }
    if (target) {
      const dist = target.X0 - e.x;
      if (dist > 0 && dist < 1100 && e.path.right) {
        this.requestLaneChange('right', 'auto', `${target.name} in ${fmtDist(dist)}`, all);
        this.lastAutoLc = this.t;
      }
      return;
    }
    if (e.lcCool > 0) return;
    const v0 = this.speedLimit() * (1 + this.speedOffset) * PROFILES[this.profile].vf;
    if (lead && lead.gap < 70 && lead.vl < v0 - 2.5 && e.path.left) {
      if (this.requestLaneChange('left', 'auto', `pass slower vehicle #${lead.o.id}`, all)) return;
    }
    if (e.path.right) {
      // keep right except to pass: move right if the right lane is clear for a while
      const g = this.gapCheck(e, -3.6, all);
      const c = Math.cos(e.h);
      const sn = Math.sin(e.h);
      const slowAhead = this.vehicles.some((o) => {
        if (o.path !== e.path.right) return false;
        const dx = c * (o.x - e.x) + sn * (o.y - e.y);
        return dx > 0 && dx < 110 && o.v < v0 - 2;
      });
      if (g.ok && !slowAhead) this.requestLaneChange('right', 'auto', 'keep right except to pass', all);
    }
    this.lastAutoLc = this.t;
  }

  egoPost(dt) {
    const e = this.ego;
    const W = this.world;
    this.metrics.distance_m += e.v * dt;
    // highway: exits, wrap
    if (this.mapName === 'highway') {
      const tgt = this.exitTarget();
      if (e.path.kind !== 'ramp' && tgt) {
        if (e.path === W.E[2] && !e.lc && e.x >= tgt.X0 && e.x < tgt.X0 + 25) {
          e.path = tgt.path;
          e.s = tgt.path.project(e.x, e.y).s;
          e.d = 0;
          e.dT = 0;
          this.event('info', `Taking ${tgt.name}`);
        } else if (e.x > tgt.X0 + 25) {
          this.event('warn', `Missed ${tgt.name}: could not reach the exit lane, rerouting`);
          this.exitPlan = null;
          this.skipped = tgt.id;
        }
      }
      if (e.path.kind === 'ramp' && e.s >= e.path.len - 3) {
        const ex = W.exits.find((x) => x.path === e.path);
        const arrived = this.destId && W.destExit[this.destId] === ex.id;
        this.event('info', arrived ? `Arrived at ${ex.name}` : `Exited at ${ex.name}`);
        if (arrived) this.destId = null;
        this.exitPlan = null;
        this.respawnHighway('Demo loop: rejoining I-80 East');
      } else if (e.path.kind !== 'ramp' && e.x > HWY.XMAX - 80) {
        this.respawnHighway('Demo loop: back to the start of I-80 East');
      }
    } else if (this.destId) {
      const d = W.msg.destinations.find((x) => x.id === this.destId);
      const ds = e.path.project(d.x, d.y).s;
      if (mod(ds - e.s, e.path.len) < 5 || mod(ds - e.s, e.path.len) > e.path.len - 1) {
        this.event('info', `Arrived at ${d.name}`);
        this.destId = null;
        this.autoDestAt = this.t + 8;
      }
    } else if (this.autoDestAt !== null && this.t > this.autoDestAt) {
      this.autoDestAt = null;
      const d = this.pick(W.msg.destinations);
      this.destId = d.id;
      this.event('info', `Demo: new destination ${d.name}`);
    }

    // tour: always keep a destination
    if (this.tour && !this.destId && !this.scn) {
      const d = this.pick(W.msg.destinations);
      this.destId = d.id;
      this.autoDestAt = null;
      this.event('info', `Tour: heading to ${d.name}`);
    }
    // scripted scenario
    const scn = this.scn;
    if (scn) {
      if (scn.spawnAt !== undefined && this.t >= scn.spawnAt) {
        scn.spawnAt = undefined;
        this.spawnDartPed();
      }
      if (scn.hazard) {
        const h = scn.hazard;
        const gap = Math.hypot(h.x - e.x, h.y - e.y) - e.l / 2 - (h.kind === 'ped' ? 0.3 : h.l / 2);
        scn.minGap = Math.min(scn.minGap ?? 99, gap);
      }
      if (scn.status === 'running' && this.t - scn.t0 > 10) {
        scn.status = 'avoided';
        scn.note = `Predicted the hazard and braked: stopped with ${Math.max(0, scn.minGap ?? 0).toFixed(1)} m to spare`;
        this.event('info', `Scenario ${scn.name}: collision avoided`);
      }
    }

    // collisions
    for (const o of [...this.vehicles, ...this.peds]) {
      if (o.hidden) continue;
      const near = Math.abs(o.x - e.x) < 12 && Math.abs(o.y - e.y) < 12;
      const hit = near && obbOverlap(e, o);
      if (hit && !this.colliding.has(o.id)) {
        this.colliding.add(o.id);
        const dx = Math.cos(e.h) * (o.x - e.x) + Math.sin(e.h) * (o.y - e.y);
        const atFault = dx > 0 || o.kind === 'ped';
        this.metrics.collisions++;
        if (atFault) this.metrics.at_fault++;
        this.event('collision', `Collision with ${o.kind} #${o.id}${atFault ? ' (ego at fault)' : ''}`);
        o.crashed = true;
        if (this.scn && this.scn.status === 'running') {
          this.scn.status = 'collision';
          this.scn.note = `Hit ${o.kind} #${o.id} at ${mph(e.v)} mph: no prediction, braked too late`;
          e.crashHold = true;
          o.v = 0;
          o.v0 = 0;
          if (o.kind !== 'ped') o.stalled = true;
        }
        e.v = Math.min(e.v, 1);
      } else if (!hit && this.colliding.has(o.id)) this.colliding.delete(o.id);
    }

    // ttc
    const lead = this.info?.lead;
    if (lead && e.v - lead.vl > 0.1 && lead.o.kind !== 'ped') {
      const ttc = Math.max(0, lead.gap) / (e.v - lead.vl);
      if (ttc < 30) this.metrics.min_ttc = r2(this.metrics.min_ttc === null ? ttc : Math.min(this.metrics.min_ttc, ttc));
    }

    // violations
    const limit = this.speedLimit();
    if (e.v > limit * 1.1) {
      this.speeding += dt;
      if (this.speeding > 3 && !this.speedFlagged) {
        this.speedFlagged = true;
        this.metrics.violations++;
        this.event('violation', `Speeding: ${mph(e.v)} mph in a ${mph(limit)} mph zone`);
      }
    } else {
      this.speeding = 0;
      this.speedFlagged = false;
    }
    if (this.mapName === 'city') {
      const ns = this.nextStop(e);
      if (ns) {
        if (this.prevStop && this.prevStop.st === ns.st && this.prevStop.dist >= 0 && ns.dist < 0 && ns.light === 'R') {
          this.metrics.violations++;
          this.event('violation', `Ran red light at ${this.world.sigNames[ns.st.sig]}`);
        }
      }
      this.prevStop = ns;
    }
  }

  respawnHighway(msg) {
    const e = this.ego;
    e.path = this.world.E[1];
    e.s = -1300 - HWY.XMIN;
    e.d = 0;
    e.dT = 0;
    e.lc = null;
    e.blinker = null;
    this.skipped = null;
    // clear a spot
    for (const o of this.vehicles) if (o.path === e.path && Math.abs(o.s - e.s) < 30) o.s += 60;
    this.event('info', msg);
  }

  // ── scenarios
  startScenario(id, driver) {
    const def = SCENARIOS.find((x) => x.id === id);
    if (!def) {
      this.event('warn', `Unknown scenario ${id}`);
      return false;
    }
    driver = driver === 'naive' ? 'naive' : driver === 'oracle' ? 'oracle' : 'planner';
    this.reset({ map: def.map, stress: 'off', seed: 11 });
    const e = this.ego;
    this.destId = null;
    this.scn = { id: def.id, name: def.name, driver, status: 'running', note: driver === 'naive' ? 'Naive driver: follows lanes and lights, no prediction or safety layer' : 'Planner: prediction + RSS safety envelope', t0: this.t, hazard: null };
    if (def.id === 'lead_brake') {
      this.vehicles = this.vehicles.filter((o) => !(o.path === e.path || o.path === e.path.left || o.path === e.path.right) || Math.abs(o.s - e.s) > 160);
      e.v = 26;
      const lead = this.makeVehicle('car', e.path, e.s + 38 + e.l, 26, { brakeAt: this.t + 2.5, hazard: true, lcCool: 1e9 });
      lead.v = 26;
      this.vehicles.push(lead);
      this.scn.hazard = lead;
    } else if (def.id === 'ped_behind_bus') {
      e.v = 7;
      this.vehicles = this.vehicles.filter((o) => Math.hypot(o.x - e.x, o.y - e.y) > 70);
      this.peds = this.peds.filter((o) => Math.hypot(o.x - e.x, o.y - e.y) > 70);
      const sBus = e.s + 30;
      const bus = this.makeVehicle('bus', e.path, sBus, 0, { stalled: true, d: -4.3 });
      bus.v = 0;
      bus.v0 = 0;
      this.vehicles.push(bus);
      // the pedestrian waits just past the bus' nose, on the far (kerb) side, then crosses in front of us
      const p = e.path.pose(sBus + bus.l / 2 - 1.2, 0);
      const nx = -Math.sin(p.h);
      const ny = Math.cos(p.h);
      const path = new Path([
        [p.x - nx * 6.8, p.y - ny * 6.8],
        [p.x + nx * 9, p.y + ny * 9],
      ]);
      const ped = this.makePed(path, 0, { jay: true, hazard: true, goAt: this.t + 4.5 });
      ped.v0 = 1.8;
      ped.v = 0;
      this.peds.push(ped);
      this.scn.hazard = ped;
    } else if (def.id === 'zoo') {
      e.v = 4;
      const L = e.path;
      const deb = this.makeVehicle('debris', L, e.s + 22, 0, { stalled: true, d: 1.2 });
      deb.v = 0;
      deb.v0 = 0;
      deb.l = 1.1;
      deb.w = 0.9;
      const wrong = this.makeVehicle('car', L, e.s + 60, 0, { stalled: true, extraFlags: 'wrongway', yaw: Math.PI, d: 0.2 });
      wrong.v = 0;
      wrong.v0 = 0;
      const erratic = this.makeVehicle('car', L.left ?? L, e.s - 14, 0, { stalled: true, extraFlags: 'erratic,impaired' });
      erratic.v = 0;
      erratic.v0 = 0;
      this.vehicles.push(deb, wrong, erratic);
      const side = (ds, off, extra) => {
        const p = L.pose(e.s + ds, 0);
        const nx = -Math.sin(p.h);
        const ny = Math.cos(p.h);
        const path = new Path([
          [p.x + nx * off, p.y + ny * off],
          [p.x + nx * (off + 0.01), p.y + ny * (off + 0.01)],
        ]);
        const ped = this.makePed(path, 0, { jay: true, ...extra });
        ped.v = ped.v0 = 0;
        this.peds.push(ped);
      };
      side(12, -6.2, { extraFlags: 'child' });
      side(34, -7.5, { extraFlags: 'animal', l: 1.7, w: 0.45 });
    } else {
      e.v = 11;
      this.scn.spawnAt = this.t + 0.4;
    }
    this.updatePoses();
    this.event('warn', `Scenario: ${def.name} · driver: ${driver === 'naive' ? 'naive' : 'planner (ours)'}`);
    return true;
  }

  spawnDartPed() {
    const e = this.ego;
    const L = e.path;
    const p = L.pose(e.s + e.v * 2.6 + e.l / 2, 0);
    const nx = -Math.sin(p.h);
    const ny = Math.cos(p.h);
    // start on the right-hand curb, run across toward the left
    const path = new Path([
      [p.x - nx * 6.5, p.y - ny * 6.5],
      [p.x + nx * 12, p.y + ny * 12],
    ]);
    const ped = this.makePed(path, 0, { jay: true, hazard: true });
    ped.v = ped.v0 = 2.4;
    this.peds.push(ped);
    this.scn.hazard = ped;
    this.event('warn', `Pedestrian #${ped.id} running into the road`);
  }

  egoSignal() {
    if (this.mapName !== 'city') return null;
    const ns = this.info?.nextStop ?? this.nextStop(this.ego);
    if (!ns || ns.dist > 150) return null;
    const [, i, j] = ns.st.sig.split('_').map(Number);
    const nc = this.nextCorner();
    const movement = nc && !nc.inArc && nc.dist < ns.dist + 25 ? 'right' : 'straight';
    return { color: ns.light, arrow: false, movement, dist: r2(ns.dist), time_left: r2(signalTimeLeft(this.t + (i * 7 + j * 13), ns.st.group)) };
  }

  // ── commands
  command(msg) {
    const e = this.ego;
    switch (msg.cmd) {
      case 'set_destination': {
        if (msg.id === null || msg.id === undefined) {
          this.destId = null;
          this.autoDestAt = null;
          this.event('info', 'Destination cleared');
          break;
        }
        const d = this.world.msg.destinations.find((x) => x.id === msg.id);
        if (!d) {
          this.event('warn', `Unknown destination ${msg.id}`);
          break;
        }
        this.destId = d.id;
        this.autoDestAt = null;
        this.skipped = null;
        this.event('info', `Destination set: ${d.name}`);
        break;
      }
      case 'lane_change':
        if (msg.dir === 'left' || msg.dir === 'right') {
          this.requestLaneChange(msg.dir, 'driver', 'driver request', [...this.vehicles, ...this.peds, e]);
        }
        break;
      case 'exit': {
        if (this.mapName !== 'highway') {
          this.event('warn', 'No exits on this map');
          break;
        }
        const nx = this.nextExit();
        if (!nx) {
          this.event('warn', 'No exit ahead');
          break;
        }
        if (msg.action === 'take') {
          this.exitPlan = nx.id;
          if (this.skipped === nx.id) this.skipped = null;
          this.event('info', `Will take ${nx.name} (${fmtDist(nx.X0 - e.x)})`);
        } else {
          this.skipped = nx.id;
          if (this.exitPlan === nx.id) this.exitPlan = null;
          this.event('info', `Skipping ${nx.name}`);
        }
        break;
      }
      case 'profile':
        if (PROFILES[msg.value]) {
          this.profile = msg.value;
          this.event('info', `Driving profile: ${msg.value}`);
        }
        break;
      case 'speed_offset':
        if (Number.isFinite(msg.value)) {
          this.speedOffset = clamp(msg.value, -0.2, 0.2);
          this.event('info', `Speed offset ${this.speedOffset >= 0 ? '+' : ''}${Math.round(this.speedOffset * 100)}%`);
        }
        break;
      case 'takeover': {
        const on = !!msg.on;
        if (on && e.mode !== 'manual') {
          e.mode = 'manual';
          e.lc = null;
          e.blinker = null;
          this.metrics.interventions++;
          this.event('warn', 'Driver takeover: manual control');
        } else if (!on && e.mode !== 'auto') {
          e.mode = 'auto';
          e.throttle = 0;
          this.event('info', 'Autopilot re-engaged');
        }
        break;
      }
      case 'manual':
        if (e.mode === 'manual' && Number.isFinite(msg.throttle)) {
          e.throttle = clamp(msg.throttle, -1, 1);
          e.throttleAt = Date.now();
        }
        break;
      case 'pause':
        if (!!msg.on !== this.paused) {
          this.paused = !!msg.on;
          this.event('info', this.paused ? 'Paused' : 'Resumed');
        }
        break;
      case 'step':
        if (this.paused) this.stepQueue++;
        break;
      case 'sim_speed':
        if (Number.isFinite(msg.value)) this.simSpeed = clamp(msg.value, 0.25, 8);
        break;
      case 'tour':
        this.tour = !!msg.on;
        if (!this.tour) {
          this.destId = null;
          this.autoDestAt = null;
        }
        this.event('info', this.tour ? 'Tour on: auto destinations' : 'Tour off');
        break;
      case 'scenario':
        if (this.startScenario(msg.id, msg.driver)) return 'reset';
        break;
      case 'perception':
        this.percMode = msg.value === 'truth' ? 'truth' : 'cameras';
        this.event('info', `Perception: ${this.percMode === 'truth' ? 'ground truth' : 'cameras'}`);
        break;
      case 'reset':
        this.reset({ map: msg.map, stress: msg.stress, seed: msg.seed === null || msg.seed === undefined ? null : Number(msg.seed) });
        return 'reset';
      default:
        console.log('[mock] unknown command', msg);
    }
    return null;
  }

  // ── output
  buildPlan() {
    const e = this.ego;
    const info = this.info ?? { focus: new Set() };
    const all = [...this.vehicles, ...this.peds, e];
    const STEP = 0.25;
    const N = 17;
    const traj = (acc, shift, latDur = 3, vMin = 0) => {
      const pts = [];
      let v = Math.max(e.v, vMin);
      let s = e.s;
      for (let k = 0; k < N; k++) {
        const t = k * STEP;
        const f = clamp(t / latDur, 0, 1);
        const d = e.d + shift * (f * f * (3 - 2 * f));
        const p = e.path.pose(s, d);
        pts.push([r2(p.x), r2(p.y)]);
        v = Math.max(0, v + acc * STEP);
        s += v * STEP;
      }
      return pts;
    };
    const cands = [];
    const a = e.a;
    const lcDir = e.lc?.dir ?? null;
    const remShift = e.dT - e.d;
    const keepPts = traj(a, lcDir && this.mapName === 'city' ? remShift : 0);
    const sgn = (x) => (x > -0.05 ? '+' : '−') + Math.abs(x).toFixed(1);
    const isCity = this.mapName === 'city';
    const ruleText = (why) => why;

    if (lcDir) {
      cands.push({ name: `Change lane ${lcDir} · ${sgn(a)} m/s²`, ok: true, score: 3.6, why: '', pts: keepPts, chosen: true });
    } else {
      cands.push({ name: `Keep lane · ${sgn(a)} m/s²`, ok: true, score: r2(3.3 - 0.12 * Math.abs(a)), why: '', pts: keepPts, chosen: true });
    }
    for (const dir of ['left', 'right']) {
      if (lcDir === dir) continue;
      const shift = dir === 'left' ? 3.5 : -3.5;
      let ok = true;
      let why = '';
      if (isCity) {
        if (dir === 'left' && e.dT > 0) [ok, why] = [false, 'Double yellow: would enter oncoming traffic'];
        if (dir === 'right' && e.dT === 0) [ok, why] = [false, 'Leaves drivable area: bike lane / curb'];
      } else if (e.path.kind === 'ramp') [ok, why] = [false, 'On exit ramp: single lane'];
      else if (!(dir === 'left' ? e.path.left : e.path.right)) [ok, why] = [false, dir === 'left' ? 'Median barrier: no lane to the left' : 'Shoulder: no lane to the right'];
      if (ok) {
        const g = this.gapCheck(e, shift, all);
        if (!g.ok) [ok, why] = [false, g.why];
      }
      const pts = traj(Math.min(Math.max(a, 0), 0.3), shift, 3, 4);
      cands.push({ name: `Change lane ${dir}`, ok, score: ok ? r2(dir === 'right' && !isCity ? 2.6 : 2.1) : null, why: ruleText(why), pts });
    }
    const stop = info.stop;
    if (stop && stop.ns.light !== 'G') {
      cands.push({
        name: 'Proceed through intersection',
        ok: false,
        score: null,
        why: `${stop.ns.light === 'R' ? 'Red' : 'Yellow'} light at ${this.world.sigNames[stop.ns.st.sig]} (${stop.ns.st.sig}.${stop.ns.st.group}=${stop.ns.light})`,
        pts: traj(0.8, 0),
      });
    } else if (e.v > 1) {
      cands.push({ name: 'Hard stop · −4.0 m/s²', ok: true, score: 0.9, why: '', pts: traj(-4, 0) });
    }
    if (e.v > 1 && e.mode === 'auto') {
      const lead = info.lead;
      const accelPts = traj(1.5, 0);
      let ok = true;
      let why = '';
      if (lead && lead.gap < 25) [ok, why] = [false, `Collision with ${lead.o.kind === 'ped' ? 'ped' : 'vehicle'} #${lead.o.id} in ${(lead.gap / Math.max(0.5, e.v + 1.5 - lead.vl)).toFixed(1)} s`];
      else if (e.v > this.speedLimit() * 1.02) [ok, why] = [false, `Exceeds speed limit (${mph(this.speedLimit())} mph)`];
      cands.push({ name: 'Accelerate · +1.5 m/s²', ok, score: ok ? 1.8 : null, why, pts: accelPts });
    }

    // predictions
    const preds = [];
    const focus = new Set();
    const planPts = cands[0].pts;
    const near = [...this.vehicles, ...this.peds]
      .filter((o) => !o.hidden && Math.hypot(o.x - e.x, o.y - e.y) < 70)
      .sort((p, q) => Math.hypot(p.x - e.x, p.y - e.y) - Math.hypot(q.x - e.x, q.y - e.y))
      .slice(0, 30);
    for (const o of near) {
      const pts = [];
      let risk = false;
      const thr = o.kind === 'ped' ? 2.4 : 2.8;
      for (let k = 0; k <= 12; k++) {
        const t = k * 0.25;
        const dd = o.d * Math.exp(-t * 1.2);
        const p = o.path.pose(o.s + o.v * t, dd);
        pts.push([r2(p.x), r2(p.y)]);
        const q = planPts[Math.min(k, planPts.length - 1)];
        if (k > 0 && Math.hypot(p.x - q[0], p.y - q[1]) < thr && e.v > 0.5) risk = true;
      }
      if (o.v < 0.2 && !o.stalled) continue;
      preds.push({ id: o.id, pts, risk });
      if (risk) focus.add(o.id);
    }
    const lead = info.lead;
    if (lead && lead.gap < 50) focus.add(lead.o.id);
    for (const o of near) {
      if (o.jay || o.cutinUntil > this.t || (o.flagRunner && Math.hypot(o.x - e.x, o.y - e.y) < 45)) focus.add(o.id);
    }

    // reason
    let reason = info.reason;
    if (!reason) {
      const tgt = this.exitTarget();
      if (lead && lead.o.kind === 'ped' && lead.gap < 30) {
        reason = lead.o.jay ? `Yielding to pedestrian #${lead.o.id} crossing mid-block` : `Yielding to pedestrian #${lead.o.id} in crosswalk`;
      } else if (lead && lead.o.cutinUntil > this.t && lead.gap < 40) {
        reason = `Braking: vehicle #${lead.o.id} cutting in (gap ${lead.gap.toFixed(0)} m)`;
      } else if (info.byStop && stop) {
        const nm = this.world.sigNames[stop.ns.st.sig];
        reason = e.v < 0.3 ? `Waiting for green at ${nm}` : `Stopping for ${stop.ns.light === 'R' ? 'red' : 'yellow'} light at ${nm}`;
      } else if (e.lc) {
        reason = `${e.lc.phase === 'signal' ? 'Signaling' : 'Moving'} ${e.lc.dir}: ${e.lc.why}`;
      } else if (tgt && tgt.X0 - e.x < 1100) {
        reason = `Following route: ${tgt.name} in ${fmtDist(tgt.X0 - e.x)}`;
      } else if (e.path.kind === 'ramp') {
        reason = 'On exit ramp: slowing for the ramp curve';
      } else if (lead && lead.o.stalled && lead.gap < 60) {
        reason = `Stalled vehicle #${lead.o.id} ahead: looking for a gap to pass`;
      } else if (lead && lead.gap < 45 && lead.o.kind !== 'ped') {
        reason = `Following vehicle #${lead.o.id} at ${(lead.gap / Math.max(e.v, 1)).toFixed(1)} s`;
      } else if (info.corner && info.corner.dist < 40) {
        reason = `Slowing for ${info.corner.text.replace('Turn right', 'right turn')}`;
      } else {
        reason = `Cruising at ${mph(e.v)} mph · lane clear`;
      }
      if (this.lastReject && this.t - this.lastReject.t < 2.5 && !e.lc) {
        reason = `Lane change ${this.lastReject.dir} rejected: ${this.lastReject.why}`;
      }
    }
    if (this.paused) reason = `Paused · ${reason}`;

    const chosen = cands[0];
    const rest = cands.slice(1).sort((p, q) => (q.ok - p.ok) || ((q.score ?? 0) - (p.score ?? 0)));
    return {
      path: chosen.pts,
      candidates: [chosen, ...rest].map(({ chosen: _c, ...c }) => c),
      reason,
      predictions: preds,
      focus: [...focus],
    };
  }

  buildRoute() {
    const e = this.ego;
    const empty = { pts: [], dest: null, next: null, eta_s: null, remaining_m: null };
    if (this.mapName === 'city') {
      if (!this.destId) return empty;
      const d = this.world.msg.destinations.find((x) => x.id === this.destId);
      const L = e.path;
      const ds = L.project(d.x, d.y).s;
      const rem = mod(ds - e.s, L.len);
      let next = { text: `Arrive at ${d.name}`, dist: r2(rem) };
      const nc = this.nextCorner();
      if (nc && nc.dist < rem && !nc.inArc) next = { text: nc.text, dist: r2(nc.dist) };
      return {
        pts: L.polyline(e.s, e.s + rem, 4, 0),
        dest: d.name,
        next,
        eta_s: r2(rem / Math.max(e.v, 6) + 4),
        remaining_m: r2(rem),
      };
    }
    const tgt = this.exitTarget();
    if (e.path.kind === 'ramp') {
      const ex = this.world.exits.find((x) => x.path === e.path);
      const rem = e.path.len - e.s;
      const dname = this.destId ? this.world.msg.destinations.find((x) => x.id === this.destId)?.name : ex.name;
      return {
        pts: e.path.polyline(e.s, e.path.len, 6),
        dest: dname,
        next: { text: `Continue onto ${ex.road}`, dist: r2(rem) },
        eta_s: r2(rem / Math.max(e.v, 8)),
        remaining_m: r2(rem),
      };
    }
    if (!tgt) {
      if (!this.destId) return empty;
      const d = this.world.msg.destinations.find((x) => x.id === this.destId);
      return { pts: [], dest: d.name, next: { text: 'Continue on I-80 E (exit passed, looping)', dist: r2(HWY.XMAX - 80 - e.x) }, eta_s: null, remaining_m: null };
    }
    const toExit = tgt.X0 - e.x;
    const lane = this.world.E[2];
    const sNow = lane.project(e.x, e.y).s;
    const pts = [[r2(e.x), r2(e.y)], ...lane.polyline(sNow + Math.min(40, toExit), sNow + toExit, 20), ...tgt.path.polyline(0, tgt.path.len, 8).slice(1)];
    const rem = toExit + tgt.path.len;
    return {
      pts,
      dest: this.destId ? this.world.msg.destinations.find((x) => x.id === this.destId)?.name ?? tgt.name : tgt.name,
      next: { text: `Take ${tgt.name}`, dist: r2(Math.max(0, toExit)) },
      eta_s: r2(rem / Math.max(e.v, 10)),
      remaining_m: r2(rem),
    };
  }

  buildLaw() {
    const e = this.ego;
    const info = this.info ?? {};
    const limit = this.speedLimit();
    const checks = [];
    const lead = info.lead;
    if (this.mapName === 'city') {
      const ns = info.nextStop;
      let detail = 'No signal ahead';
      if (ns && ns.dist < 70) {
        const nm = this.world.sigNames[ns.st.sig];
        detail = `${nm}: ${ns.light === 'G' ? 'green' : ns.light === 'Y' ? 'yellow' : e.mode === 'auto' ? 'red, stopping' : 'red'}`;
      }
      const runningRed = e.mode === 'manual' && ns && ns.light === 'R' && ns.dist < (e.v * e.v) / (2 * 6) && e.v > 2;
      checks.push({ name: 'Traffic signal', ok: !runningRed, detail: runningRed ? `${detail} (cannot stop in time)` : detail });
    }
    checks.push({ name: 'Speed limit', ok: e.v <= limit * 1.1, detail: `${mph(e.v)} / ${mph(limit)} mph` });
    const hw = lead && lead.o.kind !== 'ped' ? lead.gap / Math.max(e.v, 0.1) : null;
    checks.push({
      name: 'Following distance',
      ok: hw === null || hw >= 1.0 || e.v < 3,
      detail: hw === null || lead.gap > 90 ? 'Clear' : `${hw.toFixed(1)} s to #${lead.o.id}`,
    });
    if (this.mapName === 'city') {
      const ped = lead && lead.o.kind === 'ped' && lead.gap < 30 ? lead.o : null;
      const tooClose = ped && lead.gap < 2 && e.v > 1.5;
      checks.push({ name: 'Pedestrian right-of-way', ok: !tooClose, detail: ped ? `Yielding to #${ped.id}` : 'Clear' });
    } else {
      const right = !e.path.right || e.path.kind === 'ramp';
      const passing = e.lc || (lead && lead.gap < 90) || this.exitTarget();
      checks.push({ name: 'Keep right except to pass', ok: !!(right || passing), detail: right ? 'Rightmost lane' : passing ? 'Passing / positioning' : 'Lingering in passing lane' });
    }
    checks.push({ name: 'Signal before lane change', ok: true, detail: e.lc ? `Blinker ${e.lc.dir} ≥1 s` : 'No lane change' });
    return { ruleset: 'US-generic (sim)', speed_limit: r2(limit), checks };
  }

  nearestLane() {
    const e = this.ego;
    let best = null;
    for (const L of this.laneLookup) {
      const pr = L.project(e.x, e.y);
      if (pr.dist > 3) continue;
      const hh = L.sample(pr.s).h;
      if (Math.cos(hh - e.h) < 0.5) continue;
      if (!best || pr.dist < best.dist) best = { id: L.id, dist: pr.dist };
    }
    return best ? best.id : null;
  }

  /** v1.2 perception: per-camera FOV + range + 2D occlusion by vehicles; coasting ≤ 1 s; occluded within 80 m */
  perception() {
    const e = this.ego;
    const truth = this.percMode === 'truth';
    const all = [...this.vehicles.filter((o) => !o.hidden), ...this.peds];
    const near = all.filter((o) => Math.abs(o.x - e.x) < 170 && Math.abs(o.y - e.y) < 170);
    const occluders = near.filter((o) => o.kind === 'car' || o.kind === 'truck' || o.kind === 'bus');
    const per_cam = {};
    const visible = new Set();
    const c = Math.cos(e.h);
    const sn = Math.sin(e.h);
    for (const cam of CAMERAS) {
      const ids = [];
      const cx = e.x + cam.x * c - cam.y * sn;
      const cy = e.y + cam.x * sn + cam.y * c;
      const yaw = e.h + (cam.yaw_deg * Math.PI) / 180;
      const half = (cam.hfov_deg * Math.PI) / 360;
      for (const o of near) {
        const dx = o.x - cx;
        const dy = o.y - cy;
        const d = Math.hypot(dx, dy);
        const kind = o.kind === 'ped' ? 'pedestrian' : o.kind === 'bike' ? 'cyclist' : 'vehicle';
        if (d > cam.ranges_m[kind]) continue;
        if (Math.abs(wrapPi(Math.atan2(dy, dx) - yaw)) > half) continue;
        if (!truth) {
          const tall = o.kind === 'truck' || o.kind === 'bus';
          let blocked = false;
          for (const b of occluders) {
            if (b === o || (tall && b.kind === 'car')) continue;
            if (Math.abs(b.x - cx) > d + 8 || Math.abs(b.y - cy) > d + 8) continue;
            if (segHitsBox(cx, cy, o.x, o.y, b.x, b.y, b.h, b.l, b.w)) {
              blocked = true;
              break;
            }
          }
          if (blocked) continue;
        }
        ids.push(o.id);
        visible.add(o.id);
      }
      per_cam[cam.name] = ids;
    }
    if (truth) {
      const ids = all.map((o) => o.id);
      return { mode: 'truth', visible: ids, tracked: ids, occluded: [], per_cam };
    }
    const tracked = new Set(visible);
    for (const id of visible) this.lastSeen.set(id, this.t);
    for (const [id, t] of this.lastSeen) {
      if (this.t - t <= 1) tracked.add(id);
      else this.lastSeen.delete(id);
    }
    const occluded = near.filter((o) => !visible.has(o.id) && Math.hypot(o.x - e.x, o.y - e.y) <= 80).map((o) => o.id);
    return { mode: 'cameras', visible: [...visible], tracked: [...tracked], occluded, per_cam };
  }

  snapshot() {
    const e = this.ego;
    const agents = [];
    for (const o of this.vehicles) {
      if (o.hidden) continue;
      const flags = [];
      if (o.a < -1) flags.push('brake');
      if (o.flagRunner) flags.push('runner');
      if (o.cutinUntil > this.t) flags.push('cutin');
      if (o.stalled) flags.push('stalled');
      if (o.crashed) flags.push('crashed');
      if (o.extraFlags) flags.push(o.extraFlags);
      agents.push([o.id, o.kind, r2(o.x), r2(o.y), r3(o.h), r2(o.v), r2(o.l), r2(o.w), flags.join(',')]);
    }
    for (const p of this.peds) agents.push([p.id, 'ped', r2(p.x), r2(p.y), r3(p.h), r2(p.v), p.l ?? 0.5, p.w ?? 0.5, [p.jay && !p.extraFlags ? 'jaywalk' : '', p.crashed ? 'crashed' : '', p.extraFlags ?? ''].filter(Boolean).join(',')]);
    const events = this.events;
    this.events = [];
    return {
      type: 'state',
      t: r2(this.t),
      paused: this.paused,
      sim_speed: this.simSpeed,
      profile: this.profile,
      speed_offset: this.speedOffset,
      tour: this.tour,
      perception: this.perception(),
      driver: this.scn?.driver ?? 'planner',
      ego_signal: this.egoSignal(),
      scenario: this.scn ? { id: this.scn.id, name: this.scn.name, driver: this.scn.driver, status: this.scn.status, note: this.scn.note, t: r2(this.t - this.scn.t0) } : null,
      ego: {
        x: r2(e.x), y: r2(e.y), h: r3(e.h), v: r2(e.v), a: r2(e.a), l: e.l, w: e.w,
        mode: e.mode, blinker: e.blinker, lane: this.nearestLane(),
      },
      agents,
      signals: this.sig,
      plan: this.buildPlan(),
      route: { ...this.buildRoute(), roam: !this.destId },
      law: this.buildLaw(),
      metrics: { ...this.metrics, distance_m: r2(this.metrics.distance_m) },
      events,
    };
  }

  advance() {
    if (this.paused) {
      if (this.stepQueue > 0) {
        this.stepQueue--;
        this.tick(DT);
      }
      return;
    }
    if (this.simSpeed < 1) this.tick(DT * this.simSpeed);
    else for (let i = 0; i < Math.round(this.simSpeed); i++) this.tick(DT);
  }
}

// ───────────────────────────── server ─────────────────────────────
const sim = new Sim();
const wss = new WebSocketServer({ port: PORT, path: '/ws' });
const hello = {
  type: 'hello',
  version: 1.1,
  maps: ['metro', 'city', 'highway'],
  stress_levels: ['off', 'normal', 'extreme'],
  scenarios: SCENARIOS,
  drivers: ['planner', 'naive', 'oracle'],
  perception: ['cameras', 'truth'],
};

wss.on('connection', (ws, req) => {
  console.log(`[mock] client connected (${req.socket.remoteAddress}); ${wss.clients.size} total`);
  ws.send(JSON.stringify(hello));
  ws.send(JSON.stringify(sim.mapMsg));
  ws.on('message', (raw) => {
    let msg;
    try {
      msg = JSON.parse(String(raw));
    } catch {
      return;
    }
    if (!msg || typeof msg.cmd !== 'string') return;
    if (msg.cmd !== 'manual') console.log('[mock] cmd', JSON.stringify(msg));
    const r = sim.command(msg);
    if (r === 'reset') {
      const m = JSON.stringify(sim.mapMsg);
      for (const c of wss.clients) if (c.readyState === 1) c.send(m);
    }
  });
  ws.on('close', () => console.log(`[mock] client left; ${wss.clients.size} remaining`));
});

function broadcast() {
  const payload = JSON.stringify(sim.snapshot());
  for (const c of wss.clients) if (c.readyState === 1 && c.bufferedAmount < 4e6) c.send(payload);
}

if (!JITTER) {
  setInterval(() => {
    const t0 = performance.now();
    sim.advance();
    broadcast();
    const dt = performance.now() - t0;
    if (dt > 40) console.log(`[mock] slow tick ${dt.toFixed(1)} ms`);
  }, DT * 1000);
} else {
  // uneven cadence: 35-85 ms between frames, 6 % chance of a 120-180 ms stall; ticks accrue in wall time
  let acc = 0;
  let last = performance.now();
  const loop = () => {
    const now = performance.now();
    acc += ((now - last) / 1000) * (sim.paused ? 0 : sim.simSpeed);
    last = now;
    if (sim.paused) sim.advance(); // handles step
    else
      while (acc >= DT) {
        acc -= DT;
        sim.tick(DT);
      }
    broadcast();
    const wait = Math.random() < 0.06 ? 120 + Math.random() * 60 : 35 + Math.random() * 50;
    setTimeout(loop, wait);
  };
  setTimeout(loop, 50);
}

console.log(`[mock] FSD mock sim on ws://localhost:${PORT}/ws  (maps: metro, city, highway${JITTER ? '; jittery cadence' : ''})`);
