import type { SimEvent, StateMsg } from '../types';
import { $, clock, dist, el, esc } from './format';

const MAX_EVENTS = 200;

/** Right-hand "what it's thinking" panel. */
export class ThinkingPanel {
  private reason = $('#reason');
  private cands = $('#cands');
  private checks = $('#checks');
  private ruleset = $('#law-ruleset');
  private metrics = $('#metrics');
  private watch = $('#watch');
  private lastWatch = '';
  private events = $('#events');
  private candRows: { li: HTMLElement; nm: HTMLElement; sc: HTMLElement; why: HTMLElement; key: string }[] = [];
  private lastChecks = '';
  private lastMetrics = '';
  private lastRender = 0;

  constructor() {
    $('#log-clear').addEventListener('click', () => this.clearEvents());
  }

  /** plan / law / metrics for the displayed frame (throttled). Events are appended on arrival via addEvents. */
  update(s: StateMsg, nowMs: number): void {
    if (nowMs - this.lastRender < 100) return;
    this.lastRender = nowMs;

    const plan = s.plan;
    const reason = plan?.reason || '—';
    if (this.reason.textContent !== reason) this.reason.textContent = reason;

    this.renderCands(plan?.candidates ?? []);

    // online behaviour model: road users the brain has learned to be careful around
    const wl = plan?.watch ?? [];
    const wk = JSON.stringify(wl);
    if (wk !== this.lastWatch) {
      this.lastWatch = wk;
      this.watch.innerHTML = wl.length
        ? wl
            .map((a) => {
              const pct = Math.round(a.risk * 100);
              const why = a.why || (a.hard_brakes >= 0.5 ? 'brakes hard for no reason' : a.excursions >= 0.5 ? 'drifts out of lane' : 'erratic');
              return `<li class="${pct >= 50 ? 'bad' : 'ok'}" title="risk ${pct}%"><i class="dot"></i><span>${esc(a.kind)} #${a.id}</span><span class="det">${esc(why)} · ${pct}%</span></li>`;
            })
            .join('')
        : '<li class="muted">Nobody unusual</li>';
    }

    const law = s.law;
    const lk = JSON.stringify([law?.ruleset, law?.checks]);
    if (lk !== this.lastChecks) {
      this.lastChecks = lk;
      this.ruleset.textContent = law?.ruleset ?? '';
      const checks = law?.checks ?? [];
      this.checks.innerHTML = checks.length
        ? checks
            .map(
              (c) =>
                `<li class="${c.ok ? 'ok' : 'bad'}" title="${esc(c.detail)}"><i class="dot"></i><span>${esc(c.name)}</span><span class="det">${esc(c.detail)}</span></li>`,
            )
            .join('')
        : '<li class="muted">No checks</li>';
    }

    const m = s.metrics;
    const ttc = m?.min_ttc;
    const rows: [string, string, boolean][] = [
      ['Collisions', String(m?.collisions ?? 0), (m?.collisions ?? 0) > 0],
      ['At fault', String(m?.at_fault ?? 0), (m?.at_fault ?? 0) > 0],
      ['Violations', String(m?.violations ?? 0), (m?.violations ?? 0) > 0],
      ['Min TTC', ttc === null || ttc === undefined || !Number.isFinite(ttc) || ttc >= 99 ? '—' : `${ttc.toFixed(1)} s`, Number.isFinite(ttc as number) && (ttc as number) < 1.5],
      ['Distance', dist(m?.distance_m ?? 0), false],
      ['Takeovers', String(m?.interventions ?? 0), false],
    ];
    // independent crash watchdog running on this session (server side)
    const wd = s.watchdog;
    if (wd) {
      const c = wd.counts || {};
      const serious = ['crash', 'overlap', 'missed_collision', 'late_collision', 'tunnel', 'teleport', 'nan', 'exception']
        .reduce((n, k) => n + (c[k] || 0), 0);
      rows.push(['Watchdog alerts', serious ? String(serious) : 'OK', serious > 0]);
      rows.push(['Near misses', String(c['near_miss'] || 0), (c['near_miss'] || 0) > 0]);
      rows.push(['Closest gap', wd.min_gap_m === null || wd.min_gap_m === undefined ? '—' : `${wd.min_gap_m.toFixed(2)} m`,
        wd.min_gap_m !== null && wd.min_gap_m !== undefined && wd.min_gap_m < 0.3]);
    }
    const mk = JSON.stringify(rows);
    if (mk !== this.lastMetrics) {
      this.lastMetrics = mk;
      this.metrics.innerHTML = rows.map(([k, v, bad]) => `<div class="metric${bad ? ' bad' : ''}"><b>${esc(v)}</b><span>${k}</span></div>`).join('');
    }
  }

  /** candidate rows are patched in place (scores change every state; rebuilding the list thrashes layout/GC) */
  private renderCands(cands: NonNullable<NonNullable<StateMsg['plan']>['candidates']>): void {
    let best = -1;
    let bestScore = -Infinity;
    for (let i = 0; i < cands.length; i++) {
      const c = cands[i];
      if (c.ok && (c.score ?? -Infinity) > bestScore) {
        bestScore = c.score ?? -Infinity;
        best = i;
      }
    }
    if (!cands.length) {
      if (this.candRows.length || !this.cands.firstChild) {
        this.candRows.length = 0;
        this.cands.innerHTML = '<li class="muted">No candidates</li>';
      }
      return;
    }
    if (!this.candRows.length) this.cands.replaceChildren();
    while (this.candRows.length < cands.length) {
      const li = el('li');
      const nm = el('span', 'nm');
      const sc = el('span', 'sc');
      const why = el('span', 'why');
      li.append(el('i', 'dot'), nm, sc, why);
      this.cands.append(li);
      this.candRows.push({ li, nm, sc, why, key: '' });
    }
    while (this.candRows.length > cands.length) this.candRows.pop()!.li.remove();
    for (let i = 0; i < cands.length; i++) {
      const c = cands[i];
      const r = this.candRows[i];
      const cls = (c.ok ? 'ok' : 'bad') + (i === best ? ' chosen' : '');
      const score = c.ok && c.score !== null && Number.isFinite(c.score) ? c.score.toFixed(2) : c.ok ? '' : 'rejected';
      const why = c.why || '';
      const key = cls + '|' + c.name + '|' + score + '|' + why;
      if (key === r.key) continue;
      r.key = key;
      if (r.li.className !== cls) r.li.className = cls;
      if (r.nm.textContent !== c.name) r.nm.textContent = c.name;
      if (r.sc.textContent !== score) r.sc.textContent = score;
      if (r.why.textContent !== why) {
        r.why.textContent = why;
        r.why.hidden = !why;
      }
      const title = why || c.name;
      if (r.li.title !== title) r.li.title = title;
    }
  }

  addEvents(evs: SimEvent[]): void {
    const frag = document.createDocumentFragment();
    for (const ev of evs) {
      const li = el('li', String(ev.kind ?? 'info'));
      const t = el('time', undefined, clock(ev.t));
      const span = el('span', undefined, ev.text);
      li.append(t, span);
      frag.prepend(li);
    }
    this.events.prepend(frag);
    while (this.events.childElementCount > MAX_EVENTS) this.events.lastElementChild?.remove();
  }

  clearEvents(): void {
    this.events.replaceChildren();
  }

  reset(mapName?: string): void {
    if (mapName && this.events.childElementCount) {
      const li = el('li', 'divider', `── new map: ${mapName} ──`);
      this.events.prepend(li);
    }
    this.lastChecks = this.lastMetrics = '';
    this.candRows.length = 0;
    this.reason.textContent = '—';
    this.cands.replaceChildren();
    this.checks.replaceChildren();
  }
}
