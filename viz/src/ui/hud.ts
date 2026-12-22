import type { FramePerception } from '../frames';
import type { EgoSignal, StateMsg } from '../types';
import { blinkerOf } from '../types';
import { $, dist, eta, mph, txt } from './format';

const ICONS = {
  left: '<path d="M17 21v-8a4 4 0 0 0-4-4H6"/><path d="m10 5-4 4 4 4"/>',
  right: '<path d="M7 21v-8a4 4 0 0 1 4-4h7"/><path d="m14 5 4 4-4 4"/>',
  exit: '<path d="M8 21v-7l9-9"/><path d="M11 5h6v6"/>',
  arrive: '<path d="M6 21V4"/><path d="M6 4h12l-2.5 4 2.5 4H6"/>',
  uturn: '<path d="M8 21V9a4 4 0 0 1 8 0v4"/><path d="m12 10 4 4 4-4"/>',
  straight: '<path d="M12 21V5"/><path d="m7 10 5-5 5 5"/>',
};

function iconFor(text: string): string {
  const t = text.toLowerCase();
  const key = /arriv|destination/.test(t)
    ? 'arrive'
    : /u-?turn/.test(t)
      ? 'uturn'
      : /exit|ramp/.test(t)
        ? 'exit'
        : /left/.test(t)
          ? 'left'
          : /right/.test(t)
            ? 'right'
            : 'straight';
  return `<svg viewBox="0 0 24 24">${ICONS[key]}</svg>`;
}

/** Left HUD (speed, limit, autopilot, blinkers, ruleset) + top-centre navigation cards. */
export class Hud {
  private speed = $('#speed');
  private limitSign = $('#limit-sign');
  private limit = $('#limit');
  private ap = $('#ap');
  private apText = $('#ap-text');
  private blinkL = document.getElementById('blink-l')!;
  private blinkR = document.getElementById('blink-r')!;
  private ruleset = $('#ruleset');
  private wx = $('#wx');
  private wxLabel = $('#wx-label');
  private wxMu = $('#wx-mu');
  private wxVis = $('#wx-vis');
  private wxCue = $('#wx-cue');
  private wxBmu = $('#wx-bmu');
  private wxBvis = $('#wx-bvis');
  private wxVmax = $('#wx-vmax');
  private maneuver = $('#maneuver');
  private mIcon = $('#m-icon');
  private mDist = $('#m-dist');
  private mText = $('#m-text');
  private dest = $('#dest');
  private destName = $('#dest-name');
  private destEta = $('#dest-eta');
  private destRoam = $('#dest-roam');
  private sigw = $('#sigw');
  private sigColor = $('#sigw-color');
  private sigMove = $('#sigw-move');
  private sigDist = $('#sigw-dist');
  private sigCount = $('#sigw-count');
  private lamps = [...document.querySelectorAll<HTMLElement>('#sigw .lamp')];
  private lastSig = '';
  private lastSpeed = -1;
  private lastBl = false;
  private lastBr = false;
  private pausedBadge = $('#paused-badge');
  private manualBadge = $('#manual-badge');
  private speedBadge = $('#simspeed-badge');
  private lastIcon = '';
  private perc = $('#perc');
  private percMode = $('#perc-mode');
  private percSeeing = $('#perc-seeing');
  private percHidden = $('#perc-hidden');
  private lastPerc = '';

  /** "Seeing N · Hidden M" (v1.2 perception) */
  perception(p: FramePerception | null): void {
    const key = p && p.on ? `${p.mode}|${p.visible.size}|${p.occluded.size}` : '';
    if (key === this.lastPerc) return;
    this.lastPerc = key;
    this.perc.hidden = !key;
    if (!p || !key) return;
    const truth = p.mode === 'truth';
    this.perc.dataset.mode = truth ? 'truth' : 'cameras';
    txt(this.percMode, truth ? 'GROUND TRUTH' : 'CAMERAS');
    txt(this.percSeeing, String(p.visible.size));
    txt(this.percHidden, String(p.occluded.size));
    this.perc.classList.toggle('has-hidden', p.occluded.size > 0);
  }

  private weather(s: StateMsg): void {
    const w = s.weather;
    this.wx.hidden = !w;
    if (!w) return;
    this.wx.dataset.kind = w.phase;
    const lab = w.name === 'changing' ? `Changing · ${w.label}` : w.label;
    txt(this.wxLabel, lab);
    const here = w.mu_here ?? w.mu;
    txt(this.wxMu, here < w.mu - 0.05 ? `${here.toFixed(2)} (patch)` : w.mu.toFixed(2));
    txt(this.wxVis, w.vis >= 2000 ? 'far' : `${Math.round(w.vis)} m`);
    const b = w.brain;
    if (b) {
      txt(this.wxCue, b.cue);
      txt(this.wxBmu, `${b.mu.toFixed(2)} (counts on ${b.mu_safe.toFixed(2)})`);
      txt(this.wxBvis, b.vis >= 2000 ? 'far' : `${Math.round(b.vis)} m`);
      txt(this.wxVmax, b.v_vis >= 60 ? '—' : `${Math.round(mph(b.v_vis))} mph`);
      this.wx.classList.toggle('slippery', b.mu_safe < 0.6);
    }
  }

  update(s: StateMsg): void {
    this.weather(s);
    const e = s.ego;
    const lim = s.law?.speed_limit;
    if (Number.isFinite(lim as number) && (lim as number) > 0) {
      this.limitSign.hidden = false;
      txt(this.limit, String(Math.round((mph(lim) / 5)) * 5 || mph(lim)));
    } else this.limitSign.hidden = true;

    const manual = e?.mode === 'manual';
    this.ap.classList.toggle('manual', manual);
    txt(this.apText, manual ? 'MANUAL' : 'AUTOSTEER');
    this.manualBadge.hidden = !manual;
    this.pausedBadge.hidden = !s.paused;
    const sp = s.sim_speed ?? 1;
    this.speedBadge.hidden = sp === 1;
    txt(this.speedBadge, `${sp}× SIM`);
    const rules = s.law?.ruleset ? `Rules: ${s.law.ruleset}` : 'Rules: —';
    if (this.ruleset.textContent !== rules) {
      this.ruleset.textContent = rules;
      this.ruleset.title = `Active traffic-law ruleset\n${s.law?.ruleset ?? ''}`;
    }

    const r = s.route;
    if (r?.next && r.next.text) {
      this.maneuver.hidden = false;
      const icon = iconFor(r.next.text);
      if (icon !== this.lastIcon) {
        this.mIcon.innerHTML = icon;
        this.lastIcon = icon;
      }
      txt(this.mDist, dist(r.next.dist));
      txt(this.mText, r.next.text);
    } else this.maneuver.hidden = true;
    this.signal(s.ego_signal);
    const roam = !!r?.roam;
    this.destRoam.hidden = !roam || !r?.dest;
    if (r?.dest || roam) {
      this.dest.hidden = false;
      txt(this.destName, r?.dest || 'Free roam');
      const parts: string[] = [];
      if (Number.isFinite(r?.eta_s as number)) parts.push(eta(r!.eta_s));
      if (Number.isFinite(r?.remaining_m as number)) parts.push(dist(r!.remaining_m));
      txt(this.destEta, parts.length ? `· ${parts.join(' · ')}` : '');
    } else this.dest.hidden = true;
  }

  /** traffic-light widget for the signal controlling the ego's next movement (v1.1 `ego_signal`) */
  private signal(sig: EgoSignal | null | undefined): void {
    const raw = (sig?.color as string) === 'FY' ? 'Y' : sig?.color;
    const c = raw === 'R' || raw === 'Y' || raw === 'G' ? raw : null;
    if (!sig || !c) {
      if (!this.sigw.hidden) this.sigw.hidden = true;
      this.lastSig = '';
      return;
    }
    const move = sig.movement === 'left' || sig.movement === 'right' ? sig.movement : 'straight';
    const arrow = !!sig.arrow;
    const d = Number.isFinite(sig.dist as number) ? (sig.dist as number) : null;
    const tl = Number.isFinite(sig.time_left as number) ? Math.max(0, sig.time_left as number) : null;
    const key = `${c}|${arrow}|${move}|${d === null ? '' : dist(d)}|${tl === null ? '' : Math.ceil(tl)}`;
    if (key === this.lastSig) return;
    this.lastSig = key;
    this.sigw.hidden = false;
    this.sigw.dataset.color = c;
    this.sigw.dataset.arrow = arrow ? (move === 'right' ? 'right' : 'left') : '';
    for (const l of this.lamps) l.classList.toggle('on', l.dataset.c === c);
    const name = c === 'G' ? 'GREEN' : c === 'Y' ? 'YELLOW' : 'RED';
    txt(this.sigColor, arrow ? `${name} ARROW` : name);
    txt(this.sigMove, move === 'left' ? '↰ left turn' : move === 'right' ? '↱ right turn' : '↑ straight');
    txt(this.sigDist, d === null ? '' : d < 3 ? 'at the line' : `in ${dist(d)}`);
    this.sigCount.hidden = tl === null;
    if (tl !== null) txt(this.sigCount, `${Math.ceil(tl)} s`);
    // urgency: red/yellow and close
    this.sigw.classList.toggle('urgent', c !== 'G' && d !== null && d < 45);
  }

  /** called every animation frame so blinkers flash smoothly */
  tick(s: StateMsg | null, nowMs: number, speed: number | null): void {
    if (s) {
      const v = mph(speed ?? s.ego?.v);
      if (v !== this.lastSpeed) {
        this.lastSpeed = v;
        txt(this.speed, String(v));
      }
    }
    const b = blinkerOf(s?.ego);
    const on = nowMs % 750 < 420;
    const l = b === 'left' && on;
    const r = b === 'right' && on;
    if (l !== this.lastBl) this.blinkL.classList.toggle('on', (this.lastBl = l));
    if (r !== this.lastBr) this.blinkR.classList.toggle('on', (this.lastBr = r));
  }
}
