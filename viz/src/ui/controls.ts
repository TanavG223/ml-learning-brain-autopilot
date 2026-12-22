import type { Command, HelloMsg, MapData, Profile, ScenarioDef, ScenarioDriver, StateMsg } from '../types';
import { $, el, txt } from './format';

export interface ControlHooks {
  cycleCamera(): void;
  setShowCandidates(on: boolean): void;
  setShowPredictions(on: boolean): void;
  setShowStrip(on: boolean): void;
  setShowFov(on: boolean): void;
}

/** "osm:sf_downtown" -> "SF Downtown" */
const REAL_NAMES: Record<string, string> = {
  'real:us101': 'US-101 Los Angeles — real recorded rush hour',
  'real:i80': 'I-80 Emeryville — real recorded traffic',
};
export function prettyMap(v: string): string {
  if (REAL_NAMES[v]) return REAL_NAMES[v];
  if (v === 'osm:random') return 'Endless random worlds';
  const raw = v.startsWith('osm:') ? v.slice(4) : v.startsWith('real:') ? v.slice(5) : v;
  return raw
    .split(/[_\s-]+/)
    .filter(Boolean)
    .map((w) => (w.length <= 3 && !/^(the|of|and)$/.test(w) ? w.toUpperCase() : w[0].toUpperCase() + w.slice(1)))
    .join(' ');
}

type Send = (c: Command) => boolean;

const THROTTLE_HZ = 10;

/** Bottom control bar + keyboard shortcuts. Server state is the source of truth for toggles. */
export class Controls {
  private mapSel = $<HTMLSelectElement>('#c-map');
  private stressSel = $<HTMLSelectElement>('#c-stress');
  private lawSel = $<HTMLSelectElement>('#c-law');
  private wxSel = $<HTMLSelectElement>('#c-weather');
  private wxPendingUntil = 0;
  private lawPendingUntil = 0;
  private seed = $<HTMLInputElement>('#c-seed');
  private destSel = $<HTMLSelectElement>('#c-dest');
  private exitTake = $<HTMLButtonElement>('#c-exit-take');
  private exitSkip = $<HTMLButtonElement>('#c-exit-skip');
  private laneL = $<HTMLButtonElement>('#c-lane-l');
  private laneR = $<HTMLButtonElement>('#c-lane-r');
  private profile = $('#c-profile');
  private offset = $<HTMLInputElement>('#c-offset');
  private offsetV = $<HTMLOutputElement>('#c-offset-v');
  private takeover = $<HTMLButtonElement>('#c-takeover');
  private thrUp = $<HTMLButtonElement>('#c-thr-up');
  private thrDn = $<HTMLButtonElement>('#c-thr-dn');
  private pause = $<HTMLButtonElement>('#c-pause');
  private step = $<HTMLButtonElement>('#c-step');
  private speed = $('#c-speed');
  private tour = $<HTMLButtonElement>('#c-tour');
  private scnGrp = $('#c-scn-grp');
  private scnSel = $<HTMLSelectElement>('#c-scn');
  private driverSeg = $('#c-driver');
  private scnRun = $<HTMLButtonElement>('#c-scn-run');
  private percGrp = $('#c-perc-grp');
  private perc = $('#c-perc');
  private stripChk = $<HTMLInputElement>('#c-show-strip');
  private percPendingUntil = 0;
  private driver: ScenarioDriver = 'planner';
  private scenarios: ScenarioDef[] = [];
  private profilePendingUntil = 0;
  private offsetPendingUntil = 0;
  private offsetDragging = false;
  private tourPendingUntil = 0;
  private tourOn = false;
  private lastScnKey = '';

  private state: StateMsg | null = null;
  private map: MapData | null = null;
  private manual = false;
  private manualPendingUntil = 0;
  private throttle = 0;
  private throttleTimer: number | undefined;
  private offsetTimer: number | undefined;
  private held = new Set<string>();

  constructor(
    private send: Send,
    private hooks: ControlHooks,
  ) {
    // buttons never steal keyboard focus (so Space/arrows keep working)
    document.addEventListener('mousedown', (e) => {
      if ((e.target as HTMLElement).closest('button')) e.preventDefault();
    });

    $('#c-reset').addEventListener('click', (e) => this.doReset(e.currentTarget as HTMLElement));
    this.destSel.addEventListener('change', () => this.cmd({ cmd: 'set_destination', id: this.destSel.value || null }));
    this.wxSel.addEventListener('change', () => {
      this.wxPendingUntil = performance.now() + 1500;
      this.cmd({ cmd: 'weather', value: this.wxSel.value });
    });
    this.lawSel.addEventListener('change', () => {
      this.lawPendingUntil = performance.now() + 1500;
      this.cmd({ cmd: 'state', value: this.lawSel.value || null });
    });
    this.exitTake.addEventListener('click', () => this.cmd({ cmd: 'exit', action: 'take' }, this.exitTake));
    this.exitSkip.addEventListener('click', () => this.cmd({ cmd: 'exit', action: 'skip' }, this.exitSkip));
    this.laneL.addEventListener('click', () => this.cmd({ cmd: 'lane_change', dir: 'left' }, this.laneL));
    this.laneR.addEventListener('click', () => this.cmd({ cmd: 'lane_change', dir: 'right' }, this.laneR));

    this.profile.addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-v]');
      if (!b) return;
      const v = b.dataset.v as Profile;
      if (this.cmd({ cmd: 'profile', value: v })) {
        this.setSeg(this.profile, v);
        this.profilePendingUntil = performance.now() + 800;
      }
    });

    this.offset.addEventListener('pointerdown', () => (this.offsetDragging = true));
    window.addEventListener('pointerup', () => (this.offsetDragging = false));
    this.offset.addEventListener('input', () => {
      this.showOffset();
      window.clearTimeout(this.offsetTimer);
      this.offsetTimer = window.setTimeout(() => this.sendOffset(), 180);
    });
    this.offset.addEventListener('change', () => {
      window.clearTimeout(this.offsetTimer);
      this.sendOffset();
    });
    this.offset.addEventListener('dblclick', () => {
      this.offset.value = '0';
      this.showOffset();
      this.sendOffset();
    });

    this.takeover.addEventListener('click', () => this.toggleTakeover());
    this.tour.addEventListener('click', () => {
      const on = !this.tourOn;
      if (this.cmd({ cmd: 'tour', on }, this.tour)) {
        this.tourOn = on;
        this.tourPendingUntil = performance.now() + 800;
        this.tour.classList.toggle('on', on);
      }
    });
    this.scnSel.addEventListener('change', () => {
      this.scnRun.disabled = !this.scnSel.value;
      const d = this.scenarios.find((x) => x.id === this.scnSel.value);
      this.scnSel.title = d ? scnTip(d) : 'Scenario';
    });
    this.driverSeg.addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-v]');
      if (!b) return;
      this.driver = b.dataset.v === 'naive' ? 'naive' : b.dataset.v === 'oracle' ? 'oracle' : 'planner';
      this.setSeg(this.driverSeg, this.driver);
    });
    this.scnRun.addEventListener('click', () => this.runScenario(this.scnSel.value, this.driver));
    for (const [btn, v] of [
      [this.thrUp, 1],
      [this.thrDn, -1],
    ] as const) {
      const key = btn.id;
      btn.addEventListener('pointerdown', (e) => {
        btn.setPointerCapture(e.pointerId);
        this.holdThrottle(key, v);
      });
      const up = () => this.releaseThrottle(key);
      btn.addEventListener('pointerup', up);
      btn.addEventListener('pointercancel', up);
      btn.addEventListener('lostpointercapture', up);
    }

    this.pause.addEventListener('click', () => this.togglePause());
    this.step.addEventListener('click', () => this.cmd({ cmd: 'step' }, this.step));
    this.speed.addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-v]');
      if (!b) return;
      if (this.cmd({ cmd: 'sim_speed', value: Number(b.dataset.v) })) this.setSeg(this.speed, b.dataset.v!);
    });

    $<HTMLInputElement>('#c-show-cands').addEventListener('change', (e) => hooks.setShowCandidates((e.target as HTMLInputElement).checked));
    $<HTMLInputElement>('#c-show-preds').addEventListener('change', (e) => hooks.setShowPredictions((e.target as HTMLInputElement).checked));
    this.stripChk.addEventListener('change', () => hooks.setShowStrip(this.stripChk.checked));
    $<HTMLInputElement>('#c-show-fov').addEventListener('change', (e) => hooks.setShowFov((e.target as HTMLInputElement).checked));
    this.perc.addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-v]');
      if (!b) return;
      const v = b.dataset.v === 'truth' ? 'truth' : 'cameras';
      if (this.cmd({ cmd: 'perception', value: v }, b)) {
        this.setSeg(this.perc, v);
        this.percPendingUntil = performance.now() + 800;
      }
    });

    window.addEventListener('keydown', (e) => this.keydown(e));
    window.addEventListener('keyup', (e) => this.keyup(e));
    window.addEventListener('blur', () => {
      for (const k of [...this.held]) this.releaseThrottle(k);
    });
    this.refreshEnabled();
  }

  setHello(h: HelloMsg): void {
    const opt = (v: string, label: string, title = '') => Object.assign(el('option', undefined, label), { value: v, title });
    const fill = (sel: HTMLSelectElement, values: string[], label: (v: string) => string) => {
      if (!values?.length) return;
      const cur = sel.value;
      sel.replaceChildren(...values.map((v) => opt(v, label(v))));
      if (values.includes(cur)) sel.value = cur;
    };
    // maps: built-in ones first, then real-city (OSM) maps in their own group
    if (h.maps?.length) {
      const cur = this.mapSel.value;
      const synth = h.maps.filter((m) => !m.startsWith('osm:') && !m.startsWith('real:'));
      const real = h.maps.filter((m) => m.startsWith('real:'));
      // the whole-city real map first
      const osm = h.maps.filter((m) => m.startsWith('osm:') && m !== 'osm:random').sort((a, b) => (b.includes('charlotte') ? 1 : 0) - (a.includes('charlotte') ? 1 : 0));
      const kids: HTMLElement[] = synth.map((v) => opt(v, prettyMap(v)));
      if (h.maps.includes('osm:random')) kids.unshift(opt('osm:random', prettyMap('osm:random')));
      if (real.length) {
        const g = Object.assign(document.createElement('optgroup'), { label: 'Real roads + real recorded traffic' });
        g.append(...real.map((v) => opt(v, prettyMap(v), v)));
        kids.push(g);
      }
      if (osm.length) {
        const g = Object.assign(document.createElement('optgroup'), { label: 'Real cities' });
        g.append(...osm.map((v) => opt(v, prettyMap(v), v)));
        kids.push(g);
      }
      this.mapSel.replaceChildren(...kids);
      if (h.maps.includes(cur)) this.mapSel.value = cur;
    }
    fill(this.stressSel, h.stress_levels, (v) => `Stress: ${v.replace(/_/g, ' ')}`);
    if (h.live?.stress && h.stress_levels.includes(h.live.stress)) this.stressSel.value = h.live.stress;
    if (h.live?.map && h.maps.includes(h.live.map)) this.mapSel.value = h.live.map;
    if (h.states?.length) {
      const cur = this.lawSel.value;
      this.lawSel.replaceChildren(opt('', 'Laws: US generic'), ...h.states.map((v) => opt(v, `Laws: ${v}`)));
      this.lawSel.value = h.states.includes(cur) ? cur : '';
    }
    this.scenarios = Array.isArray(h.scenarios) ? h.scenarios.filter((x) => x && x.id) : [];
    this.scnGrp.hidden = this.scenarios.length === 0;
    const cur = this.scnSel.value;
    // scenario menu grouped by road (v1.2 `road`, else the map), description as tooltip
    const groups = new Map<string, ScenarioDef[]>();
    for (const d of this.scenarios) {
      const road = String(d.road || d.map || 'other');
      if (!groups.has(road)) groups.set(road, []);
      groups.get(road)!.push(d);
    }
    const kids: HTMLElement[] = [opt('', 'Scenarios…')];
    for (const [road, list] of groups) {
      const items = list.map((d) => opt(d.id, d.name, scnTip(d)));
      if (groups.size > 1) {
        const g = Object.assign(document.createElement('optgroup'), { label: road[0].toUpperCase() + road.slice(1) });
        g.append(...items);
        kids.push(g);
      } else kids.push(...items);
    }
    this.scnSel.replaceChildren(...kids);
    if (this.scenarios.some((d) => d.id === cur)) this.scnSel.value = cur;
    this.scnRun.disabled = !this.scnSel.value;
    // drivers: show the oracle only if the server offers it
    const drivers = Array.isArray(h.drivers) ? h.drivers : ['planner', 'naive'];
    for (const b of this.driverSeg.querySelectorAll<HTMLButtonElement>('button[data-v]')) b.hidden = !drivers.includes(b.dataset.v!);
    // perception toggle only when the server supports both modes
    const perc = Array.isArray(h.perception) ? h.perception : [];
    this.percGrp.hidden = !(perc.includes('cameras') && perc.includes('truth'));
  }

  /** start a scripted scenario with the given driver */
  runScenario(id: string, driver: ScenarioDriver): void {
    if (!id) return;
    this.driver = driver;
    this.setSeg(this.driverSeg, driver);
    this.cmd({ cmd: 'scenario', id, driver }, this.scnRun);
  }

  /** reset to the map / stress / seed currently selected in the control bar */
  resetCurrent(): void {
    this.doReset(this.mapSel);
  }

  setMap(map: MapData): void {
    this.map = map;
    if ([...this.mapSel.options].some((o) => o.value === map.name)) this.mapSel.value = map.name;
    const opts = [Object.assign(el('option', undefined, 'No destination'), { value: '' })];
    for (const d of map.destinations ?? []) opts.push(Object.assign(el('option', undefined, d.name), { value: d.id }));
    this.destSel.replaceChildren(...opts);
    this.refreshEnabled();
  }

  sync(s: StateMsg): void {
    this.state = s;
    if (s.weather && performance.now() > this.wxPendingUntil && document.activeElement !== this.wxSel) {
      if (this.wxSel.value !== s.weather.name) this.wxSel.value = s.weather.name;
    }
    if (s.law && performance.now() > this.lawPendingUntil && document.activeElement !== this.lawSel) {
      const code = s.law.state ?? '';
      if (this.lawSel.value !== code && [...this.lawSel.options].some((o) => o.value === code)) this.lawSel.value = code;
    }
    const manual = s.ego?.mode === 'manual';
    if (performance.now() > this.manualPendingUntil) this.manual = manual;
    if (!this.manual && this.held.size) for (const k of [...this.held]) this.releaseThrottle(k, false);
    this.takeover.classList.toggle('on', this.manual);
    txt(this.takeover, this.manual ? 'Engage auto · T' : 'Take over · T');
    txt(this.pause, s.paused ? 'Resume' : 'Pause');
    this.pause.classList.toggle('on', !!s.paused);
    this.setSeg(this.speed, String(s.sim_speed ?? 1));
    // v1.1 echoes: profile, speed offset, tour
    const now = performance.now();
    if ((s.profile === 'chill' || s.profile === 'normal' || s.profile === 'hurry' || s.profile === 'madmax') && now > this.profilePendingUntil) this.setSeg(this.profile, s.profile);
    if (Number.isFinite(s.speed_offset as number) && now > this.offsetPendingUntil && !this.offsetDragging && document.activeElement !== this.offset) {
      const pct = String(Math.round((s.speed_offset as number) * 100));
      if (this.offset.value !== pct) {
        this.offset.value = pct;
        this.showOffset();
      }
    }
    const pm = s.perception?.mode;
    if ((pm === 'cameras' || pm === 'truth') && now > this.percPendingUntil) this.setSeg(this.perc, pm);
    if (typeof s.tour === 'boolean' && now > this.tourPendingUntil) {
      this.tourOn = s.tour;
      this.tour.classList.toggle('on', s.tour);
    }
    const scnKey = s.scenario?.id ? `${s.scenario.id}|${s.scenario.driver}` : '';
    if (scnKey !== this.lastScnKey) {
      this.lastScnKey = scnKey;
      if (s.scenario) {
        this.driver = s.scenario.driver === 'naive' ? 'naive' : s.scenario.driver === 'oracle' ? 'oracle' : 'planner';
        this.setSeg(this.driverSeg, this.driver);
      }
    }
    if (s.scenario?.id && document.activeElement !== this.scnSel && this.scnSel.value !== s.scenario.id && this.scenarios.some((d) => d.id === s.scenario!.id)) {
      this.scnSel.value = s.scenario.id;
      this.scnRun.disabled = false;
    }
    // destination select follows the server unless the user is interacting with it
    if (document.activeElement !== this.destSel && this.map) {
      const id = s.route?.dest ? (this.map.destinations.find((d) => d.name === s.route!.dest)?.id ?? '') : '';
      if (this.destSel.value !== id && [...this.destSel.options].some((o) => o.value === id)) this.destSel.value = id;
    }
    this.refreshEnabled();
  }

  /** select a destination programmatically (minimap click) */
  pickDestination(id: string): void {
    this.destSel.value = id;
    this.cmd({ cmd: 'set_destination', id });
  }

  private refreshEnabled(): void {
    const live = !!this.state;
    const hwy = this.map?.name === 'highway' || this.map?.name === 'metro';
    this.exitTake.disabled = !live || !hwy;
    this.exitSkip.disabled = !live || !hwy;
    this.exitTake.title = hwy ? 'Take the next exit' : 'Exits are only available on the highway and metro maps';
    this.step.disabled = !this.state?.paused;
    this.thrUp.disabled = !this.manual;
    this.thrDn.disabled = !this.manual;
    for (const b of [this.laneL, this.laneR, this.takeover, this.pause, this.tour]) b.disabled = !live;
  }

  private cmd(c: Command, btn?: HTMLElement): boolean {
    const ok = this.send(c);
    if (btn) {
      btn.classList.add('flash');
      window.setTimeout(() => btn.classList.remove('flash'), 160);
    }
    return ok;
  }

  private doReset(btn: HTMLElement): void {
    const raw = this.seed.value.trim();
    const seed = raw === '' ? null : Math.max(0, Math.floor(Number(raw)));
    this.cmd({ cmd: 'reset', map: this.mapSel.value, stress: this.stressSel.value, seed: Number.isFinite(seed as number) ? seed : null, weather: this.wxSel.value }, btn);
  }

  private showOffset(): void {
    const v = Number(this.offset.value);
    this.offsetV.textContent = `${v >= 0 ? '+' : ''}${v}%`;
  }

  private sendOffset(): void {
    this.offsetPendingUntil = performance.now() + 800;
    this.cmd({ cmd: 'speed_offset', value: Number(this.offset.value) / 100 });
  }

  private toggleTakeover(): void {
    const on = !this.manual;
    if (this.cmd({ cmd: 'takeover', on }, this.takeover)) {
      this.manual = on;
      this.manualPendingUntil = performance.now() + 600;
      if (!on) for (const k of [...this.held]) this.releaseThrottle(k, false);
      this.refreshEnabled();
    }
  }

  private togglePause(): void {
    this.cmd({ cmd: 'pause', on: !this.state?.paused }, this.pause);
  }

  private holdThrottle(key: string, v: number): void {
    if (!this.manual) return;
    this.held.add(key);
    this.throttle = v;
    (key === 'c-thr-up' || key === 'ArrowUp' ? this.thrUp : this.thrDn).classList.add('on');
    this.send({ cmd: 'manual', throttle: v });
    if (this.throttleTimer === undefined) {
      this.throttleTimer = window.setInterval(() => {
        if (this.held.size) this.send({ cmd: 'manual', throttle: this.throttle });
      }, 1000 / THROTTLE_HZ);
    }
  }

  private releaseThrottle(key: string, sendZero = true): void {
    if (!this.held.delete(key)) return;
    (key === 'c-thr-up' || key === 'ArrowUp' ? this.thrUp : this.thrDn).classList.remove('on');
    if (this.held.size) return;
    window.clearInterval(this.throttleTimer);
    this.throttleTimer = undefined;
    this.throttle = 0;
    if (sendZero && this.manual) this.send({ cmd: 'manual', throttle: 0 });
  }

  private keydown(e: KeyboardEvent): void {
    const t = e.target as HTMLElement;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    let handled = true;
    switch (e.key) {
      case 'ArrowLeft':
        if (!e.repeat) this.cmd({ cmd: 'lane_change', dir: 'left' }, this.laneL);
        break;
      case 'ArrowRight':
        if (!e.repeat) this.cmd({ cmd: 'lane_change', dir: 'right' }, this.laneR);
        break;
      case 'ArrowUp':
        if (!e.repeat) this.holdThrottle('ArrowUp', 1);
        break;
      case 'ArrowDown':
        if (!e.repeat) this.holdThrottle('ArrowDown', -1);
        break;
      case 't':
      case 'T':
        if (!e.repeat) this.toggleTakeover();
        break;
      case ' ':
        if (!e.repeat) this.togglePause();
        break;
      case '.':
      case '>':
        this.cmd({ cmd: 'step' }, this.step);
        break;
      case 'c':
      case 'C':
        if (!e.repeat) this.hooks.cycleCamera();
        break;
      case 'v':
      case 'V':
        if (!e.repeat) {
          this.stripChk.checked = !this.stripChk.checked;
          this.hooks.setShowStrip(this.stripChk.checked);
        }
        break;
      default:
        handled = false;
    }
    if (handled) e.preventDefault();
  }

  private keyup(e: KeyboardEvent): void {
    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') this.releaseThrottle(e.key);
  }

  private setSeg(root: HTMLElement, v: string): void {
    if (root.dataset.cur === v) return;
    root.dataset.cur = v;
    for (const b of root.querySelectorAll<HTMLButtonElement>('button[data-v]')) b.classList.toggle('on', b.dataset.v === v);
  }
}

function scnTip(d: ScenarioDef): string {
  const desc = d.desc || d.description || '';
  return [desc, d.nhtsa ? `NHTSA pre-crash: ${d.nhtsa}` : '', d.map ? `map: ${d.map}` : ''].filter(Boolean).join('\n');
}
