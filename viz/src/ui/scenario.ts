import type { Command, ScenarioDriver, ScenarioState } from '../types';
import { $ } from './format';

export const DRIVER_LABEL: Record<ScenarioDriver, string> = { planner: 'Planner (ours)', naive: 'Naive driver', oracle: 'Oracle (sees all)' };

function driverOf(d: unknown): ScenarioDriver {
  return d === 'naive' ? 'naive' : d === 'oracle' ? 'oracle' : 'planner';
}

/**
 * Scenario banner (v1.1 `state.scenario`): name, driver, status (running / AVOIDED / COLLISION) and note,
 * plus "Replay with other driver", "Replay" and "Exit".
 */
export class ScenarioBanner {
  private root = $('#scn');
  private name = $('#scn-name');
  private driver = $('#scn-driver');
  private status = $('#scn-status');
  private time = $('#scn-t');
  private note = $('#scn-note');
  private other = $<HTMLButtonElement>('#scn-other');
  private again = $<HTMLButtonElement>('#scn-again');
  private exit = $<HTMLButtonElement>('#scn-exit');
  private cur: ScenarioState | null = null;
  private last = '';

  constructor(
    private send: (c: Command) => boolean,
    private onExit: () => void,
  ) {
    this.other.addEventListener('click', () => {
      if (!this.cur) return;
      this.send({ cmd: 'scenario', id: this.cur.id, driver: driverOf(this.cur.driver) === 'naive' ? 'planner' : 'naive' });
    });
    this.again.addEventListener('click', () => {
      if (this.cur) this.send({ cmd: 'scenario', id: this.cur.id, driver: driverOf(this.cur.driver) });
    });
    this.exit.addEventListener('click', () => this.onExit());
  }

  /** the scenario currently running (for the controls' scenario menu) */
  get active(): ScenarioState | null {
    return this.cur;
  }

  update(sc: ScenarioState | null | undefined): void {
    if (!sc || !sc.id) {
      this.cur = null;
      if (!this.root.hidden) this.root.hidden = true;
      this.last = '';
      return;
    }
    this.cur = sc;
    const drv = driverOf(sc.driver);
    const st = sc.status === 'avoided' || sc.status === 'collision' ? sc.status : 'running';
    const t = Number.isFinite(sc.t as number) ? `${(sc.t as number).toFixed(1)} s` : '';
    const key = `${sc.id}|${sc.name}|${drv}|${st}|${sc.note ?? ''}|${t}`;
    if (key === this.last) return;
    this.last = key;
    this.root.hidden = false;
    this.root.dataset.status = st;
    this.root.dataset.driver = drv;
    this.name.textContent = sc.name || sc.id;
    this.driver.textContent = DRIVER_LABEL[drv];
    this.status.textContent = st === 'avoided' ? 'AVOIDED' : st === 'collision' ? 'COLLISION' : 'RUNNING';
    this.time.textContent = t;
    this.note.textContent = sc.note ?? '';
    this.note.hidden = !sc.note;
    const otherDrv: ScenarioDriver = drv === 'naive' ? 'planner' : 'naive';
    this.other.textContent = `Replay with ${otherDrv === 'naive' ? 'naive driver' : 'our planner'}`;
    this.other.classList.toggle('primary', st !== 'running');
  }
}
