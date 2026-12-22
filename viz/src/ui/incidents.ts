import type { Command } from '../types';

interface Incident {
  episode: string;
  t: number;
  kind: string;
  category: string;
  other_kind: string;
  other_v: number | null;
  gap_m: number | null;
  reason: string | null;
  job: unknown;
}

const CAT: Record<string, [string, string]> = {
  b: ['bad', 'brain at fault'],
  a: ['bad', 'sim bug'],
  c: ['ok', 'unavoidable'],
  d: ['ok', 'other'],
  near_miss: ['ok', 'near miss'],
};

const esc = (s: string): string => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);

/** Incidents found by the headless torture test; ▶ jumps the live view to a few seconds before one. */
export class IncidentList {
  private ul = document.querySelector<HTMLUListElement>('#incidents')!;
  private run = document.querySelector<HTMLElement>('#inc-run')!;
  private items: Incident[] = [];

  constructor(private send: (c: Command) => void) {
    document.querySelector('#inc-refresh')?.addEventListener('click', () => void this.load());
    this.ul.addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLElement>('[data-i]');
      if (!b) return;
      const it = this.items[Number(b.dataset.i)];
      if (it) this.send({ cmd: 'replay', job: it.job, t: it.t, lead: 6, speed: 0.5 });
    });
    void this.load();
    setInterval(() => void this.load(), 60_000);
  }

  async load(): Promise<void> {
    try {
      const r = await fetch('/api/incidents?limit=40');
      const d = (await r.json()) as { run: string | null; items: Incident[] };
      this.items = d.items ?? [];
      this.run.textContent = d.run ? `(${d.run.replace('torture_', '')})` : '';
      this.ul.innerHTML = this.items.length
        ? this.items
            .map((it, i) => {
              const [cls, label] = CAT[it.category] ?? ['ok', it.category];
              const what = `${it.kind === 'near_miss' ? 'near miss' : 'crash'} with ${esc(it.other_kind || '?')}`;
              const where = esc(String(it.episode || '').replace(/:\d+$/, ''));
              return `<li class="${cls}" title="${esc(it.reason || '')}"><i class="dot"></i><span>${what}</span>` +
                `<span class="det">${label} · ${where} · t=${Number(it.t).toFixed(1)}s</span>` +
                `<button class="mini" data-i="${i}" title="watch it in slow motion">▶</button></li>`;
            })
            .join('')
        : '<li class="muted">No torture-test results yet</li>';
    } catch {
      this.ul.innerHTML = '<li class="muted">Incident list unavailable</li>';
    }
  }
}
