export const MPS_TO_MPH = 2.236936;

export function mph(v: number | null | undefined): number {
  return Number.isFinite(v as number) ? Math.round(Math.abs(v as number) * MPS_TO_MPH) : 0;
}

/** US-style distance: feet under ~0.1 mi, else miles */
export function dist(m: number | null | undefined): string {
  if (!Number.isFinite(m as number)) return '—';
  const v = Math.max(0, m as number);
  const mi = v / 1609.344;
  if (mi < 0.1) {
    const ft = v * 3.28084;
    return `${ft < 100 ? Math.round(ft / 10) * 10 : Math.round(ft / 50) * 50} ft`;
  }
  return `${mi < 10 ? mi.toFixed(1) : Math.round(mi)} mi`;
}

export function eta(s: number | null | undefined): string {
  if (!Number.isFinite(s as number)) return '—';
  const v = s as number;
  if (v < 60) return '<1 min';
  const m = Math.round(v / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

export function clock(t: number): string {
  if (!Number.isFinite(t)) return '';
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
}

export function esc(s: unknown): string {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
}

export function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

export function $<T extends HTMLElement = HTMLElement>(sel: string, root: ParentNode = document): T {
  const e = root.querySelector<T>(sel);
  if (!e) throw new Error(`missing element ${sel}`);
  return e;
}

/** set text only when it changed (a same-value textContent write still replaces the text node and dirties layout) */
export function txt(e: HTMLElement, v: string): void {
  if (e.textContent !== v) e.textContent = v;
}
