import type { ConnStatus } from '../net';
import { $ } from './format';

/** Connection pill (top-right) and the empty state shown before the first map. */
export class StatusView {
  private conn = $('#conn');
  private connText = $('#conn-text');
  private empty = $('#empty');
  private emptyTitle = $('#empty-title');
  private emptySub = $('#empty-sub');
  private hasMap = false;

  constructor(url: string) {
    $('#empty-url').textContent = url;
  }

  update(status: ConnStatus, retryAt: number, hz: number, fps: number, frameAgeMs: number): void {
    let state: string = status;
    let text: string;
    if (status === 'open') {
      if (frameAgeMs > 1500 && this.hasMap) {
        state = 'stale';
        text = `Connected · no frames for ${(frameAgeMs / 1000).toFixed(0)} s`;
      } else {
        text = `Live · ${hz ? Math.round(hz) : '–'} Hz · ${Math.round(fps)} fps`;
      }
    } else if (status === 'connecting') {
      text = 'Connecting…';
    } else {
      const s = Math.max(0, Math.ceil((retryAt - Date.now()) / 1000));
      text = `Disconnected · retry in ${s}s`;
    }
    if (this.conn.dataset.state !== state) this.conn.dataset.state = state;
    if (this.connText.textContent !== text) this.connText.textContent = text;

    if (!this.hasMap) {
      this.emptyTitle.textContent = status === 'open' ? 'Connected · waiting for map…' : 'Waiting for simulator';
      this.emptySub.firstChild!.textContent = status === 'closed' ? 'Cannot reach ' : 'Connecting to ';
    }
  }

  mapReady(): void {
    this.hasMap = true;
    this.empty.hidden = true;
  }
}
