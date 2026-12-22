import type { Command, ServerMsg } from './types';

export type ConnStatus = 'connecting' | 'open' | 'closed';

export function defaultWsUrl(): string {
  const override = new URLSearchParams(location.search).get('ws');
  if (override) return override;
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${location.host}/ws`;
}

/** WebSocket to the sim with exponential-backoff auto-reconnect. */
export class SimSocket {
  readonly url: string;
  status: ConnStatus = 'connecting';
  /** epoch ms of the next reconnect attempt while closed */
  retryAt = 0;
  onMessage: (msg: ServerMsg) => void = () => {};
  onStatus: (s: ConnStatus) => void = () => {};

  private ws: WebSocket | null = null;
  private attempts = 0;
  private timer: number | undefined;

  constructor(url = defaultWsUrl()) {
    this.url = url;
  }

  connect(): void {
    window.clearTimeout(this.timer);
    this.setStatus('connecting');
    let ws: WebSocket;
    try {
      ws = new WebSocket(this.url);
    } catch {
      this.scheduleReconnect();
      return;
    }
    this.ws = ws;
    ws.onopen = () => {
      this.attempts = 0;
      this.setStatus('open');
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data !== 'string') return;
      let msg: ServerMsg;
      try {
        msg = JSON.parse(ev.data) as ServerMsg;
      } catch {
        return;
      }
      if (msg && typeof msg === 'object' && 'type' in msg) this.onMessage(msg);
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      this.scheduleReconnect();
    };
    ws.onerror = () => {
      // onclose follows; nothing to do here
    };
  }

  send(cmd: Command): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(cmd));
    return true;
  }

  private scheduleReconnect(): void {
    const delay = Math.min(5000, 400 * 2 ** this.attempts);
    this.attempts++;
    this.retryAt = Date.now() + delay;
    this.setStatus('closed');
    this.timer = window.setTimeout(() => this.connect(), delay);
  }

  private setStatus(s: ConnStatus): void {
    this.status = s;
    this.onStatus(s);
  }
}
