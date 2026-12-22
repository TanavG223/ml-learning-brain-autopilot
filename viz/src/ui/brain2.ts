// Live "2nd brain" strip in the sidebar: what the vault just learned / stored, linking to the full graph.
type Item = { node_id: string; ts: number; reason: string; title: string; kind: string };
const COLORS: Record<string, string> = {
  crash: '#ff5a5a', variant: '#7986cb', lesson: '#3ddc84', belief: '#c792ea', concept: '#ffd166', thought: '#9aa4b6',
  cause: '#ff8a65', family: '#5aa8ff', real_crash: '#ffb020', model: '#4dd0e1', exam: '#26a69a', run: '#90a4ae',
  category: '#f06292', agent_kind: '#aed581', hub: '#e8ecf2',
};

export class Brain2Strip {
  private stats = document.getElementById('b2-stats')!;
  private list = document.getElementById('b2-recent') as HTMLUListElement;
  private lastTop = '';

  constructor() {
    this.poll();
    setInterval(() => this.poll(), 5000);
  }

  private async poll() {
    try {
      const [g, r] = await Promise.all([
        fetch('api/brain2/graph?limit=1').then((x) => x.json()),
        fetch('api/brain2/recent?n=6').then((x) => x.json()),
      ]);
      const by = g.stats.by_kind as Record<string, number>;
      const total = Object.values(by).reduce((a, b) => a + b, 0);
      this.stats.textContent = `${total} notes · ${by.crash ?? 0} crashes · ${by.thought ?? 0} thoughts · ${g.stats.superseded} beliefs overridden · ${g.stats.revisions} revisions`;
      const items = r.items as Item[];
      const top = items.map((i) => i.node_id + i.ts).join();
      if (top === this.lastTop) return;
      this.lastTop = top;
      this.list.replaceChildren(...items.map((it) => {
        const li = document.createElement('li');
        const a = document.createElement('a');
        a.href = `./brain.html?note=${encodeURIComponent(it.node_id)}`;
        a.target = '_blank';
        a.className = 'b2-item';
        a.style.setProperty('--c', COLORS[it.kind] ?? '#888');
        const b = document.createElement('b');
        b.textContent = it.title;
        const s = document.createElement('small');
        s.textContent = `${it.kind.replace('_', ' ')} · ${it.reason}`;
        a.append(b, s);
        li.append(a);
        return li;
      }));
    } catch {
      this.stats.textContent = '2nd brain offline';
    }
  }
}
