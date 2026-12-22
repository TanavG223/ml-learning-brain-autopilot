"""Replay one seeded episode headless and print what the planner was thinking in a time window.

    uv run python -m eval.trace city extreme 2012 79 84
"""
from __future__ import annotations

import sys

from harness.session import Session


def main(argv=None):
    a = argv or sys.argv[1:]
    mp, stress, seed, t0, t1 = a[0], a[1], int(a[2]), float(a[3]), float(a[4])
    every = int(a[5]) if len(a) > 5 else 4
    s = Session(mp, stress, seed)
    w = s.world
    while w.t < t1:
        s.step()
        if w.t >= t0 and w.tick % every == 0:
            e = w.ego
            nxt = w.map.lanes[e.route[0]] if e.route else None
            col = w.signal_color(nxt) if nxt is not None and nxt.signal else "-"
            near = sorted(((o.x - e.x) ** 2 + (o.y - e.y) ** 2, o.id, o) for o in w.objs if o is not e)[:3]
            nb = " ".join(f"{getattr(o, 'kind', 'ped')}#{o.id}@({o.x - e.x:.1f},{o.y - e.y:.1f})v{o.v:.1f}" for _, _i, o in near)
            print(f"t={w.t:.2f} v={e.v:.2f} a={e.a:.2f}/{e.a_cmd:.2f} {e.lane.id} s={e.s:.1f}/{e.lane.length:.0f} "
                  f"d={e.d:.2f} sig={col} | {s.plan['reason']} | {s.plan['chosen']} | {nb}")
        if w.t >= t0 - 5:
            for ev in w.events:
                print("   EVENT", ev)
        w.events = []


if __name__ == "__main__":
    main()
