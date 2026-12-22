"""Trace one scenario run tick by tick: uv run python -m eval.scenario_trace <id> <seed> [driver] [every]"""
import json
import random
import sys

from sim.scenarios import body_gap, sample_params
from harness.session import Session

sid, seed = sys.argv[1], int(sys.argv[2])
driver = sys.argv[3] if len(sys.argv) > 3 else "planner"
every = int(sys.argv[4]) if len(sys.argv) > 4 else 4
p = sample_params(sid, random.Random(seed * 7919 + sum(map(ord, sid))))
s = Session(scenario=sid, driver=driver, seed=seed, params=p)
print(json.dumps({k: round(v, 2) for k, v in p.items()}))
w = s.world
i = 0
while s.scenario.status == "running" and w.t < 45:
    s.step()
    i += 1
    if i % every == 0 or s.scenario.status != "running":
        e = w.ego
        th = " ".join(f"#{o.id}({o.x - e.x:+.1f},{o.y - e.y:+.1f} v{o.v:.1f} gap{body_gap(e, o):.1f})"
                      for o in s.scenario.threats if not getattr(o, 'dead', False))
        pl = s.plan or {}
        print(f"t={w.t:5.2f} {e.lane.id:14s} s={e.s:6.1f} d={e.d:+.2f} v={e.v:5.2f} a={e.a:+.2f} cmd={e.a_cmd:+.2f} | {th} | {pl.get('reason', '')[:110]}")
print(s.scenario.summary())
