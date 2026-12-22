"""An off-lane actor (debris, a wrong-way car) is on one deck: it carries its level along and neither
jumps onto a bridge it passes under nor blocks traffic up there."""
import math
import types

from sim.agents import Actor
from sim.geometry import Polyline
from sim.world import World


def test_actor_keeps_its_deck_under_a_bridge():
    w = World("city", "off", 3)
    ground = types.SimpleNamespace(level=0, lvl_s0=0.0, lvl_s1=1e9, zk=1, z_at=lambda s: 0.0)
    bridge = types.SimpleNamespace(level=1, lvl_s0=0.0, lvl_s1=1e9, zk=1, z_at=lambda s: 6.0)
    calls = []

    def nearest(x, y, kinds=None):
        calls.append((x, y))
        return (bridge if 40.0 < x < 80.0 else ground), 5.0

    w.map.nearest_lane = nearest
    w._multilevel = w.elevated = True
    ac = Actor(w._id(), "car", Polyline([(0.0, 0.0), (200.0, 0.0)]), 0.0, 10.0)
    ac.update_pose()
    assert w.elev(ac) == 0 and w.deck_z(ac) == 0.0
    seen = []
    for s in range(0, 121, 4):  # drives along the ground road, under the bridge at x = 40..80
        ac.s = float(s)
        ac.update_pose()
        seen.append((w.elev(ac), w.z_of(ac)))
    assert all(lv == 0 and z == 0.0 for lv, z in seen)
    assert len(calls) < 20  # the map is asked now and then, not on every call
    # and something up on the bridge is on another level: they cannot meet
    up = types.SimpleNamespace(lane=bridge, s=5.0, x=60.0, y=0.0)
    ac.s = 60.0
    ac.update_pose()
    w.deck_z = lambda o, _f=w.deck_z: 6.0 if o is up else _f(o)
    assert w.levels_apart(ac, up)
    assert math.isfinite(w.z_of(ac))
