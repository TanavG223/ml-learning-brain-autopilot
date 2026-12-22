"""Random worlds: every seed gives a drivable map of its own, the same seed gives the same map, and the exam
worlds are never handed out by the live simulation."""
import random

import numpy as np
import pytest

from sim.maps import worldgen as wg


def _shape(seed):
    w = wg.draw(seed)
    return w


def test_same_seed_same_world():
    a, b = wg.spec(77), wg.spec(77)
    assert a == b
    assert wg.conditions(77) == wg.conditions(77)
    assert wg.env(77) == wg.env(77)


def test_worlds_differ():
    sp = [wg.spec(s) for s in range(5000, 5120)]
    assert len({s["biome"] for s in sp}) >= 9
    assert len({s["layout"] for s in sp}) >= 6
    con = [wg.conditions(s) for s in range(5000, 5120)]
    assert len({c["weather"] for c in con}) >= 5 and len({c["stress"] for c in con}) >= 5


@pytest.mark.parametrize("seed", range(5200, 5212))
def test_every_seed_draws(seed):
    assert wg.draw(seed) is not None


@pytest.mark.parametrize("seed", [5301, 5302, 5303])
def test_world_is_drivable(seed):
    from harness.session import Session
    s = Session(f"osm:world_{seed}", "normal", seed=seed, weather=wg.conditions(seed)["weather"])
    s.tour = True
    m = s.world.map
    assert len(m.destinations) >= 2
    for ln in m.lanes.values():
        for sid in ln.successors:
            q = m.lanes[sid].poly.pts[0]
            e = ln.poly.pts[-1]
            assert np.hypot(q[0] - e[0], q[1] - e[1]) < 1.5, (ln.id, sid)
    x0, y0 = s.world.ego.x, s.world.ego.y
    for _ in range(20 * 25):
        s.step()
    assert not s.world.ego_collisions
    assert np.hypot(s.world.ego.x - x0, s.world.ego.y - y0) > 5.0


def test_the_brain_is_not_told_what_kind_of_world_it_is():
    from harness.session import Session
    from sim.bus import hello
    s = Session("osm:world_5301", "off", seed=1)
    assert s.world.map.render.get("env")
    msg = hello(s.world)
    assert set(msg["map"]) == {"name", "cache_tag", "bounds", "lanes", "crosswalks", "destinations"}


def test_live_worlds_never_come_from_the_exam():
    from server.app import Worlds
    w = Worlds()
    w.rng = random.Random(3)
    assert all(1_000_000 <= w._draw() < wg.HOLDOUT for _ in range(2000))
