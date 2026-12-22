"""Two sessions on the same cached city share the watchers' indexes, and both watchers really run."""
import pytest

from eval.audit import Auditor
from eval.overseer import Overseer
from sim.maps import osm
from harness.session import Session


@pytest.mark.skipif("plano_preston" not in osm.available(), reason="no extract on disk")
def test_watchers_run_on_a_cached_map():
    prev = None
    for seed in (1, 2):
        s = Session(map_name="osm:plano_preston", stress="normal", seed=seed)
        assert s.world.map.cache_tag
        a, o = Auditor(s), Overseer(s, log=False, emit=False)
        for _ in range(20):
            s.step()
            a.step()
            o.step()
        assert a.ticks == 20
        assert a.lanes.lanes[0] is next(iter(s.world.map.lanes.values()))
        if prev:
            assert a.lanes.P is prev[0].lanes.P and o.fw is prev[1].fw and o.decks is prev[1].decks
        prev = (a, o)
