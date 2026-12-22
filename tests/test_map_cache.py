"""A map read back from the cache must be the map the builder makes, for any seed."""
import pickle

import numpy as np
import pytest

from sim.maps import osm


def _same(a, b, path="m", depth=0):
    if isinstance(a, np.ndarray):
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), path
    elif isinstance(a, dict):
        assert list(a) == list(b), path
        for k in a:
            _same(a[k], b[k], f"{path}[{k!r}]", depth + 1)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]", depth + 1)
    elif hasattr(a, "__dict__") and depth < 12:
        assert type(a) is type(b), path
        _same(vars(a), vars(b), path, depth + 1)
    elif hasattr(type(a), "__slots__") and depth < 12:
        for k in type(a).__slots__:
            _same(getattr(a, k, None), getattr(b, k, None), f"{path}.{k}", depth + 1)
    else:
        assert a == b or (a != a and b != b), (path, a, b)


@pytest.mark.skipif("plano_preston" not in osm.available(), reason="no extract on disk")
def test_cached_map_is_the_built_map(tmp_path, monkeypatch):
    monkeypatch.setattr(osm, "_CACHE_DIR", tmp_path)
    for k in list(osm.os.environ):
        if k.startswith("FSD_NO_"):
            monkeypatch.delenv(k)
    osm.load_osm("plano_preston", 1)  # builds and stores it
    assert len(list(tmp_path.glob("*.pkl"))) == 1
    build = osm.build_osm
    monkeypatch.setattr(osm, "build_osm", lambda *a, **k: pytest.fail("rebuilt instead of read back"))
    got = osm.load_osm("plano_preston", 42)
    fresh = build("plano_preston", 42)
    fresh = pickle.loads(pickle.dumps(fresh))
    assert got.cache_tag
    for k in ("osm_meta", "cache_tag"):  # build timings; the label only a cached map carries
        got.__dict__.pop(k, None), fresh.__dict__.pop(k, None)
    _same(fresh.__dict__, got.__dict__)
    got.signals[next(iter(got.signals))].offset = -1.0
    assert osm.load_osm("plano_preston", 42).signals[next(iter(got.signals))].offset != -1.0


def test_a_damaged_cache_file_is_rebuilt(tmp_path, monkeypatch):
    if "marfa_tx" not in osm.available():
        pytest.skip("no extract on disk")
    monkeypatch.setattr(osm, "_CACHE_DIR", tmp_path)
    (tmp_path / f"marfa_tx-{osm._cache_key('marfa_tx')}.pkl").write_bytes(b"\x80\x05broken")
    assert osm.load_osm("marfa_tx", 3).lanes
