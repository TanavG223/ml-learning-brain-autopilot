"""The edge-box tools: a recorded drive plays back to the brain identically, and the exported models answer like ours."""
import pytest

from deploy.recorder import Recording, record, replay


def test_a_recorded_drive_replays_identically(tmp_path):
    f = record(tmp_path / "rec", "city", "normal", 5, 4.0)
    assert Recording(f).meta["env"]["FSD_KNOBS"].startswith("{")
    for mode in ("inproc", "process"):
        r = replay(f, mode)
        assert r["ticks"] >= 35 and r["same"] == r["ticks"], (mode, r["first_difference"])


def test_a_changed_message_is_noticed(tmp_path, monkeypatch):
    f = record(tmp_path / "rec", "highway", "normal", 6, 2.0)
    real = Recording.ticks

    def slower(self):
        for r in real(self):
            r["msg"]["frame"]["ego"]["v"] *= 0.5
            yield r
    monkeypatch.setattr(Recording, "ticks", slower)
    assert replay(f, "inproc")["first_difference"] is not None


def test_exported_models_match(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from deploy import export_onnx as X
    if not (X.CK / "surprise.npz").exists():
        pytest.skip("no trained models here")
    assert X.export_surprise(tmp_path / "s.onnx")["largest_difference"] <= X.TOL["surprise"]
    pytest.importorskip("torch")
    assert X.export_predictor(tmp_path / "p.onnx")["largest_difference"] <= X.TOL["predictor"]


def test_replay_agreement_ignores_only_float_noise():
    from deploy.benchmark_edge import agrees
    a = {"x": 148.619933420632, "nan": float("nan"), "ids": [1, 2], "kind": "car"}
    assert agrees(a, {**a, "x": 148.6199330293001})          # thread-order noise
    assert not agrees(a, {**a, "x": 148.63})                 # a centimetre is a real difference
    assert not agrees(a, {**a, "ids": [1]}) and not agrees(a, {**a, "kind": "truck"})
