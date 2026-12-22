"""Tests for learn/: numpy predictor, torch parity, baselines, calibration sampling.

Fast by default (tiny synthetic checkpoints). Tests that need torch skip without it
(`uv run --group learn pytest tests/test_learn.py` runs them); tests that need the trained
checkpoint or calibration.json skip when those files are missing.
"""
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from learn.baselines import constant_acceleration, constant_velocity, forecast_metrics
from learn.common import FUT, HIST, K_NB, MODES
from learn.predictor import DEFAULT_PATH, TIMES, LearnedPredictor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_DIM = HIST * 2 + HIST + (HIST - 1) * 2 + 5


def synthetic_weights(rng, enc=32, nb=16, dec=48, scale=0.1):
    shapes = {"enc_w1": (IN_DIM, enc), "enc_w2": (enc, enc), "nb_w1": (IN_DIM, nb), "nb_w2": (nb, nb),
              "dec_w1": (enc + nb, dec), "dec_w2": (dec, dec), "traj_w": (dec, MODES * FUT * 2), "cls_w": (dec, MODES)}
    w = {}
    for k, s in shapes.items():
        w[k] = (rng.standard_normal(s) * scale).astype(np.float32)
        w[k.replace("_w", "_b")] = (rng.standard_normal(s[1]) * scale).astype(np.float32)
    return w


def scene(rng, n=12):
    h = rng.uniform(-np.pi, np.pi, n)
    sp = rng.uniform(0, 12, n)
    t = (np.arange(HIST) - (HIST - 1)) * 0.1
    p0 = rng.uniform(-30, 30, (n, 2))
    hist = p0[:, None] + (sp[:, None] * t[None])[..., None] * np.stack([np.cos(h), np.sin(h)], -1)[:, None]
    valid = np.ones((n, HIST), bool)
    valid[: n // 3, :5] = False
    kinds = (["car", "truck", "bus", "bike", "ped"] * n)[:n]
    return hist, valid, kinds, h


def test_load_missing_returns_none(tmp_path):
    assert LearnedPredictor.load(str(tmp_path / "nope.npz")) is None


def test_predictor_does_not_import_torch():
    code = "import sys, learn.predictor; sys.exit(1 if 'torch' in sys.modules else 0)"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT)
    assert r.returncode == 0


def test_predict_shapes_and_probs(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "p.npz"
    np.savez(path, **synthetic_weights(rng))
    p = LearnedPredictor.load(str(path))
    hist, valid, kinds, h = scene(rng)
    fut, probs = p.predict(hist, valid, kinds, h)
    assert fut.shape == (len(kinds), MODES, FUT, 2) and probs.shape == (len(kinds), MODES)
    assert np.isfinite(fut).all()
    np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-6)
    # single agent and empty input
    f1, p1 = p.predict(hist[:1], valid[:1], kinds[:1], h[:1])
    assert f1.shape == (1, MODES, FUT, 2)
    f0, p0 = p.predict(np.zeros((0, HIST, 2)), np.zeros((0, HIST), bool), [], np.zeros(0))
    assert f0.shape == (0, MODES, FUT, 2)
    # context agents (e.g. the ego) change neighbours but not shapes
    fc, _ = p.predict(hist, valid, kinds, h, context_xy=hist[:2] + 3.0, context_valid=valid[:2],
                      context_kinds=["car", "car"])
    assert fc.shape == fut.shape


def test_zero_residual_is_constant_velocity_in_world_frame(tmp_path):
    """With the residual head zeroed, every mode must equal the CV extrapolation: checks the frames."""
    rng = np.random.default_rng(1)
    w = synthetic_weights(rng)
    w["traj_w"][:] = 0
    w["traj_b"][:] = 0
    path = tmp_path / "p.npz"
    np.savez(path, **w)
    p = LearnedPredictor.load(str(path))
    hist, valid, kinds, h = scene(rng)
    valid[:] = True
    fut, _ = p.predict(hist, valid, kinds, h + rng.normal(0, 0.3, len(h)))  # heading need not match motion
    v = (hist[:, -1] - hist[:, -6]) / 0.5
    expect = hist[:, -1][:, None] + v[:, None] * TIMES[None, :, None]
    for m in range(MODES):
        np.testing.assert_allclose(fut[:, m], expect, atol=1e-3)


def test_rigid_motion_equivariance(tmp_path):
    rng = np.random.default_rng(2)
    path = tmp_path / "p.npz"
    np.savez(path, **synthetic_weights(rng))
    p = LearnedPredictor.load(str(path))
    hist, valid, kinds, h = scene(rng)
    f1, p1 = p.predict(hist, valid, kinds, h)
    a, t = 0.7, np.array([123.0, -45.0])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    f2, p2 = p.predict(hist @ R.T + t, valid, kinds, h + a)
    np.testing.assert_allclose(f2, f1 @ R.T + t, atol=1e-3)
    np.testing.assert_allclose(p2, p1, atol=1e-5)


def test_torch_numpy_parity(tmp_path):
    torch = pytest.importorskip("torch")
    from learn.model import Forecaster

    torch.manual_seed(0)
    m = Forecaster(48, 24, 64).eval()
    path = str(tmp_path / "p.npz")
    m.export_npz(path, {"version": 0})
    p = LearnedPredictor.load(path)
    rng = np.random.default_rng(3)
    B = 64
    hist = rng.normal(0, 5, (B, HIST, 2)).astype(np.float32)
    valid = rng.random((B, HIST)) > 0.2
    valid[:, -1] = True
    typ = rng.integers(0, 5, B)
    nb = rng.normal(0, 10, (B, K_NB, HIST, 2)).astype(np.float32)
    nbv = rng.random((B, K_NB, HIST)) > 0.2
    nbt = rng.integers(-1, 5, (B, K_NB))
    f_np, p_np = p.forward_agent_frame(hist, valid, typ, nb, nbv, nbt)
    with torch.no_grad():
        f_t, l_t = m(*[torch.from_numpy(np.asarray(x)) for x in (hist, valid, typ, nb, nbv, nbt)])
    np.testing.assert_allclose(f_np, f_t.numpy(), atol=1e-4)
    np.testing.assert_allclose(p_np, torch.softmax(l_t, 1).numpy(), atol=1e-5)


def test_trained_checkpoint_parity_and_speed():
    p = LearnedPredictor.load()
    if p is None:
        pytest.skip("no trained checkpoint at checkpoints/predictor.npz")
    rng = np.random.default_rng(4)
    hist, valid, kinds, h = scene(rng, n=40)
    fut, probs = p.predict(hist, valid, kinds, h)
    assert np.isfinite(fut).all()
    for _ in range(10):
        p.predict(hist, valid, kinds, h)
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        p.predict(hist, valid, kinds, h)
        ts.append(time.perf_counter() - t0)
    assert np.median(ts) < 3e-3, f"median {np.median(ts) * 1e3:.2f} ms for N=40"
    pt = DEFAULT_PATH.replace(".npz", ".pt")
    torch = pytest.importorskip("torch")
    if not os.path.exists(pt):
        pytest.skip("no torch checkpoint")
    from learn.model import Forecaster

    sd = torch.load(pt, map_location="cpu")
    m = Forecaster(sd["enc1.weight"].shape[0], sd["nb1.weight"].shape[0], sd["dec1.weight"].shape[0]).eval()
    m.load_state_dict(sd)
    B = 256
    hist = rng.normal(0, 8, (B, HIST, 2)).astype(np.float32)
    valid = np.ones((B, HIST), bool)
    typ = rng.integers(0, 5, B)
    nb = rng.normal(0, 10, (B, K_NB, HIST, 2)).astype(np.float32)
    nbv = np.ones((B, K_NB, HIST), bool)
    nbt = rng.integers(-1, 5, (B, K_NB))
    f_np, p_np = p.forward_agent_frame(hist, valid, typ, nb, nbv, nbt)
    with torch.no_grad():
        f_t, l_t = m(*[torch.from_numpy(np.asarray(x)) for x in (hist, valid, typ, nb, nbv, nbt)])
    np.testing.assert_allclose(f_np, f_t.numpy(), atol=2e-3)
    np.testing.assert_allclose(p_np, torch.softmax(l_t, 1).numpy(), atol=1e-4)


def test_baselines_exact_on_kinematic_tracks():
    t = (np.arange(HIST) - (HIST - 1)) * 0.1
    v0, a = np.array([8.0, -1.0]), np.array([0.6, 0.2])
    hist = (v0 * t[:, None] + 0.5 * a * t[:, None] ** 2)[None]
    valid = np.ones((1, HIST), bool)
    gt = v0 * TIMES[:, None] + 0.5 * a * TIMES[:, None] ** 2
    np.testing.assert_allclose(constant_acceleration(hist, valid)[0], gt, atol=1e-6)
    hist_cv = (v0 * t[:, None])[None]
    np.testing.assert_allclose(constant_velocity(hist_cv, valid)[0], v0 * TIMES[:, None], atol=1e-9)
    m = forecast_metrics(np.stack([gt, gt + 3.0])[None], np.array([[0.2, 0.8]]), gt[None])
    assert m["minFDE"][0] == 0 and m["MR"][0] == 0 and m["top1FDE"][0] > 4.0


def test_calibration_sampling():
    from sim.calibration import Calibration, sample_quantiles

    rng = np.random.default_rng(0)
    x = sample_quantiles({"quantiles": {"0.01": 1.0, "0.5": 2.0, "0.99": 3.0}}, rng, 1000)
    assert 1.0 <= x.min() and x.max() <= 3.0 and abs(np.median(x) - 2.0) < 0.1
    cal = Calibration.load()
    if cal is None:
        pytest.skip("learn/calibration.json not generated")
    for fac in ("freeway", "arterial"):
        p = cal.sample_idm(rng, fac)
        assert set(p) == {"v0", "T", "s0", "amax", "bcomf"}
        assert all(np.isfinite(list(p.values())))
    walk = cal.sample("pedestrian_speed", rng, 200)
    assert 0.3 < np.median(walk) < 2.5


def test_history_buffer_and_headings():
    from learn.predictor import HistoryBuffer, headings_from_xy

    buf = HistoryBuffer()
    for k in range(60):  # 20 Hz sim steps over 3 s; agent 2 appears at t = 2.5 s
        t = k * 0.05
        ids = [1] + ([2] if t >= 2.5 else [])
        buf.push(t, ids, [[t * 10.0, 0.0]] + ([[0.0, t]] if t >= 2.5 else []))
    hist, valid = buf.get([1, 2, 3], t)
    assert valid[0].all() and not valid[2].any()
    assert valid[1].sum() == 5 and valid[1, -1]  # ticks 25..29
    np.testing.assert_allclose(np.diff(hist[0, :-1, 0]), 1.0, atol=1e-9)  # 10 m/s sampled at 10 Hz
    assert hist[0, -1, 0] == pytest.approx(t * 10.0)  # last point = the latest pose, even mid-tick
    fut = np.stack([np.stack([TIMES, TIMES * 0], -1), np.zeros((FUT, 2))])[:, None]  # moving +x / standing
    h = headings_from_xy(fut, np.zeros((2, 2)), np.array([0.3, 1.0]))
    np.testing.assert_allclose(h[0, 0], 0.0)
    np.testing.assert_allclose(h[1, 0], 1.0)
