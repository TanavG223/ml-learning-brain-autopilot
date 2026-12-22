"""Export the trained models for an in-car computer.

    uv run --group learn python -m deploy.export_onnx

    checkpoints/predictor.onnx   motion forecaster: 2 s of an agent and 4 neighbours -> 6 futures over 5 s, with logits
    checkpoints/surprise.onnx    which road users our own prediction is about to get wrong: features -> probability
    (checkpoints/detector.onnx   the camera detector: python -m perception.net export)

Each is checked against what the brain runs (plain numpy, learn/predictor.py and learn/surprise.py) on random and on edge-case
inputs; an export that differs by more than TOL is refused. ONNX runs in ONNX Runtime anywhere and converts to TensorRT on an
NVIDIA Jetson (`trtexec --onnx=predictor.onnx --fp16`). The safety checks (safety/) stay plain code next to it: they are not a
neural network on purpose.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CK = ROOT / "checkpoints"
TOL = {"predictor": 2e-3, "surprise": 1e-5}  # metres; probability


def _session(path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


# ------------------------------------------------------------------------------------------------ motion forecaster
def example_agents(n, rng, k=4, h=21):
    """Made-up tracks in the shape the forecaster wants, with gaps and missing neighbours."""
    v = rng.uniform(0, 20, (n, 1, 1)) * np.array([1.0, 0.0])
    t = (np.arange(h) - (h - 1)) * 0.1
    hist = v * t[None, :, None] + rng.normal(0, 0.05, (n, h, 2))
    hist -= hist[:, -1:]
    valid = rng.random((n, h)) > 0.15
    valid[:, -2:] = True
    nb = hist[:, None] + rng.uniform(-20, 20, (n, k, 1, 2))
    nbv = rng.random((n, k, h)) > 0.15
    nbt = rng.integers(-1, 3, (n, k))  # -1: nobody
    nbv[..., -1] = nbt >= 0
    f = np.float32
    return (hist.astype(f), valid, rng.integers(0, 3, n).astype(np.int64), nb.astype(f), nbv, nbt.astype(np.int64))


def export_predictor(out=CK / "predictor.onnx") -> dict:
    import torch

    from learn.model import Forecaster
    from learn.predictor import LearnedPredictor
    sd = torch.load(CK / "predictor.pt", map_location="cpu")
    m = Forecaster(sd["enc1.weight"].shape[0], sd["nb1.weight"].shape[0], sd["dec1.weight"].shape[0])
    m.load_state_dict(sd)
    m.eval()
    names = ["hist", "valid", "type", "nb", "nb_valid", "nb_type"]
    args = tuple(torch.from_numpy(a) for a in example_agents(2, np.random.default_rng(1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(m, args, str(out), input_names=names, output_names=["futures", "logits"], opset_version=17, dynamo=False,
                          dynamic_axes={k: {0: "batch"} for k in [*names, "futures", "logits"]})
    x = example_agents(64, np.random.default_rng(0))
    fut, logits = _session(out).run(None, dict(zip(names, x)))
    ref, p = LearnedPredictor.load(str(CK / "predictor.npz")).forward_agent_frame(*x)
    q = np.exp(logits - logits.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    return _report("predictor", out, max(float(np.abs(fut - ref).max()), float(np.abs(q - p).max())))


# ------------------------------------------------------------------------------------------------ surprise model
def export_surprise(out=CK / "surprise.onnx") -> dict:
    import onnx
    from onnx import TensorProto as T
    from onnx import helper as H
    from onnx import numpy_helper as N

    from learn.surprise import FEATS, SurpriseModel
    m = SurpriseModel(dict(np.load(CK / "surprise.npz")))
    c = {k: np.asarray(m.p[k], np.float32) for k in ("mu", "sd", "W1", "b1", "W2", "b2", "W3", "b3")}
    init = [N.from_array(v, k) for k, v in c.items()] + [N.from_array(np.float32(-30), "lo"), N.from_array(np.float32(30), "hi"),
                                                       N.from_array(np.array([-1], np.int64), "flat")]
    op = H.make_node
    nodes = [op("Sub", ["features", "mu"], ["c0"]), op("Div", ["c0", "sd"], ["x"]),
             op("MatMul", ["x", "W1"], ["a1"]), op("Add", ["a1", "b1"], ["c1"]), op("Relu", ["c1"], ["h1"]),
             op("MatMul", ["h1", "W2"], ["a2"]), op("Add", ["a2", "b2"], ["c2"]), op("Relu", ["c2"], ["h2"]),
             op("MatMul", ["h2", "W3"], ["a3"]), op("Add", ["a3", "b3"], ["c3"]), op("Reshape", ["c3", "flat"], ["z"]),
             op("Clip", ["z", "lo", "hi"], ["zc"]), op("Sigmoid", ["zc"], ["surprise"])]
    g = H.make_graph(nodes, "surprise", [H.make_tensor_value_info("features", T.FLOAT, ["agents", len(FEATS)])],
                     [H.make_tensor_value_info("surprise", T.FLOAT, ["agents"])], init)
    mod = H.make_model(g, opset_imports=[H.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(mod)
    onnx.save(mod, str(out))
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(c["mu"], 2 * c["sd"], (256, len(FEATS))), np.zeros((1, len(FEATS))), np.full((1, len(FEATS)), 50.0)]).astype(np.float32)
    got = _session(out).run(None, {"features": X})[0]
    return _report("surprise", out, float(np.abs(got - m.prob(X)).max()))


def _report(name, out, diff) -> dict:
    if not diff <= TOL[name]:
        Path(out).unlink()
        raise SystemExit(f"{name}: the export differs from the brain's own by {diff:.2g} (allowed {TOL[name]:g}): not kept")
    return {"onnx": str(out), "bytes": Path(out).stat().st_size, "largest_difference": diff}


def main():
    print(json.dumps({"predictor": export_predictor(), "surprise": export_surprise()}, indent=1))


if __name__ == "__main__":
    main()
