"""Four camera pictures in, a list of things out: runs checkpoints/detector.onnx with onnxruntime.

Every detection is a plain dict in the car's frame (x forward, y left, m):
    cls, score, x, y, z, range, l, w, h (heading, rad), brake, blink, var_r, var_t, view, u, v
Traffic lamps come out the same way with cls "sig_R" / "sig_Y" / "sig_G" / "sig_FY" (flashing yellow arrow: its own lamp in a four-lamp head).
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ONNX = ROOT / "checkpoints" / "detector.onnx"
# what runs the network. The answers may differ in the last digits between them, so the default is the plain CPU one, which
# gives the same drive every time; on a car pick the fast one (FSD_PERCEPTION_PROVIDER).
PROVIDERS = {"cpu": ["CPUExecutionProvider"],
             "coreml": [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}), "CPUExecutionProvider"],
             "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
             "tensorrt": [("TensorrtExecutionProvider", {"trt_fp16_enable": True}), "CUDAExecutionProvider", "CPUExecutionProvider"]}


class Detector:
    CLASSES = ("vehicle", "person", "cyclist", "object", "sig_R", "sig_Y", "sig_G", "sig_FY")
    THRESH = np.array([0.30, 0.28, 0.28, 0.30, 0.30, 0.30, 0.30, 0.30], np.float32)

    def __init__(self, views, path=None, threads=None, provider=None):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = int(threads or os.environ.get("FSD_PERCEPTION_THREADS", "1"))
        o.inter_op_num_threads = 1
        self.path = Path(path or ONNX)
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} is missing: train and export the detector first (perception/net.py)")
        self.s = ort.InferenceSession(str(self.path), o, providers=PROVIDERS[provider or os.environ.get("FSD_PERCEPTION_PROVIDER", "cpu")])
        self.views = {v.name: v for v in views}
        self.geo = {}
        for v in views:
            up = np.nan_to_num(v.rays[..., 2], nan=0.0)
            self.geo[v.name] = np.stack([up * 2.0, np.log(v.fine) + 6.2]).astype(np.float32)
        self.ms = {}

    # ------------------------------------------------------------------ one picture
    def cells(self, name, img):
        H, W = img.shape[:2]
        x = np.empty((1, 5, H, W), np.float32)
        x[0, :3] = img.transpose(2, 0, 1)
        x[0, :3] *= 2.0 / 255
        x[0, :3] -= 1.0
        x[0, 3:] = self.geo[name]
        return self.s.run(None, {"picture": x})[0][0]

    def decode(self, name, y, topk=80):
        v = self.views[name]
        p = y[:8]
        P = np.pad(p, ((0, 0), (1, 1), (1, 1)), constant_values=-1)
        peak = p >= self.THRESH[:, None, None]
        for a, b in ((0, 1), (2, 1), (1, 0), (1, 2), (0, 0), (0, 2), (2, 0), (2, 2)):
            peak &= p >= P[:, a:a + p.shape[1], b:b + p.shape[2]]
        c, r, q = np.nonzero(peak)
        if not len(c):
            return []
        sc = p[c, r, q]
        if len(c) > topk:
            k = np.argsort(-sc)[:topk]
            c, r, q, sc = c[k], r[k], q[k], sc[k]
        g = y[:, r, q]
        W, H = v.size
        u = np.clip((q + np.clip(g[8], -1, 1.5) + 0.5) * 4 - 0.5, 0, W - 1)
        w = np.clip((r + np.clip(g[9], -1, 1.5) + 0.5) * 4 - 0.5, 0, H - 1)
        hw, hh = np.exp(np.clip(g[10], -1, 6)), np.exp(np.clip(g[11], -1, 6))
        ray = v.ray(u, w)
        f = v.fine[w.astype(int), u.astype(int)]
        d = np.exp(np.clip(g[12], -8, 6)) / f
        P3 = v.cam.t + ray * d[:, None]
        az = np.arctan2(ray[:, 1], ray[:, 0])
        al = np.arctan2(g[16], g[15])
        out = []
        for i in np.argsort(-sc):
            if not np.isfinite(P3[i]).all():
                continue
            # the same thing twice in one picture (two cells, one body): keep the surer one
            if any(o["_c"] // 4 == c[i] // 4 and abs(o["u"] - u[i]) < 0.45 * max(o["hw"], hw[i]) + 1.0
                   and abs(o["v"] - w[i]) < 0.45 * max(o["hh"], hh[i]) + 1.0 and
                   (c[i] >= 4 or abs(o["range"] - d[i]) < 0.35 * d[i]) for o in out):
                continue
            di = float(d[i])
            blink = "left" if g[18, i] > 0.5 and g[18, i] >= g[19, i] else "right" if g[19, i] > 0.5 else None
            out.append({"cls": self.CLASSES[c[i]], "score": float(sc[i]), "x": float(P3[i, 0]), "y": float(P3[i, 1]),
                        "z": float(P3[i, 2]), "range": di, "l": float(np.exp(np.clip(g[13, i], -2, 3))),
                        "w": float(np.exp(np.clip(g[14, i], -2, 1.5))), "h": float(al[i] + az[i]), "alpha": float(al[i]),
                        "sure_turn": float(math.hypot(g[15, i], g[16, i])), "brake": bool(g[17, i] > 0.5), "blink": blink,
                        "az": float(az[i]), "sd_r": 0.15 + (0.025 + 1.2 * f[i]) * di * (1.0 + 1.0 / max(hh[i], 1.0)),
                        "sd_t": 0.08 + 1.5 * float(f[i]) * di, "view": name, "u": float(u[i]), "v": float(w[i]),
                        "hw": float(hw[i]), "hh": float(hh[i]), "_c": int(c[i])})
        return out

    def run_view(self, name, img):
        t = time.perf_counter()
        y = self.cells(name, img)
        self._cells = y
        out = self.decode(name, y)
        self.ms[name] = (time.perf_counter() - t) * 1000
        return out

    def run(self, images):
        """{view: uint8 (H, W, 3)} -> all detections, all views; plus the lane paint read from the front."""
        out = []
        self.lane = None
        for name, img in images.items():
            out += self.run_view(name, img)
            if name == "front":
                self.lane = self.lane_offset(self._cells[20])
        return out

    # ------------------------------------------------------------------ lane paint
    def lane_offset(self, paint):
        """Where the lane lines run just ahead (car's frame): {"left": m, "right": m, "angle": rad} or None.
        Used as a check on where the map and the localisation say we are; not for steering."""
        v = self.views["front"]
        r, c = np.nonzero(paint > 0.5)
        if len(r) < 12:
            return None
        G = v.cam.t + 0 * v.ray(0, 0)
        ray = v.ray(c * 4 + 1.5, r * 4 + 1.5)
        ok = ray[:, 2] < -0.03
        k = -v.cam.t[2] / ray[ok, 2]
        P = G + ray[ok] * k[:, None]
        P = P[(P[:, 0] > 4) & (P[:, 0] < 22) & (np.abs(P[:, 1]) < 7)]
        if len(P) < 12:
            return None
        best = None
        for a in np.linspace(-0.2, 0.2, 21):  # the direction in which the paint lines up into thin stripes
            y = P[:, 1] - np.tan(a) * P[:, 0]
            h = np.histogram(y, bins=70, range=(-7, 7))[0]
            s = float((h.astype(float) ** 2).sum())
            if best is None or s > best[0]:
                best = (s, a, h)
        _, a, h = best
        mids = (np.arange(70) + 0.5) * 0.2 - 7
        good = np.convolve(h, (1, 1, 1), "same") >= max(6, 0.2 * h.max())
        L, R = mids[good & (mids > 0.4)], mids[good & (mids < -0.4)]
        if not len(L) or not len(R):
            return None
        return {"left": float(L.min()), "right": float(R.max()), "angle": float(a)}
