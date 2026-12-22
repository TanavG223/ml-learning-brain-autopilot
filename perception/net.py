"""The camera detector's network and its training (torch). Driving never imports this file: the car runs the exported
ONNX model through onnxruntime (perception/detector.py).

    uv run --group learn python -m perception.net train --epochs 10      # datasets/synth_cameras -> checkpoints/detector.pt
    uv run --group learn python -m perception.net export                 # -> checkpoints/detector.onnx (+ parity check)
    uv run --group learn python -m perception.net score                  # precision / recall / range error, held-out drives

One small network for all five views (perception/views.py). Besides the colours it is told, for every pixel, how far
above or below the horizon it looks and how much angle it covers: from those and the size of what it sees it learns
distance, whichever lens the picture came through.

Output, one cell per 4 x 4 pixels:
    0-7   how sure it is that the middle of a vehicle / person / cyclist / object / red / yellow / green lamp /
          flashing yellow arrow is here
    8,9   where exactly in the cell          10,11  half width, half height (log pixels)
    12    distance, as log(distance x angle per pixel)      13,14 length, width (log m)
    15,16 which way it points, relative to the line of sight (cos, sin)
    17-19 brake lamp, left indicator, right indicator        20    lane paint here
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .views import build

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "synth_cameras"
PT, ONNX = ROOT / "checkpoints" / "detector.pt", ROOT / "checkpoints" / "detector.onnx"
NC, OUT, STRIDE = 8, 21, 4


def cbr(a, b, k=3, s=1, g=1):
    return nn.Sequential(nn.Conv2d(a, b, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Block(nn.Module):
    """Wide depthwise look, then mix the channels."""

    def __init__(self, c, k=5, e=2):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c, k, 1, k // 2, groups=c, bias=False), nn.BatchNorm2d(c),
                               nn.Conv2d(c, c * e, 1), nn.ReLU(inplace=True), nn.Conv2d(c * e, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return x + self.f(x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.s2 = cbr(5, 16, 3, 2)
        self.s4 = nn.Sequential(cbr(16, 40, 3, 2), Block(40, 3), Block(40, 3))
        self.s8 = nn.Sequential(cbr(40, 72, 3, 2), Block(72), Block(72), Block(72))
        self.s16 = nn.Sequential(cbr(72, 128, 3, 2), *[Block(128) for _ in range(4)])
        self.s32 = nn.Sequential(cbr(128, 176, 3, 2), *[Block(176) for _ in range(3)])
        self.l32, self.l16, self.l8, self.l4 = (nn.Conv2d(c, 64, 1) for c in (176, 128, 72, 40))
        self.m16, self.m8, self.m4 = Block(64, 3), Block(64, 3), Block(64, 3)
        self.head = nn.Sequential(cbr(64, 64, 3, 1, 64), cbr(64, 96, 1), nn.Conv2d(96, OUT, 1))
        nn.init.constant_(self.head[-1].bias[:NC], -4.0)

    def forward(self, x):
        a = self.s4(self.s2(x))
        b = self.s8(a)
        c = self.s16(b)
        d = self.l32(self.s32(c))
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode="nearest")
        c = self.m16(up(d) + self.l16(c))
        b = self.m8(up(c) + self.l8(b))
        return self.head(self.m4(up(b) + self.l4(a)))


def geometry(view):
    """(2, H, W): height of the line of sight above the horizon, and angle per pixel."""
    up = np.nan_to_num(view.rays[..., 2], nan=0.0)
    return np.stack([up * 2.0, (np.log(view.fine) + 6.2)]).astype(np.float32)


# ------------------------------------------------------------------------------------------------ data
class Data:
    """All pictures, memory-mapped shard by shard; batches hold one view each (sizes differ)."""

    def __init__(self, split, views):
        self.views = views
        files = sorted(DATA.glob("*.npz"))
        self.files = [f for i, f in enumerate(files) if (i % 12 == 0) == (split == "val")]
        self.geo = {v.name: torch.from_numpy(geometry(v)) for v in views}
        self.img, self.lab = {}, {v.name: [] for v in views}
        n = 0
        for f in self.files:
            with np.load(f) as z:
                for v in views:
                    k = z[f"n_{v.name}"]
                    self.lab[v.name] += np.split(z[f"lab_{v.name}"], np.cumsum(k)[:-1])
                n += len(k)
        # the pictures stay on disk (7 GB would push everything else on this computer out of memory)
        cache = DATA / "flat"
        cache.mkdir(exist_ok=True)
        tag = hashlib.sha1("".join(f"{f.name}{f.stat().st_mtime_ns}" for f in self.files).encode()).hexdigest()[:10]
        for v in views:
            p = cache / f"{split}_{v.name}_{tag}.npy"
            if not p.exists():
                for old in cache.glob(f"{split}_{v.name}_*.npy"):
                    old.unlink()
                out, i = None, 0
                for f in self.files:
                    with np.load(f) as z:
                        im = z[f"img_{v.name}"]
                    if out is None:
                        out = np.lib.format.open_memmap(p.with_suffix(".tmp"), "w+", im.dtype, (n, *im.shape[1:]))
                    out[i:i + len(im)] = im
                    i += len(im)
                out.flush()
                del out
                p.with_suffix(".tmp").rename(p)
            self.img[v.name] = np.load(p, mmap_mode="r")
        self.fine = {v.name: v.fine for v in views}

    def batches(self, bs, rng):
        out = []
        for v in self.views:
            idx = rng.permutation(len(self.lab[v.name]))
            out += [(v.name, idx[i:i + bs]) for i in range(0, len(idx) - bs + 1, bs)]
        rng.shuffle(out)
        return out

    def get(self, name, idx, dev, aug=None):
        x = torch.from_numpy(self.img[name][np.sort(idx)]).to(dev).permute(0, 3, 1, 2).float().div_(255)
        g = self.geo[name].to(dev)[None].expand(len(idx), -1, -1, -1)
        if aug is not None:  # exposure, white balance, grain, softness: what differs between cameras
            n = len(idx)
            x = x * torch.empty(n, 3, 1, 1, device=dev).uniform_(0.85, 1.15) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.6, 1.45)
            x = x.clamp(0, 1) ** torch.empty(n, 1, 1, 1, device=dev).uniform_(0.75, 1.3)
            if aug.random() < 0.3:
                x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
            x = x + torch.randn_like(x[:, :1]) * float(aug.uniform(0, 0.03))
        return torch.cat([x * 2 - 1, g], 1), [self.lab[name][i] for i in np.sort(idx)]


def targets(labs, H, W, fine):
    """Numpy targets for one batch: heat (n,NC,h,w), weight, reg (list of rows: b, y, x, values...)."""
    h, w = H // STRIDE, W // STRIDE
    n = len(labs)
    heat = np.zeros((n, NC, h, w), np.float32)
    care = np.ones((n, NC, h, w), np.float32)
    rows = []
    for b, L in enumerate(labs):
        for r in L[np.argsort(-L[:, 3])] if len(L) else L:  # near things last: they win the cell
            u, v, c = (r[0] + 0.5) / STRIDE - 0.5, (r[1] + 0.5) / STRIDE - 0.5, int(r[2])
            x, y = int(round(u)), int(round(v))
            if not (0 <= x < w and 0 <= y < h):
                continue
            rx, ry = max(r[8] / STRIDE, 0.5), max(r[9] / STRIDE, 0.5)
            if not r[13]:
                x0, x1, y0, y1 = int(max(x - rx - 1, 0)), int(x + rx + 2), int(max(y - ry - 1, 0)), int(y + ry + 2)
                care[b, (slice(4, 8) if c >= 4 else slice(0, 4)), y0:y1, x0:x1] = 0
                continue
            sx, sy = max(rx * 0.32, 0.55), max(ry * 0.32, 0.55)
            R, S = int(3 * sx + 1), int(3 * sy + 1)
            xs, ys = np.arange(max(x - R, 0), min(x + R + 1, w)), np.arange(max(y - S, 0), min(y + S + 1, h))
            g = np.exp(-((xs - x) ** 2 / (2 * sx * sx))[None] - ((ys - y) ** 2 / (2 * sy * sy))[:, None])
            sl = heat[b, c, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
            np.maximum(sl, g, out=sl)
            heat[b, c, y, x] = 1.0
            care[b, c, y, x] = 1.0
            f = fine[min(int(r[1]), H - 1), min(int(r[0]), W - 1)]
            for yy in range(max(y - 1, 0), min(y + 2, h)):
                for xx in range(max(x - 1, 0), min(x + 2, w)):
                    mid = xx == x and yy == y
                    if not mid and (abs(xx - u) > max(rx, 0.8) or abs(yy - v) > max(ry, 0.8)):
                        continue
                    rows.append((b, yy, xx, u - xx, v - yy, math.log(max(r[8], 0.5)), math.log(max(r[9], 0.5)),
                                 math.log(r[3] * f), math.log(max(r[4], 0.2)), math.log(max(r[5], 0.2)),
                                 math.cos(r[7]), math.sin(r[7]), r[10], r[11], r[12], c, 1.0 if mid else 0.35))
    return heat, care, np.array(rows, np.float32).reshape(-1, 17)


def loss_fn(p, heat, care, rows, lane=None):
    q = p[:, :NC].clamp(-12, 12)
    s = torch.sigmoid(q)
    pos = heat.eq(1)
    a = torch.where(pos, (1 - s) ** 2 * F.logsigmoid(q), (1 - heat) ** 4 * s ** 2 * F.logsigmoid(-q) * care)
    n = pos.sum().clamp(min=1)
    out = {"heat": -a.sum() / n}
    if len(rows):
        b, y, x = rows[:, 0].long(), rows[:, 1].long(), rows[:, 2].long()
        g, c, wt = p[b, :, y, x], rows[:, 15], rows[:, 16]
        W = wt.sum()
        thing, veh = (c < 3.5).float() * wt, (c < 0.5).float() * wt
        l1 = lambda i, j: F.smooth_l1_loss(g[:, i], rows[:, j], reduction="none", beta=0.05)
        out["off"] = ((l1(8, 3) + l1(9, 4)) * wt).sum() / W
        out["box"] = ((l1(10, 5) + l1(11, 6)) * wt).sum() / W * 0.5
        out["dist"] = (l1(12, 7) * wt).sum() / W * 5.0
        out["size"] = ((l1(13, 8) + l1(14, 9)) * thing).sum() / W
        out["turn"] = ((l1(15, 10) + l1(16, 11)) * veh).sum() / W * 1.5
        out["lamps"] = sum((F.binary_cross_entropy_with_logits(g[:, 17 + k], rows[:, 12 + k], reduction="none",
                            pos_weight=torch.tensor(4.0, device=p.device)) * veh).sum() for k in range(3)) / W * 0.4
    if lane is not None:
        out["lane"] = F.binary_cross_entropy_with_logits(p[:, 20], lane, pos_weight=torch.tensor(5.0, device=p.device)) * 1.0
    return out


def lane_mask(x):
    """Lane paint, taken from the picture itself: bright or yellow, below the horizon, thin. (Only the paint head's
    training target; the drawing's own colours make it exact enough.)"""
    rgb, up = (x[:, :3] + 1) / 2, x[:, 3]
    mx, mn = rgb.max(1).values, rgb.min(1).values
    base = F.avg_pool2d(mx[:, None], 31, 1, 15, count_include_pad=False)[:, 0]
    paint = (mx > base * 1.45) & (up < -0.02) & (((mx - mn) < 0.18) | ((rgb[:, 0] > rgb[:, 2] * 1.7) & (rgb[:, 1] > rgb[:, 2] * 1.35)))
    return F.max_pool2d(paint[:, None].float(), STRIDE)[:, 0]


def train(a):
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    views = build()
    tr = Data("train", views)
    fine = tr.fine
    print(f"{sum(len(v) for v in tr.lab.values())} pictures from {len(tr.files)} drives on {dev}", flush=True)
    net = Net().to(dev)
    if a.resume and PT.exists():
        net.load_state_dict(torch.load(PT, map_location=dev))
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M weights", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1e-7, weight_decay=0.02)
    per = len(tr.batches(a.bs, rng))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=per * a.epochs + 1, pct_start=0.08)
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    for ep in range(a.epochs):
        net.train()
        agg, k = {}, 0
        bt = tr.batches(a.bs, rng)

        def prep(j):
            name, idx = j
            H, W = tr.img[name].shape[1:3]
            return targets([tr.lab[name][i] for i in np.sort(idx)], H, W, fine[name])
        with ThreadPoolExecutor(2) as ex:
            futs = [ex.submit(prep, j) for j in bt[:6]]
            for i, j in enumerate(bt):
                if i + 6 < len(bt):
                    futs.append(ex.submit(prep, bt[i + 6]))
                heat, care, rows = futs[i].result()
                futs[i] = None
                clean, _ = tr.get(*j, dev)
                x, _ = tr.get(*j, dev, rng)
                L = loss_fn(net(x), torch.from_numpy(heat).to(dev), torch.from_numpy(care).to(dev),
                            torch.from_numpy(rows).to(dev), lane_mask(clean))
                tot = sum(L.values())
                opt.zero_grad(set_to_none=True)
                tot.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                sched.step()
                if i % 20 == 0:
                    k += 1
                    for q, z in L.items():
                        agg[q] = agg.get(q, 0.0) + float(z.detach())
        print(f"epoch {ep + 1}/{a.epochs} {time.time() - t0:.0f} s  " + "  ".join(f"{q} {z / k:.3f}" for q, z in agg.items()), flush=True)
        PT.parent.mkdir(exist_ok=True)
        torch.save(net.state_dict(), PT)


class Wrapped(nn.Module):
    """What gets exported: same network, probabilities already squashed (plain numbers out)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        y = self.net(x)
        return torch.cat([torch.sigmoid(y[:, :NC]), y[:, NC:17], torch.sigmoid(y[:, 17:])], 1)


def export(a=None):
    import onnxruntime as ort
    net = Net()
    net.load_state_dict(torch.load(PT, map_location="cpu"))
    m = Wrapped(net).eval()
    x = torch.randn(1, 5, 192, 640)
    torch.onnx.export(m, (x,), str(ONNX), input_names=["picture"], output_names=["cells"], opset_version=17, dynamo=False,
                      dynamic_axes={"picture": {0: "n", 2: "h", 3: "w"}, "cells": {0: "n", 2: "h4", 3: "w4"}})
    s = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    worst = 0.0
    for shape in ((1, 5, 192, 640), (2, 5, 320, 640), (1, 5, 256, 768)):
        z = torch.randn(*shape)
        with torch.no_grad():
            worst = max(worst, float(np.abs(s.run(None, {"picture": z.numpy()})[0] - m(z).numpy()).max()))
    print(f"exported {ONNX} ({ONNX.stat().st_size / 1e6:.1f} MB), largest difference from torch {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("the ONNX model does not match")
    return worst


def score(a):
    """How good the exported detector is on drives it never trained on."""
    from .detector import Detector
    views = build()
    va = Data("val", views)
    det = Detector(views)
    names = det.CLASSES
    st = {c: {"tp": 0, "fn": 0, "fp": 0, "err": [], "turn": []} for c in names}
    band = {b: [0, 0] for b in ("0-30", "30-60", "60-100", "100+")}
    n = min(len(va.lab["front"]), a.limit)
    for i in range(n):
        for v in views:
            got = det.run_view(v.name, va.img[v.name][i])
            L = va.lab[v.name][i]
            used = set()
            for r in sorted(L.tolist(), key=lambda q: q[3]):
                best, bj = None, None
                for j, d in enumerate(got):
                    if j in used or names.index(d["cls"]) != int(r[2]):
                        continue
                    m = max(abs(d["u"] - r[0]) / max(r[8], 4), abs(d["v"] - r[1]) / max(r[9], 4))
                    if m < 1.0 and (best is None or m < best):
                        best, bj = m, j
                s = st[names[int(r[2])]]
                if bj is not None:
                    used.add(bj)
                if not r[13]:
                    continue
                k = "0-30" if r[3] < 30 else "30-60" if r[3] < 60 else "60-100" if r[3] < 100 else "100+"
                if r[2] < 4:
                    band[k][1] += 1
                    band[k][0] += bj is not None
                if bj is None:
                    s["fn"] += 1
                else:
                    s["tp"] += 1
                    s["err"].append((got[bj]["range"] - r[3]) / r[3])
                    if r[2] == 0:
                        dt = (got[bj]["alpha"] - r[7] + math.pi) % (2 * math.pi) - math.pi
                        s["turn"].append(abs(math.degrees(dt)))
            for j, d in enumerate(got):
                if j not in used and not any(abs(d["u"] - r[0]) < max(r[8], 6) * 1.6 and abs(d["v"] - r[1]) < max(r[9], 6) * 1.6 for r in L):
                    st[d["cls"]]["fp"] += 1
    out = {"moments": n, "drives": len(va.files), "classes": {}, "found_by_distance": {k: round(b[0] / max(b[1], 1), 3) for k, b in band.items()}}
    for c, s in st.items():
        e = np.abs(s["err"]) if s["err"] else np.zeros(1)
        out["classes"][c] = {"recall": round(s["tp"] / max(s["tp"] + s["fn"], 1), 3), "precision": round(s["tp"] / max(s["tp"] + s["fp"], 1), 3),
                             "n": s["tp"] + s["fn"], "range_err_median": round(float(np.median(e)), 4), "range_err_p90": round(float(np.percentile(e, 90)), 4),
                             "turn_err_median_deg": round(float(np.median(s["turn"])), 1) if s["turn"] else None}
    print(json.dumps(out, indent=1))
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / "detector_score.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "export", "score"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    {"train": train, "export": export, "score": score}[a.cmd](a)
