"""comma2k19 (comma.ai) sample: ~33 h of highway driving, front camera + CAN/IMU/GNSS.

The full dataset is ~95 GB (10 zip chunks of ~9 GB on Hugging Face), so this
takes only a sample:
  1. data/demo-0000{0,1,2}-of-00003.parquet (~230 MB): per-segment logs
     (global pose, CAN speed/steering/radar, IMU, GNSS), no video.
  2. Whole routes (video.hevc + processed logs + raw logs) from Chunk_1.zip,
     pulled with HTTP range requests (no need to fetch the 8.7 GB zip),
     until --sample-gb is reached.

Usage:
    uv run --project data python data/download/comma2k19.py [--sample-gb 2.5]
Grab more later by raising --sample-gb (already-extracted files are skipped)
or by fetching full chunks:
    curl -L -C - -O https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_2.zip

License: MIT (per the dataset card on Hugging Face / github.com/commaai/comma2k19).
"""

from __future__ import annotations

import argparse
import io
import os
import zipfile
from pathlib import PurePosixPath

import requests

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # works under python -I too

from _common import (DATASETS, GB, UA, check_budget, fetch_file, log, main_guard,
                     manifest_update)

HF = "https://huggingface.co/datasets/commaai/comma2k19/resolve/main"
LICENSE = "MIT (comma.ai comma2k19)"
OUT = DATASETS / "comma2k19"


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests, with read-ahead."""

    def __init__(self, url: str, readahead: int = 8 << 20):
        self.url, self.pos, self.readahead = url, 0, readahead
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self.buf_start, self.buf = 0, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _fetch(self, start, end):
        for attempt in range(8):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                r.raise_for_status()
                return r.content
            except requests.RequestException as e:
                log(f"range retry {attempt + 1}: {e}")
        raise RuntimeError("range request failed")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        bs, be = self.buf_start, self.buf_start + len(self.buf)
        if not (bs <= self.pos and self.pos + n <= be):
            want = max(n, self.readahead)
            end = min(self.size, self.pos + want) - 1
            self.buf_start, self.buf = self.pos, self._fetch(self.pos, end)
        off = self.pos - self.buf_start
        out = self.buf[off:off + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def safe_rel(name: str) -> PurePosixPath | None:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        return None
    return p


def sample_chunk(chunk: int, sample_gb: float):
    url = f"{HF}/raw_data/Chunk_{chunk}.zip"
    out = OUT / "raw_sample"
    f = HttpRangeFile(url)
    zf = zipfile.ZipFile(f)
    infos = [i for i in zf.infolist() if not i.is_dir()]
    routes: dict[str, list] = {}
    for i in infos:
        p = safe_rel(i.filename)
        if p is None or len(p.parts) < 3:
            continue
        routes.setdefault("/".join(p.parts[:2]), []).append(i)
    log(f"Chunk_{chunk}: {len(infos)} files, {len(routes)} routes")
    budget = int(sample_gb * GB)
    taken = 0
    chosen = []
    for r in sorted(routes):
        size = sum(i.file_size for i in routes[r])
        if taken + size > budget and chosen:
            break
        chosen.append(r)
        taken += size
    check_budget(taken, what=f"comma2k19 sample {taken / GB:.2f} GB")
    for r in chosen:
        for i in routes[r]:
            dest = out / safe_rel(i.filename)
            if dest.exists() and dest.stat().st_size == i.file_size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            with zf.open(i) as src, open(tmp, "wb") as dst:
                while chunk_bytes := src.read(4 << 20):
                    dst.write(chunk_bytes)
            os.replace(tmp, dest)
        log(f"route {r}: {sum(i.file_size for i in routes[r]) / 1e6:.0f} MB")
    manifest_update(f"comma2k19/raw_sample/Chunk_{chunk}/", {
        "source": "comma2k19 (sample of raw_data/Chunk_%d.zip)" % chunk,
        "url": url,
        "license": LICENSE,
        "size_bytes": taken,
        "sha256": None,
        "notes": f"{len(chosen)}/{len(routes)} routes extracted via HTTP range reads (CRC-checked by zipfile): "
                 + ", ".join(chosen),
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-gb", type=float, default=2.5)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--skip-demo", action="store_true")
    a = ap.parse_args()

    def run():
        if not a.skip_demo:
            for k in range(3):
                name = f"demo-{k:05d}-of-00003.parquet"
                fetch_file("comma2k19 demo logs (HF parquet)", f"{HF}/data/{name}",
                           OUT / "demo" / name, license=LICENSE)
        if a.sample_gb > 0:
            sample_chunk(a.chunk, a.sample_gb)
        log("comma2k19 done")

    main_guard(run)


if __name__ == "__main__":
    main()
