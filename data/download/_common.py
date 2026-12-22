"""Shared helpers for the download scripts.

- Paths: everything lands under <repo>/datasets/<source>/ (gitignored).
- Budget: hard cap of 60 GB for datasets/, and never let free disk space fall
  below 70 GB. Every large download calls `check_budget()` first.
- Manifest: datasets/MANIFEST.json, one entry per downloaded file/collection,
  written under an fcntl lock so several background downloaders can share it.
- Downloads use `curl -C -` (resumable) with retries. Downloaded bytes are
  treated as untrusted data: nothing in them is ever executed.
"""

from __future__ import annotations

import datetime as _dt
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATASETS = Path(os.environ.get("FSD_DATASETS", REPO / "datasets"))
MANIFEST = DATASETS / "MANIFEST.json"

GB = 1024**3
BUDGET_BYTES = int(float(os.environ.get("FSD_BUDGET_GB", "60")) * GB)
MIN_FREE_BYTES = int(float(os.environ.get("FSD_MIN_FREE_GB", "70")) * GB)

UA = "fsd-remake-data/0.1 (research data ingest)"


class BudgetExceeded(RuntimeError):
    pass


def log(*a):
    ts = _dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}]", *a, flush=True)


def free_bytes() -> int:
    return shutil.disk_usage(DATASETS if DATASETS.exists() else REPO).free


def dir_bytes(path: Path) -> int:
    """Disk usage in bytes (du -sk is much faster than walking in Python)."""
    if not path.exists():
        return 0
    out = subprocess.run(["du", "-sk", str(path)], capture_output=True, text=True)
    try:
        return int(out.stdout.split()[0]) * 1024
    except (IndexError, ValueError):
        return 0


def check_budget(needed: int, used: int | None = None, what: str = "") -> None:
    """Raise BudgetExceeded if downloading `needed` more bytes would break a limit."""
    used = dir_bytes(DATASETS) if used is None else used
    free = free_bytes()
    if used + needed > BUDGET_BYTES:
        raise BudgetExceeded(
            f"{what}: datasets/ would reach {(used + needed) / GB:.1f} GB > cap {BUDGET_BYTES / GB:.0f} GB"
        )
    if free - needed < MIN_FREE_BYTES:
        raise BudgetExceeded(
            f"{what}: free disk would drop to {(free - needed) / GB:.1f} GB < floor {MIN_FREE_BYTES / GB:.0f} GB"
        )


@contextmanager
def _manifest_lock():
    DATASETS.mkdir(parents=True, exist_ok=True)
    lock = DATASETS / ".MANIFEST.lock"
    with open(lock, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def manifest_update(key: str, entry: dict) -> None:
    """Insert/replace one manifest entry (keyed by its local path)."""
    with _manifest_lock():
        data = {}
        if MANIFEST.exists():
            try:
                data = json.loads(MANIFEST.read_text())
            except json.JSONDecodeError:
                data = {}
        data.setdefault("entries", {})
        entry = dict(entry)
        entry.setdefault("date", _dt.date.today().isoformat())
        data["entries"][key] = entry
        data["updated"] = _dt.datetime.now().isoformat(timespec="seconds")
        tmp = MANIFEST.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
        tmp.replace(MANIFEST)


def sha256_file(path: Path, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def remote_size(url: str) -> int | None:
    """Size via a 1-byte ranged GET (many hosts reject HEAD on redirects)."""
    out = subprocess.run(
        ["curl", "-sL", "-A", UA, "-r", "0-0", "-o", "/dev/null", "-D", "-", url],
        capture_output=True, text=True, timeout=120,
    )
    size = None
    for line in out.stdout.splitlines():
        low = line.lower()
        if low.startswith("content-range:") and "/" in line:
            tail = line.rsplit("/", 1)[1].strip()
            if tail.isdigit():
                size = int(tail)
    return size


def curl_download(url: str, dest: Path, *, expected_size: int | None = None,
                  resumable: bool = True, retries: int = 8, extra: list[str] | None = None) -> Path:
    """Resumable download with curl. Skips if dest already has expected_size."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if expected_size and dest.exists() and dest.stat().st_size == expected_size:
        log(f"skip (complete): {dest.name}")
        return dest
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        cmd = ["curl", "--http1.1", "-fL", "-sS", "-A", UA, "--retry", "5", "--retry-delay", "5",
               "--connect-timeout", "30", "-o", str(part)]
        if resumable:
            cmd[1:1] = ["-C", "-"]
        cmd += extra or []
        cmd.append(url)
        log(f"curl [{attempt}/{retries}] {url} -> {dest}")
        r = subprocess.run(cmd)
        if r.returncode == 0:
            if expected_size and part.stat().st_size != expected_size:
                log(f"size mismatch {part.stat().st_size} != {expected_size}; retrying")
            else:
                part.replace(dest)
                return dest
        elif r.returncode == 33 and part.exists():  # range not satisfiable => already complete
            part.replace(dest)
            return dest
        if not resumable and part.exists():
            part.unlink()
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"download failed after {retries} attempts: {url}")


def fetch_file(source: str, url: str, dest: Path, *, license: str, notes: str = "",
               hash_it: bool = True, resumable: bool = True, official_url: str | None = None) -> dict:
    """Budget-checked, resumable download + manifest entry."""
    size = remote_size(url)
    already = dest.stat().st_size if dest.exists() else 0
    if not (size and already == size):
        check_budget(max(0, (size or 0) - already), what=f"{source}:{dest.name}")
    curl_download(url, dest, expected_size=size, resumable=resumable)
    entry = {
        "source": source,
        "url": url,
        "license": license,
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest) if hash_it else None,
        "notes": notes,
    }
    if official_url:
        entry["official_url"] = official_url
    manifest_update(str(dest.relative_to(DATASETS)), entry)
    return entry


def safe_extract_zip(zip_path: Path, out_dir: Path, members_filter=None) -> list[Path]:
    """Extract a zip without trusting member names (no absolute paths / '..')."""
    import zipfile

    out_dir = out_dir.resolve()
    written = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if members_filter and not members_filter(info.filename):
                continue
            target = (out_dir / info.filename).resolve()
            if not str(target).startswith(str(out_dir) + os.sep):
                log(f"refusing suspicious member path: {info.filename!r}")
                continue
            # ignore symlinks (external_attr high bits 0o120000)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                log(f"refusing symlink member: {info.filename!r}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            written.append(target)
    return written


def main_guard(fn):
    """Run fn(), turning BudgetExceeded into a clean exit code 3."""
    try:
        fn()
    except BudgetExceeded as e:
        log(f"STOPPED (budget): {e}")
        sys.exit(3)
