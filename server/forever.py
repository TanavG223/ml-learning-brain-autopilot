"""Keep the live simulation up: run server.app, and start it again whenever it stops.

    PORT=8790 python -m server.forever

A drive that fails is restarted inside the server (server/app.py); this is for the case the server itself
goes away. SIGTERM / Ctrl-C to this process ends both."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    child = None
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.terminate()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    wait = 2.0
    while not stopping:
        t0 = time.monotonic()
        child = subprocess.Popen([sys.executable, "-m", "server.app"], cwd=ROOT, env=os.environ)
        if stopping:
            child.terminate()
        code = child.wait()
        if stopping:
            break
        up = time.monotonic() - t0
        wait = 2.0 if up > 60.0 else min(wait * 2.0, 60.0)  # failing at once: back off
        print(f"{time.strftime('%F %T')} server stopped (exit {code}) after {up:.0f} s; again in {wait:.0f} s", flush=True)
        time.sleep(wait)


if __name__ == "__main__":
    main()
