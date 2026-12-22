"""The brain as its own program: `python -m brain.service`. Reads one JSON message per line on stdin
(first the hello, then one per planning tick) and answers each with one JSON line on stdout. Nothing but
these lines passes between it and whatever it is plugged into."""
from __future__ import annotations

import json
import math
import sys


def _plain(o):
    """numpy values in the brain's thoughts → plain JSON numbers / lists."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not plain data: {type(o).__name__}")


SIM_SIDE = ("sim", "harness", "server", "eval", "laws")


class _NoSim:
    """Import guard: inside the brain's own process the simulator does not exist."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in SIM_SIDE:
            raise ImportError(f"the brain may not import {name!r}: it only gets sensor frames")
        return None


def main():
    sys.meta_path.insert(0, _NoSim())
    for m in list(sys.modules):
        if m.split(".")[0] in SIM_SIDE:
            raise SystemExit(f"simulator module {m!r} loaded in the brain process")
    from brain.driver import Brain
    inp, out = sys.stdin, sys.stdout
    sys.stdout = sys.stderr  # anything the brain prints must not corrupt the wire
    brain = None
    for line in inp:
        msg = json.loads(line)
        if brain is None:
            brain = Brain(msg)
            out.write('{"ok": true}\n')
        else:
            out.write(json.dumps(brain.tick(msg), default=_plain) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
