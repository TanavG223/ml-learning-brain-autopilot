"""The vectorised lane index gives what looking up every point one by one gives."""
import math

import numpy as np

from eval.audit import LaneIndex
from sim.world import World


def test_lane_index_matches_point_by_point():
    lanes = World("city", "off", 1).map.lanes
    ix = LaneIndex(lanes)
    k = 0
    for i, ln in enumerate(lanes.values()):
        n = max(2, int(math.ceil(ln.poly.length / 1.0)) + 1)
        for s in np.linspace(0.0, ln.poly.length, n):
            x, y, h = ln.poly.at(float(s))
            assert (ix.P[k, 0], ix.P[k, 1], ix.H[k], ix.L[k], ix.W[k]) == (x, y, h, i, ln.width)
            k += 1
    assert k == len(ix.P)
    cells = {}
    for j, (x, y) in enumerate(ix.P):
        cells.setdefault((int(x // 6.0), int(y // 6.0)), []).append(j)
    assert cells.keys() == ix.grid.keys()
    assert all(cells[c] == ix.grid[c].tolist() for c in cells)
