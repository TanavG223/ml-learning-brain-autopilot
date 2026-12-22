"""For tests that set a scene up in the simulation and then ask the brain about it.

The brain never sees the simulation's objects: it sees the sensor frame the car would send it. A test that
moves things about in the simulation has to send that frame again before asking the brain anything —
these do it, through the same link the car uses (sim.bus -> brain.world)."""
from brain.hdmap import HDMap
from brain.world import WorldModel
from sim import bus


def _frame(w, ids):
    with w.perceived_view(ids):
        return bus.sense(w, ids)


def sync(s):
    """Session (in-process brain): let the brain see the simulation as it stands now -> the brain's world."""
    w = s.world
    ids = s.rig.update(w) if s.perception == "cameras" else None
    bw = s.brain._b.world
    bw.update(_frame(w, ids))
    return bw


def brain_world(w, ids=None):
    """A bare simulated World -> the world model a brain would build from one sensor frame of it."""
    h = bus.hello(w)
    bw = WorldModel(HDMap(h["map"]), h["multilevel"], h["elevated"])
    bw.update(_frame(w, ids))
    return bw
