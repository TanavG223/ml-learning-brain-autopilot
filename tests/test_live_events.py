"""Live stream must never lose a collision event, even when the server drops snapshots for a slow client.

Regression test: Session.state_json() clears world.events and SimRunner._emit() may drop the
whole snapshot when the client queue is > 20 deep; the dropped events must be carried to the next one.
"""
import asyncio
import json

import pytest

from server.app import SimRunner, dumps
from harness.session import Session



def test_collision_event_survives_slow_client():
    async def main():
        r = SimRunner(asyncio.get_running_loop())
        r.sess = s = Session("city", "off", 11)
        w = s.world
        for _ in range(5):
            s.step()
        for _ in range(25):  # a slow client: 25 snapshots already queued
            r._emit(dumps(s.state_json()), True)
        await asyncio.sleep(0.02)
        o = next(v for v in w.vehicles.values() if not v.is_ego)
        o.scripted = True
        o.lane, o.s, o.v, o.d = w.ego.lane, w.ego.s + 1.0, 0.0, 0.0
        o.update_pose()
        s.step()
        assert w.ego_collisions
        for _ in range(3):
            r._emit(dumps(s.state_json()), True)
            await asyncio.sleep(0.02)
            s.step()
        got = []
        while not r.out.empty():
            got += [e for e in json.loads(r.out.get_nowait()).get("events", []) if e["kind"] == "collision"]
        return got
    assert asyncio.run(main()), "collision event never reached the client"
