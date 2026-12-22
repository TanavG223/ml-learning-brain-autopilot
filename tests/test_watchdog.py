"""Watchdog frame logic on synthetic state frames (no server needed)."""
import json

from eval.watchdog import Watch


def _frame(t, ex, agents, collisions=0, events=()):
    return {"type": "state", "t": t, "ego": {"x": ex, "y": 0.0, "h": 0.0, "v": 10.0, "a": 0.0, "l": 4.7, "w": 1.9,
                                              "lane": "L"},
            "agents": agents, "plan": {"reason": "test"}, "metrics": {"collisions": collisions},
            "events": list(events)}


def test_overlap_without_report_is_missed(tmp_path):
    w = Watch(tmp_path)
    car = [7, "car", 3.0, 0.0, 0.0, 0.0, 4.6, 1.85, ""]  # overlaps the ego by ~1.65 m
    w.on_state(_frame(0.0, -10.0, [car]))
    for k in range(1, 6):
        w.on_state(_frame(0.05 * k, 0.0 + 0.5 * k * 0, [car]))
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "incidents.jsonl").read_text().splitlines()]
    assert "teleport" in kinds
    assert "missed_collision" in kinds


def test_reported_overlap_is_overlap(tmp_path):
    w = Watch(tmp_path)
    car = [7, "car", 3.0, 0.0, 0.0, 0.0, 4.6, 1.85, "crashed"]
    w.on_state(_frame(0.0, 0.0, []))
    w.on_state(_frame(0.05, 0.0, [car], collisions=1,
                      events=[{"t": 0.05, "kind": "collision", "text": "COLLISION with car #7"}]))
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "incidents.jsonl").read_text().splitlines()]
    assert "sim_collision" in kinds and "overlap" in kinds and "missed_collision" not in kinds
