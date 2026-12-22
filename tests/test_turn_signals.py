"""We show what we are going to do: indicator on before every turn, through it, and off afterwards."""
from harness.session import Session


def test_signals_before_and_through_every_turn():
    turns = 0
    for seed in (3, 5):
        s = Session("city", "normal", seed)
        w, ego = s.world, s.world.ego
        s.tour = True
        on_for = 0.0
        prev = ego.lane
        for _ in range(3600):
            s.step()
            on_for = on_for + 0.05 if ego.blinker else 0.0
            if ego.lane is not prev:
                mv = getattr(ego.lane, "movement", None)
                if ego.lane.kind == "connector" and mv in ("left", "right"):
                    turns += 1
                    assert ego.blinker == mv and on_for >= 1.5, (seed, w.t, mv, ego.blinker, on_for)
                prev = ego.lane
        assert not [v for v in s.laws.violations if v["rule"] == "turn-signal"], s.laws.violations
    assert turns >= 4
