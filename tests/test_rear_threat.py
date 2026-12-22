"""A follower in our lane is trusted to stop — unless what we can see says it cannot / will not."""
from types import SimpleNamespace as NS

from planner.predict import rear_threat


def _ego(v):
    return NS(v=v, length=4.7)


def _car(v, a=0.0):
    return NS(v=v, vx=v, vy=0.0, a=a, length=4.6)


def test_normal_follower_is_not_a_threat():
    # 2 m/s faster, 25 m back, not braking yet: an attentive driver handles that easily
    assert not rear_threat(_car(22.0), _ego(20.0), -30.0)


def test_follower_reacting_late_to_our_braking_is_not_a_threat():
    # we brake from 23 to 16 m/s; follower at 23 m/s, 35 m back, has not reacted yet — normal
    assert not rear_threat(_car(23.0), _ego(16.0), -40.0)


def test_fast_closer_not_braking_is_a_threat():
    # 7.5 m/s faster, ~11 m gap (1.5 s to impact), no braking at all — the exam truck that rear-ended us.
    # (At ~19 m gap an attentive driver could still stop with ordinary braking, so that is not yet a threat.)
    assert rear_threat(_car(33.9), _ego(26.4), -16.0)
    assert not rear_threat(_car(33.9), _ego(26.4), -24.0)


def test_braking_follower_that_can_stop_is_not_a_threat():
    assert not rear_threat(_car(30.0, a=-5.0), _ego(22.0), -20.0)
