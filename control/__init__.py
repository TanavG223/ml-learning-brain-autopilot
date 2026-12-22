"""Shadow mode: our planner rides along on a recorded human drive and we write down what it *would* have done.

Nothing in this package (or in hardware/) can move a car. There is no message builder, no socket, no device handle and
no "send" — commands end up in a table and nowhere else (tests/test_shadow_mode.py reads the source to keep it so).
"""
