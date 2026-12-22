"""Evaluation tools. An error inside the brain must show up here as an error, not as the safe stop the car
would make of it on the road (brain/driver.py)."""
import os

os.environ.setdefault("FSD_STRICT", "1")
