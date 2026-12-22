"""Tests never touch the real 2nd-brain vault: a throwaway DB, and beliefs read as their priors."""
import os
import tempfile

os.environ.setdefault("FSD_BRAIN2_DB", os.path.join(tempfile.mkdtemp(prefix="brain2_test_"), "b.sqlite"))
os.environ.setdefault("FSD_BRAIN2_READ", "0")
os.environ.setdefault("FSD_STRICT", "1")  # an error in the brain fails the test instead of ending in a safe stop
