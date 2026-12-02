"""The free-RAM floor of the worker manager depends on whatever else runs on the test machine.
Tests that exercise it pass min_system_free_mb explicitly."""

import os

os.environ.setdefault("HARNESS_MIN_FREE_MB", "0")
