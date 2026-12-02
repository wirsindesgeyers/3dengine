"""Kept for the benchmark docs: the downloader now lives in app.fetch_models.

    uv run python -m bench.fetch_weights --dry-run birefnet birefnet_lite
    (same as: uv run python -m app.fetch_models --dry-run birefnet birefnet_lite)
"""

from __future__ import annotations

import sys

from app.core.packs import MODELS as CATALOG  # noqa: F401 (re-exported for old scripts)
from app.fetch_models import main

if __name__ == "__main__":
    sys.exit(main())
