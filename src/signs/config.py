"""Project root and config.yaml loader (SIGNS_ROOT overrides the root, e.g. inside Docker)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("SIGNS_ROOT", Path(__file__).resolve().parents[2]))


@lru_cache(maxsize=1)
def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text())
