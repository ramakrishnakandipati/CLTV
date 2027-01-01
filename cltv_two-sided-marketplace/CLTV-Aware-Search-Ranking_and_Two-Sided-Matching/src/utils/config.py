"""Configuration loading and canonical output paths."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict[str, Any]:
    """Read the YAML config (override the path with ``LTV_CONFIG``)."""
    file = Path(path or os.environ.get("LTV_CONFIG") or ROOT / "configs" / "config.yaml")
    with open(file, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def output_dir(name: str) -> Path:
    """Return ``outputs/<name>`` (override the base with ``LTV_OUTPUTS``), creating it."""
    path = Path(os.environ.get("LTV_OUTPUTS") or ROOT / "outputs") / name
    path.mkdir(parents=True, exist_ok=True)
    return path
