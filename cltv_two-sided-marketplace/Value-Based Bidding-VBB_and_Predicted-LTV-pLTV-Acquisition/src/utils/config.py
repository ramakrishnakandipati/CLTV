"""Configuration loading and project paths."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Read config/config.yaml (``VBB_CONFIG`` overrides the path)."""
    path = Path(os.environ.get("VBB_CONFIG", ROOT / "config" / "config.yaml"))
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def output_dir(name: str) -> Path:
    """``outputs/<name>``, created on demand (``VBB_OUTPUTS`` overrides the base)."""
    path = Path(os.environ.get("VBB_OUTPUTS", ROOT / "outputs")) / name
    path.mkdir(parents=True, exist_ok=True)
    return path
