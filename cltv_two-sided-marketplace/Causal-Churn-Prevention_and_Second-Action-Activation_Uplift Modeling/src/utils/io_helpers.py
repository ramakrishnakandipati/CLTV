"""Project paths, configuration loading and artifact serialization."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SIDES = ("guest", "host")


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Read config/config.yaml (``UPLIFT_CONFIG`` overrides the path)."""
    path = Path(os.environ.get("UPLIFT_CONFIG", ROOT / "config" / "config.yaml"))
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def output_dir(name: str) -> Path:
    """``outputs/<name>``, created on demand (``UPLIFT_OUTPUTS`` overrides the base)."""
    path = Path(os.environ.get("UPLIFT_OUTPUTS", ROOT / "outputs")) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def save_json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_jsonable), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
