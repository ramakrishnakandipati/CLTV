"""Structured JSON file logging plus readable console logging."""
from __future__ import annotations

import json
import logging
import sys
import time

from src.utils.config import output_dir


class JsonFormatter(logging.Formatter):
    """One JSON object per line; ``extra={"data": {...}}`` is merged in."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "data", {}))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str, filename: str = "training.log") -> logging.Logger:
    """Logger writing JSON to ``outputs/logs/<filename>`` and text to stderr."""
    logger = logging.getLogger(f"{name}:{filename}")
    if not logger.handlers:
        file_handler = logging.FileHandler(output_dir("logs") / filename, encoding="utf-8")
        file_handler.setFormatter(JsonFormatter())
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(file_handler)
        logger.addHandler(console)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
