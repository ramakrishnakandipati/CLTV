"""CUDA detection and verification for PyTorch and XGBoost, with CPU fallback.

Run ``python -m src.utils.gpu_check`` to print the diagnostics.
"""
from __future__ import annotations

import os
import random
from functools import lru_cache
from typing import Any

import numpy as np
import torch
import xgboost as xgb

from src.utils.io_helpers import load_config, output_dir, save_json
from src.utils.logger import get_logger


def get_device() -> torch.device:
    """CUDA when available, otherwise CPU. ``UPLIFT_DEVICE`` overrides the config."""
    prefer = os.environ.get("UPLIFT_DEVICE", load_config()["device"]["prefer"])
    if prefer != "auto":
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def xgb_train_device() -> str:
    """``cuda`` only if XGBoost can really train there (probed with a tiny fit)."""
    if get_device().type != "cuda":
        return "cpu"
    try:
        x = np.random.default_rng(0).random((64, 3), dtype=np.float32)
        booster = xgb.train({"device": "cuda", "tree_method": "hist", "verbosity": 0},
                            xgb.DMatrix(x, label=x[:, 0]), 2)
        return "cuda" if '"device":"cuda' in booster.save_config() else "cpu"
    except xgb.core.XGBoostError:
        return "cpu"


def device_info() -> dict[str, Any]:
    """Active device, library versions and GPU memory in MB."""
    device = get_device()
    info: dict[str, Any] = {"device": device.type, "cuda_available": torch.cuda.is_available(),
                            "torch_version": torch.__version__, "xgboost_version": xgb.__version__,
                            "gpu_name": None, "vram": None}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        info["gpu_name"] = torch.cuda.get_device_name()
        info["vram"] = {"total_mb": round(total / 2**20),
                        "used_mb_all_processes": round((total - free) / 2**20),
                        "allocated_mb_this_process": round(torch.cuda.memory_allocated() / 2**20, 1)}
    return info


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    log = get_logger("gpu_check")
    info = device_info() | {"xgboost_train_device": xgb_train_device()}
    if info["device"] == "cuda":
        log.info("HARDWARE MODE: CUDA (%s, XGBoost on %s)", info["gpu_name"], info["xgboost_train_device"],
                 extra={"data": info})
    else:
        log.warning("HARDWARE MODE: CPU fallback (CUDA unavailable or disabled)", extra={"data": info})
    save_json(info, output_dir("metrics") / "gpu_diagnostics.json")


if __name__ == "__main__":
    main()
