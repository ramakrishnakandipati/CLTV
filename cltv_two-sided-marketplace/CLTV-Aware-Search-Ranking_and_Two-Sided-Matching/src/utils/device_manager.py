"""Central CUDA -> MPS -> CPU device selection, memory reporting and AMP helpers."""
from __future__ import annotations

import contextlib
import os
import random
from typing import Any, ContextManager

import numpy as np
import torch


def get_device(prefer: str = "auto") -> torch.device:
    """Pick the compute device. ``LTV_DEVICE`` overrides ``prefer``."""
    prefer = os.environ.get("LTV_DEVICE", prefer)
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def xgb_device() -> str:
    """Device string for XGBoost (it has no MPS backend)."""
    return "cuda" if get_device().type == "cuda" else "cpu"


def device_info() -> dict[str, Any]:
    """Active device, GPU name and memory usage in MB."""
    device = get_device()
    info: dict[str, Any] = {"device": str(device), "torch_version": torch.__version__, "gpu_name": None, "vram": None}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["vram"] = {
            "total_mb": round(total / 2**20),
            "used_mb_all_processes": round((total - free) / 2**20),
            "allocated_mb_this_process": round(torch.cuda.memory_allocated(device) / 2**20, 1),
        }
    return info


def autocast(enabled: bool = True) -> ContextManager[Any]:
    """bfloat16 autocast on CUDA, a no-op elsewhere."""
    if enabled and get_device().type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
