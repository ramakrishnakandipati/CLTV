"""CUDA detection, VRAM reporting, AMP and deterministic seeding."""
from __future__ import annotations

import contextlib
import os
import random
from typing import Any, ContextManager

import numpy as np
import torch

from src.utils.config import load_config


def get_device() -> torch.device:
    """CUDA when available, otherwise CPU. ``VBB_DEVICE`` overrides the config."""
    prefer = os.environ.get("VBB_DEVICE", load_config()["device"]["prefer"])
    if prefer != "auto":
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def xgb_device() -> str:
    return "cuda" if get_device().type == "cuda" else "cpu"


def device_info() -> dict[str, Any]:
    """Active device, GPU name and memory use in MB."""
    device = get_device()
    info: dict[str, Any] = {"device": device.type, "torch_version": torch.__version__,
                            "gpu_name": None, "vram": None}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        info["gpu_name"] = torch.cuda.get_device_name()
        info["vram"] = {"total_mb": round(total / 2**20),
                        "used_mb_all_processes": round((total - free) / 2**20),
                        "allocated_mb_this_process": round(torch.cuda.memory_allocated() / 2**20, 1)}
    return info


def autocast() -> ContextManager[Any]:
    """bfloat16 autocast on CUDA, otherwise a no-op."""
    if (load_config()["device"]["mixed_precision"] and get_device().type == "cuda"
            and torch.cuda.is_bf16_supported()):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
