from __future__ import annotations

import os

import torch

try:
    from transformers.utils import is_torch_npu_available as _transformers_npu_available
except ImportError:  # Transformers 4.28 used by the locked DoLa reproduction

    def is_torch_npu_available() -> bool:
        try:
            __import__("torch_npu")
        except ImportError:
            return False
        npu = getattr(torch, "npu", None)
        return npu is not None and bool(npu.is_available())
else:
    is_torch_npu_available = _transformers_npu_available


def resolve_device(value: str) -> torch.device:
    local_device = os.environ.get("MI_LOCAL_DEVICE")
    if local_device is not None and (value == "auto" or value == local_device.split(":", 1)[0]):
        return torch.device(local_device)
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        if is_torch_npu_available():
            return torch.device("npu")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if value.startswith("npu") and not is_torch_npu_available():
        raise ValueError("Ascend NPU requires a compatible torch_npu installation and device")
    return torch.device(value)


def resolve_dtype(value: str) -> torch.dtype:
    return {
        "auto": torch.float32,
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[value]
