from __future__ import annotations

import hashlib
import hmac
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from mi.runtime.context import ExecutionContext


DESCRIPTOR_FIELDS = {"path", "sha256", "dtype", "shape"}


def is_tensor_descriptor(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and DESCRIPTOR_FIELDS.issubset(value)
        and isinstance(value.get("path"), str)
        and str(value["path"]).endswith(".npy")
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_tensor_sidecar(descriptor: Any) -> np.ndarray:
    if not is_tensor_descriptor(descriptor):
        raise ValueError("invalid tensor sidecar descriptor")
    expected_hash = descriptor.get("sha256")
    expected_dtype = descriptor.get("dtype")
    expected_shape = descriptor.get("shape")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ValueError("tensor sidecar sha256 must be a 64-character string")
    if not isinstance(expected_dtype, str):
        raise ValueError("tensor sidecar dtype must be a string")
    if not isinstance(expected_shape, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in expected_shape
    ):
        raise ValueError("tensor sidecar shape must be non-negative integers")
    path = Path(descriptor["path"]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"tensor sidecar is unavailable: {path}")
    if not hmac.compare_digest(_sha256_file(path), expected_hash):
        raise ValueError("tensor sidecar sha256 does not match")
    array = np.load(path, allow_pickle=False)
    if array.dtype.hasobject:
        raise ValueError("tensor sidecar must contain a numeric array")
    if str(array.dtype) != expected_dtype:
        raise ValueError("tensor sidecar dtype does not match")
    if list(array.shape) != expected_shape:
        raise ValueError("tensor sidecar shape does not match")
    return array


def save_tensor_sidecar(
    context: ExecutionContext,
    value: torch.Tensor | np.ndarray | list[Any],
    *,
    dtype: str | None = None,
) -> dict[str, Any]:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if dtype is not None:
        array = array.astype(np.dtype(dtype), copy=False)
    if array.dtype.hasobject:
        raise ValueError("tensor sidecar requires a rectangular numeric array")
    array = np.ascontiguousarray(array)
    directory = context.cache_dir / "tensor-sidecars"
    directory.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".tensor-", suffix=".npy.incomplete", dir=directory
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
        digest = _sha256_file(temporary)
        destination = directory / f"{digest}.npy"
        if destination.exists():
            temporary.unlink()
        else:
            temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": str(destination.resolve()),
        "sha256": digest,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
    }
