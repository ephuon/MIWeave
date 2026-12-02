from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mi.core.executor import build_context
from mi.core.tensor_sidecars import load_tensor_sidecar, save_tensor_sidecar
from tests.fixtures.common_operator_config import _config as _config
from tests.fixtures.common_operator_config import _write_records as _write_records


def test_tensor_sidecar_loader_rejects_tampering(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        operator="score_model",
        params={"metrics": ["mean_nll"]},
        outputs=["$steps.method.scores"],
    )
    context = build_context(config, tmp_path / "tampered-sidecar.yaml")
    descriptor = save_tensor_sidecar(context, torch.tensor([1.0]), dtype="float32")
    wrong_shape = {**descriptor, "shape": [2]}
    with pytest.raises(ValueError, match="shape does not match"):
        load_tensor_sidecar(wrong_shape)
    wrong_dtype = {**descriptor, "dtype": "float64"}
    with pytest.raises(ValueError, match="dtype does not match"):
        load_tensor_sidecar(wrong_dtype)
    path = Path(descriptor["path"])
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)

    with pytest.raises(ValueError, match="sha256 does not match"):
        load_tensor_sidecar(descriptor)
