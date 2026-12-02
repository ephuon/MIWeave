from types import SimpleNamespace

import torch

from mi.operators.editing._shared import _linear_solve_dtype


def test_npu_linear_solves_use_supported_float32_dtype() -> None:
    runtime = SimpleNamespace(device=SimpleNamespace(type="npu"))
    assert _linear_solve_dtype(runtime) == torch.float32  # type: ignore[arg-type]
