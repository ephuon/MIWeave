from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mi.core.executor import execute
from mi.operators.observation.compute_activation_second_moment.operator import (
    compute_activation_second_moment,
)
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_context
from tests.fixtures.common_operator_config import _config as _config
from tests.fixtures.common_operator_config import _write_records as _write_records


def test_transformers_second_moment_is_finite_and_symmetric(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        operator="compute_activation_second_moment",
        params={
            "component": "mlp.post_activation",
            "layer": 0,
            "sample_mode": "first",
        },
        outputs=["$steps.method.moment"],
    )
    result = execute(config, config_path=tmp_path / "moment.yaml")
    payload = result.outputs["$steps.method.moment"].payload
    matrix = torch.tensor(payload["matrix"])
    assert payload["token_count"] > 0
    assert torch.isfinite(matrix).all()
    assert torch.allclose(matrix, matrix.T, atol=1e-6)


def test_second_moment_rejects_empty_capture_and_restores_state(tmp_path) -> None:
    context = toy_context(tmp_path)
    data = context.datasets["records"]
    data.records.clear()
    context.model_runtime.model.train()
    before = snapshot_model(context.model_runtime.model)
    with pytest.raises(ValueError, match="at least one activation vector"):
        compute_activation_second_moment(
            context,
            {"data": data},
            {"component": "mlp.post_activation", "layer": 0},
            "empty-moment",
        )
    assert_model_unchanged(context.model_runtime.model, before)
