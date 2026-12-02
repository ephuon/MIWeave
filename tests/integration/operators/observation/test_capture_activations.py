from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mi.core.executor import execute
from mi.operators.observation.capture_activations.operator import capture_activations
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_context
from tests.fixtures.common_operator_config import _config as _config
from tests.fixtures.common_operator_config import _write_records as _write_records


def test_activation_diagnostics_use_npy_sidecar_instead_of_json_vectors(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        operator="capture_activations",
        params={
            "components": ["layer.output"],
            "layers": [0],
            "tokens": {"mode": "last"},
            "emit_diagnostics": True,
        },
        outputs=["$steps.method.diagnostics"],
    )
    result = execute(config, config_path=tmp_path / "activation-diagnostics.yaml")
    payload = result.outputs["$steps.method.diagnostics"].payload
    assert "vector" not in payload["row_index"][0]
    descriptor = payload["activations"]
    path = Path(descriptor["path"])
    assert path.is_file()
    array = np.load(path, allow_pickle=False)
    assert list(array.shape) == descriptor["shape"]
    assert str(array.dtype) == "float32"


def test_capture_rejects_misaligned_annotations_and_restores_state(tmp_path) -> None:
    context = toy_context(tmp_path)
    data = context.datasets["records"]
    data.records[0]["annotation"] = []
    context.model_runtime.model.train()
    before = snapshot_model(context.model_runtime.model)
    with pytest.raises(ValueError, match="token annotation annotation must align"):
        capture_activations(
            context,
            {"data": data},
            {"components": ["layer.output"], "layers": [0], "token_annotations": ["annotation"]},
            "bad-annotation",
        )
    assert_model_unchanged(context.model_runtime.model, before)
