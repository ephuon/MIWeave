from __future__ import annotations

from pathlib import Path

from mi.core.executor import execute
from tests.fixtures.expansion_dag import _config


def test_expansion_statistics_execute_as_a_typed_dag(tmp_path: Path) -> None:
    result = execute(_config(tmp_path), config_path=tmp_path / "expansion.yaml")
    assert result.outputs["$steps.activations.outliers"].artifact_type == "ActivationOutlierTable"
    assert (
        result.outputs["$steps.attention_outliers.outliers"].artifact_type
        == "AttentionOutlierTable"
    )
    assert result.outputs["$steps.weights.outliers"].artifact_type == "WeightOutlierTable"
