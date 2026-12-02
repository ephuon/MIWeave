from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mi.core.executor import execute
from mi.core.schema import ExperimentConfig
from mi.core.tensor_sidecars import is_tensor_descriptor, load_tensor_sidecar
from mi.core.validation import load_config

GOLDEN_AB_CONFIGS = (
    "context.yaml",
    "dola.yaml",
    "causal_tracing.yaml",
    "actadd.yaml",
    "knowledge_neurons.yaml",
    "sneuron.yaml",
    "memit.yaml",
)


def _runtime_copy(
    config: ExperimentConfig, tmp_path: Path, *, parallel: bool
) -> ExperimentConfig:
    value = config.model_dump(mode="json")
    runtime = value["environment"]["runtime"]
    runtime["device"] = "cpu"
    runtime["dtype"] = "float32"
    runtime["cache_dir"] = str(tmp_path / ("parallel-cache" if parallel else "single-cache"))
    runtime["output_dir"] = str(tmp_path / ("parallel-runs" if parallel else "single-runs"))
    if parallel:
        runtime["parallel"] = {
            "mode": "data_parallel",
            "devices": ["cpu:0", "cpu:1"],
        }
    return ExperimentConfig.model_validate(value, strict=True)


def _assert_payload_close(left: Any, right: Any, path: str = "payload") -> None:
    if is_tensor_descriptor(left) or is_tensor_descriptor(right):
        assert is_tensor_descriptor(left) and is_tensor_descriptor(right), path
        np.testing.assert_allclose(
            load_tensor_sidecar(left),
            load_tensor_sidecar(right),
            rtol=1e-5,
            atol=1e-6,
            err_msg=path,
        )
    elif isinstance(left, float) and isinstance(right, int | float):
        assert left == pytest.approx(right, rel=1e-5, abs=1e-6), path
    elif isinstance(left, dict) and isinstance(right, dict):
        assert set(left) == set(right)
        for key in left:
            _assert_payload_close(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, list) and isinstance(right, list):
        assert len(left) == len(right)
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            _assert_payload_close(left_item, right_item, f"{path}[{index}]")
    else:
        assert left == right, path


@pytest.mark.parametrize("filename", GOLDEN_AB_CONFIGS, ids=lambda value: Path(value).stem)
def test_ab_golden_full_dag_one_vs_two_process_parity(
    tmp_path: Path, filename: str
) -> None:
    config_path = Path("tests/golden") / filename
    config, issues = load_config(config_path)
    assert not issues
    assert config is not None
    if filename == "memit.yaml":
        config.outputs = [
            "$steps.moment0.moment",
            "$steps.moment1.moment",
            *config.outputs,
        ]
    single = execute(
        _runtime_copy(config, tmp_path, parallel=False), config_path=config_path
    )
    distributed = execute(
        _runtime_copy(config, tmp_path, parallel=True), config_path=config_path
    )
    assert set(distributed.outputs) == set(single.outputs)
    for name in single.outputs:
        assert distributed.outputs[name].artifact_type == single.outputs[name].artifact_type
        _assert_payload_close(distributed.outputs[name].payload, single.outputs[name].payload)
