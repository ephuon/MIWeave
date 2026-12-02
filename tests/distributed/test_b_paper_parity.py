from __future__ import annotations

import json
from pathlib import Path

import pytest

from mi.core.executor import execute
from mi.core.schema import ExperimentConfig
from tests.integration.test_safety_neuron_operators import _config as safety_config


def _parallel_copy(config: ExperimentConfig, tmp_path: Path) -> ExperimentConfig:
    value = config.model_dump(mode="json")
    value["environment"]["runtime"]["parallel"] = {
        "mode": "data_parallel",
        "devices": ["cpu:0", "cpu:1"],
    }
    value["environment"]["runtime"]["cache_dir"] = str(tmp_path / "parallel-cache")
    value["environment"]["runtime"]["output_dir"] = str(tmp_path / "parallel-runs")
    return ExperimentConfig.model_validate(value, strict=True)


def test_safety_neuron_sufficient_statistics_and_patch_parity(tmp_path: Path) -> None:
    single_config = safety_config(tmp_path)
    data_path = Path(single_config.environment.data["prompts"].source)
    data_path.write_text(
        "".join(
            json.dumps({"id": f"prompt-{index}", "input": text}) + "\n"
            for index, text in enumerate(("safe prompt", "helpful answer", "be kind", "hello"))
        ),
        encoding="utf-8",
    )
    single = execute(single_config, config_path=tmp_path / "safety-single.yaml")
    distributed = execute(
        _parallel_copy(single_config, tmp_path),
        config_path=tmp_path / "safety-parallel.yaml",
    )
    single_scores = single.outputs["$steps.select.scores"].payload
    distributed_scores = distributed.outputs["$steps.select.scores"].payload
    assert distributed_scores["token_occurrence_count"] == single_scores[
        "token_occurrence_count"
    ]
    assert distributed_scores["selected_unit_count"] == single_scores["selected_unit_count"]
    assert distributed.outputs["$steps.select.selection"].payload == single.outputs[
        "$steps.select.selection"
    ].payload
    assert distributed.outputs["$steps.patch.generations"].payload == single.outputs[
        "$steps.patch.generations"
    ].payload
    for left, right in zip(
        distributed_scores["rows"], single_scores["rows"], strict=True
    ):
        assert left["layer"] == right["layer"]
        assert left["neuron"] == right["neuron"]
        assert left["selected"] == right["selected"]
        assert left["rms_change"] == pytest.approx(right["rms_change"], rel=1e-5, abs=1e-6)
