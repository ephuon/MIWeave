from __future__ import annotations

from pathlib import Path

import pytest

from mi.core.errors import MIError
from mi.core.executor import execute
from mi.core.validation import static_validate
from mi.operators.registry import build_default_registry
from tests.fixtures.cross_model import _config as _config


def test_named_model_reference_and_safety_neuron_pipeline_execute(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert static_validate(config, build_default_registry()) == []

    result = execute(config, config_path=tmp_path / "safety.yaml")
    scores = result.outputs["$steps.select.scores"].payload
    selection = result.outputs["$steps.select.selection"].payload
    generations = result.outputs["$steps.patch.generations"].payload

    assert scores["reference_model"] != scores["model"]
    assert scores["selected_unit_count"] == 2
    assert scores["token_occurrence_count"] == 1
    assert selection["layers"] == {"0": [0, 1]}
    assert generations["model_fingerprint"] == scores["reference_model"]
    assert generations["guide_model_fingerprint"] == scores["model"]
    assert generations["planlist_fingerprint"] is not None
    assert len(generations["rows"]) == 1
    assert generations["rows"][0]["return_index"] == 0
    assert len(generations["rows"][0]["generated_token_ids"]) == 2


def test_safety_neuron_pipeline_runs_on_transformers_llama(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.environment.model.backend = "transformers"
    config.environment.model.source = "builtin://tiny-llama"
    config.environment.models["dpo"].backend = "transformers"
    config.environment.models["dpo"].source = "builtin://tiny-llama"
    config.environment.tokenizer.source = "builtin://tiny-llama"
    config.environment.tokenizer.revision = "builtin-v1"
    config.steps[1].params["max_new_tokens"] = 1

    result = execute(config, config_path=tmp_path / "llama-safety.yaml")
    generations = result.outputs["$steps.patch.generations"].payload
    assert len(generations["rows"][0]["generated_token_ids"]) == 1


def test_preflight_rejects_named_model_with_different_tokenizer(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.environment.model.backend = "transformers"
    config.environment.model.source = "builtin://tiny-llama"
    config.environment.models["dpo"].backend = "transformers"
    config.environment.models["dpo"].source = "builtin://tiny-gpt2"
    with pytest.raises(MIError, match="shared tokenizer fingerprint"):
        execute(config, config_path=tmp_path / "tokenizer-mismatch.yaml")


def test_unknown_named_model_is_a_static_error(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.steps[0].inputs["model"] = "$env.models.missing"
    issues = static_validate(config, build_default_registry())
    assert any(issue.code == "MI-REF-003" for issue in issues)


def test_safety_params_reject_sampling_and_prompt_generation_fields(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.steps[1].params["temperature"] = 0.5
    issues = static_validate(config, build_default_registry())
    assert any(issue.code == "MI-PARAM-001" for issue in issues)

    config = _config(tmp_path)
    config.steps[0].params["max_new_tokens"] = 4
    issues = static_validate(config, build_default_registry())
    assert any(issue.code == "MI-PARAM-003" for issue in issues)
