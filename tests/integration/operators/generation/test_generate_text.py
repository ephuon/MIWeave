from __future__ import annotations

from pathlib import Path

from mi.core.executor import execute
from tests.fixtures.common_operator_config import _config


def test_sampling_is_record_stable_and_supports_multiple_returns(
    tmp_path: Path,
) -> None:
    params: dict[str, object] = {
        "strategy": "sample",
        "max_new_tokens": 3,
        "stop_on_eos": False,
        "temperature": 0.7,
        "top_k": 8,
        "top_p": 0.8,
        "frequency_penalty": 0.2,
        "num_return_sequences": 2,
    }
    first_config = _config(
        tmp_path / "first",
        operator="generate_text",
        params=params,
        outputs=["$steps.method.generations"],
    )
    second_config = first_config.model_copy(deep=True)
    second_config.environment.runtime.cache_dir = str(tmp_path / "second" / "cache")
    second_config.environment.runtime.output_dir = str(tmp_path / "second" / "runs")
    first = execute(first_config, config_path=tmp_path / "first" / "sample.yaml")
    second = execute(second_config, config_path=tmp_path / "second" / "sample.yaml")
    first_rows = first.outputs["$steps.method.generations"].payload["rows"]
    second_rows = second.outputs["$steps.method.generations"].payload["rows"]
    assert first_rows == second_rows
    assert [row["return_index"] for row in first_rows] == [0, 1]
    assert all(len(row["generated_token_ids"]) == 3 for row in first_rows)


def test_llama_greedy_generation_runs_with_kv_cache(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        operator="generate_text",
        params={
            "strategy": "greedy",
            "max_new_tokens": 2,
            "stop_on_eos": False,
        },
        outputs=["$steps.method.generations"],
    )
    config.environment.model.source = "builtin://tiny-llama"
    result = execute(config, config_path=tmp_path / "llama-generation.yaml")
    row = result.outputs["$steps.method.generations"].payload["rows"][0]
    assert len(row["generated_token_ids"]) == 2
    assert row["finish_reason"] == "length"


def test_generation_trace_is_persisted_with_model_provenance(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        operator="generate_text",
        params={
            "strategy": "greedy",
            "max_new_tokens": 1,
            "stop_on_eos": False,
            "emit_trace": True,
        },
        outputs=["$steps.method.trace"],
    )
    result = execute(config, config_path=tmp_path / "trace.yaml")
    trace = result.outputs["$steps.method.trace"]
    assert trace.model_fingerprint
    assert trace.tokenizer_fingerprint
    assert trace.payload["rows"][0]["prompt_token_ids"]
    assert trace.payload["rows"][0]["first_step_logits"]
