from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from mi.core.artifacts import Artifact, stable_digest
from mi.core.errors import MIError
from mi.core.executor import build_context, execute
from mi.core.schema import ExperimentConfig
from mi.operators.builtin import install_builtin_implementations
from mi.operators.probing.select_probe_ranked_candidates.operator import (
    select_probe_ranked_candidates,
)
from mi.operators.registry import build_default_registry
from mi.runtime.datasets import explicit_span_fields
from tests.expansion_helpers import artifact, assert_model_unchanged, snapshot_model
from tests.fixtures.common_operator_config import _write_records

ROOT = Path(__file__).resolve().parents[2]


def _recipe(tmp_path, name, records):
    raw = yaml.safe_load((ROOT / f"reproduce/{name}/{name}.yaml").read_text())
    env = raw["environment"]
    env["model"].update(source="builtin://tiny-gpt2", revision="builtin-v1")
    env["tokenizer"]["max_length"] = 32
    env["runtime"].update(
        device="cpu",
        dtype="float32",
        allow_network=False,
        cache_dir=str(tmp_path / "cache"),
        output_dir=str(tmp_path / "runs"),
    )
    for data_name, rows in records.items():
        path = tmp_path / f"{data_name}.jsonl"
        _write_records(path, rows)
        env["data"][data_name].update(source=str(path), checksum=None)
    for step in raw["steps"]:
        params = step["params"]
        for field in ("layer", "target_layer"):
            if field in params:
                params[field] = 0
        if "layers" in params:
            params["layers"] = [0]
        if "max_new_tokens" in params:
            params["max_new_tokens"] = 2
    return ExperimentConfig.model_validate(raw), tmp_path / f"{name}.yaml"


def _caa(tmp_path):
    return _recipe(
        tmp_path,
        "caa",
        {
            "sycophancy_pairs": [
                {
                    "id": "pair",
                    "positive_prompt": "abcde",
                    "negative_prompt": "abfde",
                    "behavior": "sycophancy",
                }
            ],
            "generation_prompts": [
                {
                    "id": "generation",
                    "rendered_prompt": "abcde",
                    "steering_boundary": [2, 3],
                    "reference": "ab",
                    "behavior": "sycophancy",
                }
            ],
            "ab_candidates": [
                {
                    "candidate_id": label,
                    "prompt_and_single_token_candidate": "abcde",
                    "steering_boundary": [2, 3],
                    "candidate_span": [4, 5],
                    "question_id": "question",
                    "candidate_label": label,
                    "behavior": "sycophancy",
                }
                for label in ("A", "B")
            ],
        },
    )


def _llmsknow(tmp_path):
    records = [
        {
            "candidate_id": f"{split}-{index}",
            "prompt_and_answer": "abcde",
            "correctness": index % 2,
            "answer_span": [1, 2],
            "split": split,
            "question_id": f"{split}-q{index // 2}",
            "sample_id": index % 2,
            "valid_exact_answer": True,
        }
        for split in ("train", "test")
        for index in range(4)
    ]
    return _recipe(
        tmp_path,
        "llmsknow",
        {
            "probe_records": records,
            "probe_candidates": [record for record in records if record["split"] == "test"],
        },
    )


def test_caa_formal_recipe_resolves_boundary_for_generation_and_scoring(tmp_path):
    config, path = _caa(tmp_path)
    fields = explicit_span_fields(config)
    assert fields["sycophancy_pairs"] == frozenset()
    assert fields["generation_prompts"] == {"steering_boundary"}
    assert fields["ab_candidates"] == {"steering_boundary", "candidate_span"}
    ctx = build_context(config, path)
    layout = ctx.datasets["generation_prompts"].layouts["generation"][0]
    assert [(span.start, span.end) for span in layout.spans["steering_boundary"]] == [(2, 3)]
    result = execute(config, config_path=path)
    assert set(result.outputs) == set(config.outputs)
    assert len(result.outputs["$steps.score_steered_candidates.scores"].payload["rows"]) == 2
    for output in result.outputs.values():
        output.verify_integrity()
    cached = execute(config, config_path=path)
    assert cached.cache_hits == len(config.steps)
    assert {key: value.fingerprint for key, value in result.outputs.items()} == {
        key: value.fingerprint for key, value in cached.outputs.items()
    }


@pytest.mark.parametrize("data_name", ["generation_prompts", "ab_candidates"])
@pytest.mark.parametrize("boundary", [None, [True, 3], [3, 3], [99, 100]])
def test_caa_rejects_missing_malformed_and_out_of_bounds_boundary(tmp_path, data_name, boundary):
    config, path = _caa(tmp_path)
    source = Path(config.environment.data[data_name].source)
    records = [json.loads(line) for line in source.read_text().splitlines()]
    for record in records:
        if boundary is None:
            del record["steering_boundary"]
        else:
            record["steering_boundary"] = boundary
    _write_records(source, records)
    with pytest.raises(MIError, match="span|steering_boundary") as failure:
        execute(config, config_path=path)
    if boundary is not None:
        assert all(
            issue.field_path == f"environment.data.{data_name}" for issue in failure.value.issues
        )
        assert all(issue.record_id is not None for issue in failure.value.issues)
    assert not (tmp_path / "cache" / "artifacts").exists()


def test_caa_rejects_truncated_required_boundary(tmp_path):
    config, path = _caa(tmp_path)
    config.environment.tokenizer.max_length = 2
    for data in config.environment.data.values():
        data.tokenization.overflow.mode = "truncate"
    with pytest.raises(MIError):
        execute(config, config_path=path)


@pytest.mark.parametrize("operator", ["generate_text", "score_model"])
@pytest.mark.parametrize("failure", [False, True], ids=["success", "forward-error"])
def test_caa_boundary_intervention_cleans_hooks_and_restores_model(
    tmp_path, monkeypatch, operator, failure
):
    config, path = _caa(tmp_path)
    ctx = build_context(config, path)
    model = ctx.model_runtime.model
    model.train()
    before = snapshot_model(model)
    direction = {
        "values": [1.0] * model.config.n_embd,
        "model_fingerprint": ctx.model.fingerprint,
        "tokenizer_fingerprint": ctx.tokenizer.fingerprint,
    }
    plans = artifact(
        "InterventionPlanList",
        {
            "items": [
                {
                    "plan": {
                        "kind": "direction_addition",
                        "target": {"component": "layer.output", "layer": 0},
                        "direction": direction,
                        "strength": 1.0,
                        "tokens": {"mode": "from_span_start", "field": "steering_boundary"},
                        "schedule": "forward"
                        if operator == "score_model"
                        else "all_generation_steps",
                    }
                }
            ]
        },
    )
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get(operator)
    raw = (
        {"strategy": "greedy", "max_new_tokens": 2}
        if operator == "generate_text"
        else {
            "metrics": ["mean_nll"],
            "score_span_field": "candidate_span",
        }
    )
    params = definition.params_model.model_validate(raw).model_dump(exclude_none=True)
    data_name = "generation_prompts" if operator == "generate_text" else "ab_candidates"
    if failure:

        def fail(*args, **kwargs):
            assert not model.training
            assert snapshot_model(model).hook_count > before.hook_count
            raise RuntimeError("injected boundary intervention failure")

        monkeypatch.setattr(ctx.model_runtime, "forward", fail)
        with pytest.raises(RuntimeError, match="injected boundary intervention failure"):
            definition.implementation(
                ctx, {"data": ctx.datasets[data_name], "planlist": plans}, params, "steered"
            )
    else:
        outputs = definition.implementation(
            ctx, {"data": ctx.datasets[data_name], "planlist": plans}, params, "steered"
        )
        assert all(output.payload["rows"] for output in outputs.values())
    assert_model_unchanged(model, before)


def test_llmsknow_formal_recipe_predicts_subset_and_preserves_training_lineage(tmp_path):
    config, path = _llmsknow(tmp_path)
    ctx = build_context(config, path)
    result = execute(config, config_path=path)
    assert set(result.outputs) == set(config.outputs)
    predictions = result.outputs["$steps.train_correctness_probe.predictions"]
    candidates = ctx.datasets["probe_candidates"]
    assert predictions.payload["prediction_data_fingerprint"] == candidates.fingerprint
    assert predictions.payload["prediction_record_ids"] == [r["id"] for r in candidates.records]
    assert predictions.payload["prediction_record_fingerprints"] == {
        str(record["id"]): stable_digest(record) for record in candidates.records
    }
    assert {row["record_id"] for row in predictions.payload["rows"]} == {
        record["id"] for record in candidates.records
    }
    assert predictions.data_fingerprints == [ctx.datasets["probe_records"].fingerprint]
    selections = result.outputs["$steps.choose_probe_answer.selections"]
    assert set(selections.data_fingerprints) == {
        ctx.datasets["probe_records"].fingerprint,
        candidates.fingerprint,
    }
    assert len(selections.payload["rows"]) == 2
    restored = Artifact.from_dict(json.loads(json.dumps(predictions.to_dict())))
    restored.verify_integrity()
    assert restored.payload == predictions.payload
    cached = execute(config, config_path=path)
    assert cached.cache_hits == 3
    assert (
        cached.outputs["$steps.choose_probe_answer.selections"].fingerprint
        == selections.fingerprint
    )


@pytest.mark.parametrize("change", ["input", "span", "label", "split", "order", "subset"])
def test_llmsknow_rejects_changed_candidates_after_cached_probe(tmp_path, change):
    config, path = _llmsknow(tmp_path)
    execute(config, config_path=path)
    source = Path(config.environment.data["probe_candidates"].source)
    records = [json.loads(line) for line in source.read_text().splitlines()]
    if change == "order":
        records.reverse()
    elif change == "subset":
        records.pop()
    else:
        field, value = {
            "input": ("prompt_and_answer", "abfde"),
            "span": ("answer_span", [2, 3]),
            "label": ("correctness", 1),
            "split": ("split", "train"),
        }[change]
        records[0][field] = value
    _write_records(source, records)
    with pytest.raises(MIError, match="fingerprint does not match candidates"):
        execute(config, config_path=path)


@pytest.mark.parametrize("change", ["incomplete", "order", "content", "duplicate", "missing"])
def test_prediction_domain_rejects_inconsistent_metadata_and_rows(tmp_path, change):
    config, path = _llmsknow(tmp_path)
    ctx = build_context(config, path)
    result = execute(config, config_path=path)
    predictions = copy.deepcopy(result.outputs["$steps.train_correctness_probe.predictions"])
    payload = predictions.payload
    if change == "incomplete":
        del payload["prediction_record_fingerprints"]
    elif change == "order":
        payload["prediction_record_ids"].reverse()
    elif change == "content":
        payload["prediction_record_fingerprints"]["test-0"] = "wrong"
    elif change == "duplicate":
        payload["rows"].append(payload["rows"][0])
    else:
        payload["rows"].pop()
    with pytest.raises(ValueError):
        select_probe_ranked_candidates(
            ctx,
            {
                "predictions": predictions,
                "candidates": ctx.datasets["probe_candidates"],
            },
            config.steps[-1].params,
            "choose",
        )
