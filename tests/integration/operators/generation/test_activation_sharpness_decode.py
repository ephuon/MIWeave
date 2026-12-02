from __future__ import annotations

import math

import pytest

from mi.operators.expansion import (
    activation_sharpness_decode,
)
from mi.operators.shared import runtime as shared_runtime
from tests.expansion_helpers import (
    assert_model_unchanged,
    dataset,
    snapshot_model,
)
from tests.fixtures.generation import context as _context

context = _context


def _sharpness_params(task: str, **overrides):
    base = {
        "task": task,
        "info_layer": 0,
        "projection": "raw_model_output_head",
        "prompt_scope": "all_valid",
        "sharpness_scope": "prompt_only" if task == "generate" else "joint_teacher_forced",
        "sharpness": "prompt_position_entropy",
        "alpha": 0.5,
        "relative_top": 0.1,
        "base_method": "mature",
        "premature_layers": [],
        "mature_layer": "final",
        "dola_divergence": "jsd",
        "generation": {"max_new_tokens": 2, "decoding": "greedy"} if task == "generate" else None,
        "scoring": {"normalization": "log_softmax"} if task == "score_candidates" else None,
    }
    base.update(overrides)
    return base


def test_activation_sharpness_generate_returns_finite_diagnostics(context) -> None:
    before = snapshot_model(context.model.model)
    result = activation_sharpness_decode(
        context,
        {"data": context.datasets["records"]},
        _sharpness_params("generate"),
        "sharp-generate",
    )
    row = result["diagnostics"].payload["rows"][0]
    assert math.isfinite(row["entropy_mean"]) and result["generations"].payload["rows"]
    assert_model_unchanged(context.model.model, before)


def test_activation_sharpness_scores_candidate_specific_joint_entropy(context) -> None:
    data = dataset(
        context, [{"id": "a", "input": "alpha", "candidates": [" x", " much longer candidate"]}]
    )
    rows = activation_sharpness_decode(
        context, {"data": data}, _sharpness_params("score_candidates"), "sharp-score"
    )["candidate_scores"].payload["rows"]
    assert rows[0]["joint_token_count"] != rows[1]["joint_token_count"]
    assert rows[0]["sharpness_penalty"] != rows[1]["sharpness_penalty"]


def test_activation_sharpness_rejects_empty_candidates(context) -> None:
    data = dataset(context, [{"id": "a", "input": "alpha", "candidates": []}])
    with pytest.raises(ValueError, match="non-empty"):
        activation_sharpness_decode(
            context, {"data": data}, _sharpness_params("score_candidates"), "bad-candidates"
        )


def test_activation_sharpness_failure_restores_model_mode(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    runtime = shared_runtime._runtime(context, {})
    original = runtime.forward

    def fail(*args, **kwargs):
        raise RuntimeError("injected sharpness failure")

    monkeypatch.setattr(runtime, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        activation_sharpness_decode(
            context,
            {"data": context.datasets["records"]},
            _sharpness_params("generate"),
            "fail-sharp",
        )
    monkeypatch.setattr(runtime, "forward", original)
    assert_model_unchanged(context.model.model, before)


def test_activation_sharpness_raw_projection_does_not_call_final_norm(context, monkeypatch) -> None:
    runtime = shared_runtime._runtime(context, {})

    def forbidden(_hidden):
        raise AssertionError("raw_model_output_head must not apply final norm")

    monkeypatch.setattr(runtime.adapter, "final_norm", forbidden)
    result = activation_sharpness_decode(
        context,
        {"data": context.datasets["records"]},
        _sharpness_params("generate"),
        "sharp-raw-head",
    )
    assert result["generations"].payload["rows"]
