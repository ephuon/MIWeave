from __future__ import annotations

import math

import pytest
import torch

from mi.core.artifacts import Artifact
from mi.operators.evaluation.score_activation_replacements import operator as expansion
from mi.operators.evaluation.score_activation_replacements.operator import (
    score_activation_replacements,
)
from mi.operators.shared import runtime as shared_runtime
from tests.expansion_helpers import (
    artifact,
    assert_model_unchanged,
    snapshot_model,
)
from tests.fixtures.generation import context as _context

context = _context


def _replacements(context, **overrides) -> Artifact:
    payload = {
        "model_fingerprint": context.model.fingerprint,
        "tokenizer_fingerprint": context.tokenizer.fingerprint,
        "replacement_set_fingerprint": "replacement-fixture",
        "targets": [
            {
                "layer": 0,
                "token_selector": {"mode": "max_abs_token", "skip_if_first": False},
                "features": [{"feature_index": 0, "reference_value": 3.0}],
            }
        ],
    }
    payload.update(overrides)
    return artifact("ActivationReplacementSet", payload)


@pytest.mark.parametrize("replacement", ["zero", "reference"])
def test_score_activation_replacements_scores_and_cleans_up(context, replacement) -> None:
    before = snapshot_model(context.model.model)
    result = score_activation_replacements(
        context,
        {"data": context.datasets["records"], "replacements": _replacements(context)},
        {"replacement": replacement, "metrics": ["mean_nll", "perplexity"], "group_by": None},
        f"replace-{replacement}",
    )
    row = result["scores"].payload["rows"][0]
    assert row["token_count"] > 0 and row["perplexity"] == pytest.approx(math.exp(row["mean_nll"]))
    assert result["planlist"].payload["items"][0]["plan"]["replacement"] == replacement
    assert_model_unchanged(context.model.model, before)


def test_score_activation_replacements_promotes_logits_to_fp32(
    context, monkeypatch
) -> None:
    runtime = shared_runtime._runtime(context, {})
    original_forward = runtime.forward
    original_cross_entropy = expansion.F.cross_entropy
    observed_dtypes = []

    def low_precision_forward(*args, **kwargs):
        output = original_forward(*args, **kwargs)
        output.logits = output.logits.to(torch.float16)
        return output

    def checked_cross_entropy(logits, targets, **kwargs):
        observed_dtypes.append(logits.dtype)
        return original_cross_entropy(logits, targets, **kwargs)

    monkeypatch.setattr(runtime, "forward", low_precision_forward)
    monkeypatch.setattr(expansion.F, "cross_entropy", checked_cross_entropy)
    score_activation_replacements(
        context,
        {"data": context.datasets["records"], "replacements": _replacements(context)},
        {"replacement": "zero", "metrics": ["mean_nll"], "group_by": None},
        "replace-fp32-loss",
    )

    assert observed_dtypes == [torch.float32]


def test_score_activation_replacements_rejects_duplicate_features(context) -> None:
    bad = _replacements(context)
    bad.payload["targets"][0]["features"].append({"feature_index": 0, "reference_value": 1.0})
    with pytest.raises(ValueError, match="duplicate feature"):
        score_activation_replacements(
            context,
            {"data": context.datasets["records"], "replacements": bad},
            {"replacement": "zero", "metrics": ["mean_nll"], "group_by": None},
            "bad",
        )


def test_score_activation_replacements_rejects_wrong_tokenizer(context) -> None:
    bad = _replacements(context)
    bad.payload["tokenizer_fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="tokenizer"):
        score_activation_replacements(
            context,
            {"data": context.datasets["records"], "replacements": bad},
            {"replacement": "zero", "metrics": ["mean_nll"], "group_by": None},
            "bad-tokenizer",
        )


def test_score_activation_replacements_failure_removes_hooks(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    runtime = shared_runtime._runtime(context, {})
    original = runtime.forward
    calls = 0

    def fail_after_capture(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise RuntimeError("injected scoring failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "forward", fail_after_capture)
    with pytest.raises(RuntimeError, match="injected"):
        score_activation_replacements(
            context,
            {"data": context.datasets["records"], "replacements": _replacements(context)},
            {"replacement": "zero", "metrics": ["mean_nll"], "group_by": None},
            "fail",
        )
    assert_model_unchanged(context.model.model, before)
