from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mi.core.executor import build_context
from mi.operators.expansion import (
    score_attention_head_perturbations,
)
from mi.operators.shared import runtime as shared_runtime
from tests.expansion_helpers import (
    assert_model_unchanged,
    snapshot_model,
)
from tests.fixtures.attention_heads import _head_params
from tests.fixtures.expansion_dag import _config
from tests.fixtures.residual_writers import context as _context
from tests.fixtures.transformers_context import (
    _tiny_gpt2_context,
    _tiny_llama_context,
)

context = _context


def test_attention_head_all_enumerates_adapter_inventory(context) -> None:
    before = snapshot_model(context.model.model)
    params = _head_params()
    rows = score_attention_head_perturbations(
        context, {"data": context.datasets["records"]}, params, "head-scores"
    )["scores"].payload["rows"]
    expected = [
        (record["id"], layer, head)
        for record in context.datasets["records"].records
        for layer in params["layers"]
        for head in range(context.model_runtime.attention_head_count(params["stage"]))
    ]
    assert [(row["record_id"], row["layer"], row["head"]) for row in rows] == expected
    assert all(row["score"] >= 0 for row in rows)
    assert_model_unchanged(context.model.model, before)


def test_attention_head_forward_kl_uses_all_valid_positions(context) -> None:
    next_row = score_attention_head_perturbations(
        context,
        {"data": context.datasets["records"]},
        _head_params(layers=[0], metric="next_token_kl"),
        "next-kl",
    )["scores"].payload["rows"][0]
    forward_row = score_attention_head_perturbations(
        context,
        {"data": context.datasets["records"]},
        _head_params(layers=[0], metric="forward_kl"),
        "forward-kl",
    )["scores"].payload["rows"][0]
    assert next_row["score"] != forward_row["score"]


def test_attention_head_rejects_out_of_range_head(context) -> None:
    with pytest.raises(ValueError, match="valid"):
        score_attention_head_perturbations(
            context, {"data": context.datasets["records"]}, _head_params(heads=[1]), "bad-head"
        )


def test_attention_head_failure_cleans_hook(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    runtime = shared_runtime._runtime(context, {})
    original = runtime.forward
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected head failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        score_attention_head_perturbations(
            context, {"data": context.datasets["records"]}, _head_params(layers=[0]), "head-fail"
        )
    assert_model_unchanged(context.model.model, before)


def test_transformers_gpt2_all_heads_are_enumerated(context) -> None:
    context = _tiny_gpt2_context(context)
    rows = score_attention_head_perturbations(
        context,
        {"data": context.datasets["records"]},
        _head_params(layers=[0], stage="q_pre_rope"),
        "gpt2-heads",
    )["scores"].payload["rows"]
    assert {row["head"] for row in rows} == {0, 1}


@pytest.mark.parametrize(
    "stage, expected", [("q_pre_rope", 4), ("k_pre_rope", 2), ("value_head_output", 2)]
)
def test_transformers_llama_gqa_uses_stage_specific_head_count(context, stage, expected) -> None:
    context = _tiny_llama_context(context)
    rows = score_attention_head_perturbations(
        context,
        {"data": context.datasets["records"]},
        _head_params(layers=[0], stage=stage),
        f"llama-{stage}",
    )["scores"].payload["rows"]
    assert len(rows) == len(context.datasets["records"].records) * expected


def test_head_perturbation_removes_hooks_and_preserves_weights(tmp_path: Path) -> None:
    config = _config(tmp_path)
    context = build_context(config, tmp_path / "expansion.yaml")
    before = {
        name: value.detach().clone() for name, value in context.model.model.named_parameters()
    }
    outputs = score_attention_head_perturbations(
        context,
        {"data": context.datasets["records"]},
        {
            "layers": [0],
            "heads": [0],
            "stage": "value_head_output",
            "mode": "zero",
            "scale_factor": 0.0,
            "metric": "next_token_kl",
            "epsilon": 1e-12,
        },
        "perturb",
    )
    assert outputs["scores"].payload["rows"]
    assert all(
        torch.equal(before[name], value) for name, value in context.model.model.named_parameters()
    )
    assert not any(
        module._forward_hooks or module._forward_pre_hooks
        for module in context.model.model.modules()
    )
