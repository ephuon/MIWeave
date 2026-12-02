from __future__ import annotations

from typing import Any

import pytest
import torch

from mi.operators.observation.capture_attention_maps.operator import (
    capture_attention_maps,
)
from tests.fixtures import transformers_context as advanced
from tests.fixtures.capture import _known_capture as _known_capture
from tests.fixtures.operator_context import context as _context
from tests.fixtures.transformers_context import _tiny_transformers_context

context = _context


def test_capture_attention_maps_preserves_toy_head_axis(context) -> None:
    payload = capture_attention_maps(
        context,
        {"data": context.datasets["records"]},
        {"layers": [0], "quantity": "probabilities", "head_reduction": "none"},
        "maps",
    )["maps"].payload
    values = torch.tensor(payload["rows"][0]["values"])
    assert values.ndim == 3 and values.shape[0] == 1
    assert torch.allclose(values.sum(-1), torch.ones_like(values.sum(-1)))


def test_capture_attention_maps_reduces_toy_heads(context) -> None:
    row = capture_attention_maps(
        context,
        {"data": context.datasets["records"]},
        {"layers": [0], "quantity": "probabilities", "head_reduction": "mean"},
        "maps",
    )["maps"].payload["rows"][0]
    assert torch.tensor(row["values"]).ndim == 2


def test_capture_attention_maps_outputs_causal_logits(context) -> None:
    row = capture_attention_maps(
        context,
        {"data": context.datasets["records"]},
        {"layers": [0], "quantity": "logits", "head_reduction": "none"},
        "maps",
    )["maps"].payload["rows"][0]
    assert row["valid_mask"][0][0][0] is True
    assert all(value is None for value in row["values"][0][0][1:])
    assert not any(row["valid_mask"][0][0][1:])


def test_capture_attention_maps_rejects_duplicate_layers(context) -> None:
    with pytest.raises(ValueError, match="unique"):
        capture_attention_maps(
            context,
            {"data": context.datasets["records"]},
            {"layers": [0, 0], "quantity": "probabilities", "head_reduction": "none"},
            "maps",
        )


def test_capture_attention_maps_rejects_invalid_layer(context) -> None:
    with pytest.raises(ValueError, match="outside|out of range"):
        capture_attention_maps(
            context,
            {"data": context.datasets["records"]},
            {"layers": [99], "quantity": "probabilities", "head_reduction": "none"},
            "maps-invalid",
        )


def test_unsupported_transformers_attention_family_fails_before_forward(context: Any) -> None:
    context = _tiny_transformers_context(context)
    with pytest.raises(ValueError, match="unsupported model coordinate"):
        capture_attention_maps(
            context,
            {"data": context.datasets["records"]},
            {"layers": [0], "quantity": "probabilities", "head_reduction": "none"},
            "unsupported-transformers-attention-maps",
        )


def test_attention_probability_failure_restores_training_mode(
    context: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = advanced._tiny_llama_context(context)
    runtime = context.model_runtime
    runtime.model.train()
    original_attention = runtime.model.config._attn_implementation

    def fail_forward(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("injected attention failure")

    monkeypatch.setattr(runtime, "forward", fail_forward)
    with pytest.raises(RuntimeError, match="injected attention failure"):
        capture_attention_maps(
            context,
            {"data": context.datasets["records"]},
            {"layers": [0], "quantity": "probabilities", "head_reduction": "none"},
            "failing-transformers-attention-maps",
        )
    assert runtime.model.training is True
    assert runtime.model.config._attn_implementation == original_attention


def test_attention_logits_use_null_mask_and_restore_model_state(context: Any) -> None:
    context = advanced._tiny_llama_context(context)
    runtime = context.model_runtime
    runtime.model.train()
    original_attention = runtime.model.config._attn_implementation
    row = capture_attention_maps(
        context,
        {"data": context.datasets["records"]},
        {"layers": [0], "quantity": "logits", "head_reduction": "mean"},
        "transformers-attention-logits",
    )["maps"].payload["rows"][0]
    assert row["quantity"] == "logits"
    assert all(value is None for value in row["values"][0][1:])
    assert row["valid_mask"][0][0] is True
    assert not any(row["valid_mask"][0][1:])
    assert runtime.model.training is True
    assert runtime.model.config._attn_implementation == original_attention
