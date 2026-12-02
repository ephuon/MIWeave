from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mi.models.bundles import load_derived_model_bundle
from mi.operators.expansion import (
    finetune_with_direction_intervention,
)
from mi.runtime.model_runtime import ModelRuntime
from tests.expansion_helpers import (
    assert_model_unchanged,
    snapshot_model,
)
from tests.fixtures.residual_writers import _direction
from tests.fixtures.residual_writers import context as _context
from tests.fixtures.training import _finetune_params, _training_data
from tests.fixtures.transformers_context import (
    _tiny_gpt2_context,
)

context = _context


def test_direction_finetune_trains_lora_and_bundle_reloads(context) -> None:
    context = _tiny_gpt2_context(context)
    data = _training_data(context, span_name="target_span")
    before = snapshot_model(context.model.model)
    output = finetune_with_direction_intervention(
        context, {"data": data, "direction": _direction(context)}, _finetune_params(), "finetune"
    )
    assert torch.isfinite(torch.tensor(output["report"].payload["epoch_losses"])).all()
    loaded = load_derived_model_bundle(Path(output["model"].storage_location), context.model)
    assert loaded.fingerprint == output["model"].payload.fingerprint
    assert_model_unchanged(context.model.model, before)


def test_direction_finetune_supports_explicit_validation_data(context) -> None:
    context = _tiny_gpt2_context(context)
    data = _training_data(context, span_name="target_span")
    output = finetune_with_direction_intervention(
        context,
        {"data": data, "validation_data": data, "direction": _direction(context)},
        _finetune_params(),
        "finetune-validation",
    )
    assert output["report"].payload["validation_records"] == 2
    assert output["report"].payload["validation_loss"] >= 0


def test_direction_finetune_rejects_wrong_direction_provenance(context) -> None:
    context = _tiny_gpt2_context(context)
    direction = _direction(context)
    direction.payload["model_fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="base model"):
        finetune_with_direction_intervention(
            context,
            {"data": _training_data(context, span_name="target_span"), "direction": direction},
            _finetune_params(),
            "finetune-wrong",
        )


def test_direction_finetune_failure_keeps_base_atomic(context, monkeypatch) -> None:
    context = _tiny_gpt2_context(context)
    before = snapshot_model(context.model.model)
    original = ModelRuntime.forward

    def fail(self, *args, **kwargs):
        if self.handle.fingerprint != context.model.fingerprint:
            raise RuntimeError("injected LoRA failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ModelRuntime, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        finetune_with_direction_intervention(
            context,
            {
                "data": _training_data(context, span_name="target_span"),
                "direction": _direction(context),
            },
            _finetune_params(),
            "finetune-fail",
        )
    assert_model_unchanged(context.model.model, before)


def test_direction_finetune_qwen_base_model_hooks_and_loss_trend(context):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.fixtures.transformers_context import _with_transformers_model

    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            bos_token_id=0,
            eos_token_id=1,
        )
    ).eval()
    context = _with_transformers_model(context, model)
    data = _training_data(context, span_name="target_span")
    params = _finetune_params()
    params["adapter"]["target_modules"] = ["q_proj", "v_proj"]
    before = snapshot_model(model)
    output = finetune_with_direction_intervention(
        context,
        {"data": data, "validation_data": data, "direction": _direction(context)},
        params,
        "qwen-train",
    )
    report = output["report"].payload
    assert report["loss_trend"] == pytest.approx(
        report["validation_loss"] - report["epoch_losses"][-1]
    )
    assert report["optimizer_steps"] > 0
    assert_model_unchanged(model, before)
    loaded = load_derived_model_bundle(Path(output["model"].storage_location), context.model)
    assert loaded.fingerprint == output["model"].payload.fingerprint
