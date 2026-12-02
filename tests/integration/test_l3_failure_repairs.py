import pytest
import torch
from transformers import GPTNeoConfig, GPTNeoForCausalLM

from mi.core.executor import execute
from mi.core.validation import capability, dataset_validate
from mi.models.adapters.transformers import TransformersAdapter, transformers_capabilities
from mi.models.coordinates import ModelComponent, ModelCoordinate
from mi.operators.shared.capture import _capture_vectors
from mi.runtime.loading import RuntimeModelMetadata
from tests.expansion_helpers import dataset, toy_context
from tests.fixtures.transformers_context import _with_transformers_model
from tests.fixtures.validation import _config, _registry, _write_jsonl


def test_caa_explicit_end_offset_selects_second_valid_token_from_end(tmp_path):
    ctx = toy_context(tmp_path)
    data = dataset(ctx, [{"id": "a", "input": "abc"}])
    rows = _capture_vectors(
        ctx, {}, data, "layer.input", [0], selector={"mode": "offset_from_end", "offset": -2}
    )
    assert rows[0]["positions"] == [data.layouts["a"][0].valid_positions[-2]]


@pytest.mark.parametrize("offset", [0, 1, -100, True, -1.5])
def test_caa_invalid_end_offset_is_rejected(tmp_path, offset):
    ctx = toy_context(tmp_path)
    data = dataset(ctx, [{"id": "a", "input": "abc"}])
    with pytest.raises(ValueError):
        _capture_vectors(
            ctx,
            {},
            data,
            "layer.input",
            [0],
            selector={"mode": "offset_from_end", "offset": offset},
        )


def test_span_end_selects_answer_end_and_native_mean_preserves_dtype(tmp_path):
    ctx = toy_context(tmp_path)
    data = dataset(ctx, [{"id": "a", "input": "abc", "answer_span": [0, 2]}])
    from dataclasses import replace

    from mi.data.token_layout import TokenSpan

    layout = data.layouts["a"][0]
    data.layouts["a"] = (replace(layout, spans={"answer_span": (TokenSpan(0, 2, "answer_span"),)}),)
    end = _capture_vectors(
        ctx, {}, data, "layer.input", [0], selector={"mode": "span_end", "field": "answer_span"}
    )
    assert end[0]["positions"] == [1]
    # A half-precision runtime exercises reduction before promotion to float32.
    ctx.model_runtime.model.half()
    ctx.model_runtime.dtype = torch.float16
    native = _capture_vectors(
        ctx, {}, data, "layer.input", [0], selector="all_valid", native_token_mean=True
    )[0]["vectors"]
    assert native.dtype == torch.float16
    assert native.shape == (1, ctx.model_runtime.model.config["hidden_size"])


@pytest.mark.parametrize("span", ["missing", "padding"])
def test_span_end_rejects_missing_or_padded_span(tmp_path, span):
    from mi.data.token_layout import TokenLayout, TokenSpan

    ctx = toy_context(tmp_path)
    data = dataset(ctx, [{"id": "a", "input": "abc"}])
    layout = data.layouts["a"][0]
    data.layouts["a"] = (
        TokenLayout(
            input_ids=layout.input_ids,
            attention_mask=(1, 1, 0),
            spans={"padding": (TokenSpan(2, 3, "padding"),)},
        ),
    )
    with pytest.raises(ValueError):
        _capture_vectors(
            ctx, {}, data, "layer.input", [0], selector={"mode": "span_end", "field": span}
        )


def test_unit_generation_passes_executor_output_validation(tmp_path):
    path = tmp_path / "data.jsonl"
    _write_jsonl(path, [{"id": "one", "input": "abc"}])
    config = _config(path)
    _write_jsonl(
        path,
        [
            {"id": "one", "input": "abc", "style": "positive"},
            {"id": "two", "input": "xyz", "style": "negative"},
        ],
    )
    config.environment.data["items"].groups = {"style": "style"}
    step_type = type(config.steps[0])
    config.steps = [
        step_type.model_validate(step)
        for step in (
            {
                "id": "freq",
                "operator": "compute_activation_frequency",
                "inputs": {"data": "$env.data.items"},
                "params": {
                    "component": "mlp.nonlinearity_output",
                    "group_by": "style",
                    "layers": "all",
                    "condition": {"op": "gt", "value": 0},
                },
            },
            {
                "id": "select",
                "operator": "style_neurons.select_source_only",
                "inputs": {"frequency": "$steps.freq.frequency"},
                "params": {
                    "source_group": "positive",
                    "target_group": "negative",
                    "k": 2,
                    "ranking": "pairwise_difference",
                },
            },
            {
                "id": "plan",
                "operator": "define_intervention",
                "inputs": {"selection": "$steps.select.selection"},
                "params": {"action": "zero", "schedule": "all_generation_steps"},
            },
            {
                "id": "method",
                "operator": "generate_with_unit_intervention",
                "inputs": {"data": "$env.data.items", "planlist": "$steps.plan.planlist"},
                "params": {"strategy": "greedy", "max_new_tokens": 1},
            },
        )
    ]
    result = execute(config, config_path=tmp_path / "config.yaml")
    artifact = result.outputs["$steps.method.generations"]
    assert artifact.producer_operator == "generate_with_unit_intervention"
    artifact.verify_integrity()


@pytest.mark.parametrize("present", [True, False])
def test_probe_dataset_validator_uses_explicit_label_field(tmp_path, present):
    path = tmp_path / "data.jsonl"
    record = {"id": "one", "input": "abc", **({"correctness": 1} if present else {})}
    _write_jsonl(path, [record])
    config = _config(path)
    config.steps[0].operator = "train_probe"
    config.steps[0].params = {"label_field": "correctness"}
    config.environment.data["items"].fields["correctness"] = "correctness"
    resolved = {
        "environment": {"data": {"items": {"source": str(path)}}},
        "_resolved_paths": {"environment.data.items.source": {}},
    }
    _, issues = dataset_validate(config, resolved, config_path=tmp_path / "config.yaml")
    assert not issues if present else issues


@pytest.mark.parametrize("mature,valid", [(2, True), (3, False)])
def test_activation_decoding_final_depth_sentinel_keeps_layer_bounds(
    tmp_path, monkeypatch, mature, valid
):
    config = _config(tmp_path / "data.jsonl")
    config.steps[0].operator = "activation_sharpness_decode"
    config.steps[0].params = {
        "task": "generate",
        "info_layer": 0,
        "alpha": 1.0,
        "base_method": "dola_dynamic",
        "premature_layers": [0],
        "mature_layer": mature,
    }
    metadata = RuntimeModelMetadata(
        family="gpt2", num_layers=2, capabilities=transformers_capabilities("gpt2")
    )
    monkeypatch.setattr(capability, "inspect_model_environment", lambda env: metadata)
    issues = capability.capability_validate(
        config, _registry(), config_path=tmp_path / "config.yaml"
    )
    assert not issues if valid else any(i.code == "MI-CAP-003" for i in issues)


def test_gpt_neo_adapter_supports_forward_capture_and_final_projection(tmp_path):
    model = GPTNeoForCausalLM(
        GPTNeoConfig(
            vocab_size=64,
            hidden_size=16,
            num_layers=2,
            num_heads=2,
            intermediate_size=32,
            attention_types=[[["global", "local"], 1]],
            window_size=4,
            max_position_embeddings=32,
        )
    ).eval()
    ctx = _with_transformers_model(toy_context(tmp_path), model)
    runtime = ctx.model_runtime
    ids = torch.tensor([[4, 5, 6]])
    for component in (
        ModelComponent.EMBEDDING_OUTPUT,
        ModelComponent.LAYER_INPUT,
        ModelComponent.ATTENTION_OUTPUT,
        ModelComponent.MLP_POST_ACTIVATION,
        ModelComponent.MLP_OUTPUT,
    ):
        layer = None if component == ModelComponent.EMBEDDING_OUTPUT else 0
        with runtime.capture(ModelCoordinate(component, layer)) as captures:
            runtime.forward(ids)
        assert len(captures) == 1
    assert isinstance(runtime.adapter, TransformersAdapter)
    hidden = torch.randn(1, 3, 16)
    torch.testing.assert_close(runtime.adapter.final_norm(hidden), model.transformer.ln_f(hidden))
    assert not runtime.capabilities.supports_attention_head_intervention


def test_supported_head_hooks_are_advertised_without_claiming_gpt_neo():
    assert transformers_capabilities("llama").supports_attention_head_intervention
    assert transformers_capabilities("qwen2").supports_attention_head_intervention
    assert not transformers_capabilities("gpt_neo").supports_attention_head_intervention
