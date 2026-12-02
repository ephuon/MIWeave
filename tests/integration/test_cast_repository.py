"""CAST-specific regressions; tiny fixtures do not establish locked-model L3 parity."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from mi.core.executor import build_context
from mi.core.schema import ExperimentConfig
from mi.core.tensor_sidecars import load_tensor_sidecar
from mi.operators.builtin import install_builtin_implementations
from mi.operators.expansion import (
    fit_contrastive_pca_direction,
    generate_with_conditional_direction,
)
from mi.operators.params import (
    FitContrastivePCADirectionParams,
    GenerateWithConditionalDirectionParams,
)
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import (
    assert_model_unchanged,
    paired_dataset,
    snapshot_model,
    toy_context,
)
from tests.fixtures.cast import _tiny_llama_snapshot


def _pair_inputs(tmp_path: Path):
    context = toy_context(tmp_path)
    data = paired_dataset(
        context,
        [
            {"id": "a", "positive": "alpha one", "negative": "beta two"},
            {"id": "b", "positive": "gamma three", "negative": "delta four"},
        ],
        members=("positive", "negative"),
    )
    return context, {"data": data}


def _fit_params(tokens: dict[str, object]) -> dict:
    return FitContrastivePCADirectionParams.model_validate(
        {
            "positive_member": "positive",
            "negative_member": "negative",
            "component": "layer.output",
            "layer": 0,
            "tokens": tokens,
            "method": "pca_pairwise",
        },
        strict=True,
    ).model_dump()


@pytest.mark.parametrize(
    ("selector", "legacy"), [("last_valid", "last"), ("mean_valid", "all_valid")]
)
def test_cast_pca_valid_token_dictionary_matches_legacy(tmp_path, selector, legacy) -> None:
    context, inputs = _pair_inputs(tmp_path)
    expected = fit_contrastive_pca_direction(context, inputs, _fit_params({"mode": legacy}), "pca")
    observed = fit_contrastive_pca_direction(
        context, inputs, _fit_params({"mode": selector}), "pca"
    )
    assert observed["direction"].payload == expected["direction"].payload
    assert observed["diagnostics"].payload == expected["diagnostics"].payload


@pytest.mark.parametrize(
    "tokens",
    [
        {"mode": "last_valid", "unknown": True},
        {"mode": "mean_valid", "unknown": True},
        {"mode": "unknown"},
    ],
)
def test_cast_pca_invalid_token_dictionary_fails_closed(tmp_path, tokens) -> None:
    context, inputs = _pair_inputs(tmp_path)
    with pytest.raises(ValueError, match="unsupported activation token selector"):
        fit_contrastive_pca_direction(context, inputs, _fit_params(tokens), "pca")


def test_cast_default_mode_and_cache_boundary(tmp_path) -> None:
    params = _fit_params({"mode": "last"})
    assert params["numeric_mode"] == "canonical"
    with pytest.raises(ValueError, match="numeric_mode"):
        FitContrastivePCADirectionParams.model_validate(
            {**params, "numeric_mode": "automatic"}, strict=True
        )
    context, inputs = _pair_inputs(tmp_path)
    explicit = fit_contrastive_pca_direction(context, inputs, params, "pca")
    omitted = dict(params)
    del omitted["numeric_mode"]
    implicit = fit_contrastive_pca_direction(context, inputs, omitted, "pca")
    for output in ("direction", "diagnostics"):
        assert explicit[output].payload == implicit[output].payload
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get("fit_contrastive_pca_direction")
    assert definition is not None
    assert definition.implementation_version == "expansion-cast-repository-pca-v1"


def test_cast_repository_mode_rejects_toy_backend(tmp_path) -> None:
    context, inputs = _pair_inputs(tmp_path)
    params = {**_fit_params({"mode": "last_valid"}), "numeric_mode": "ibm_cast"}
    with pytest.raises(ValueError, match="Transformers Llama"):
        fit_contrastive_pca_direction(context, inputs, params, "pca")


@pytest.fixture
def cast_context(tmp_path):
    model = tmp_path / "model"
    _tiny_llama_snapshot(model)
    # Explicit two-input tokenizer contract for this local, non-paper fixture.
    tokenizer_config = model / "tokenizer_config.json"
    raw = json.loads(tokenizer_config.read_text())
    raw["model_input_names"] = ["input_ids", "attention_mask"]
    # The shared Llama fixture declares EOS=3, the existing BERT [SEP] token.
    assert json.loads((model / "config.json").read_text())["eos_token_id"] == 3
    assert (model / "vocab.txt").read_text().splitlines()[3] == "[SEP]"
    raw["eos_token"] = "[SEP]"
    tokenizer_config.write_text(json.dumps(raw))
    records = [
        {"id": "a", "positive": "Alpha beta", "negative": "gamma delta"},
        {"id": "b", "positive": "eta theta", "negative": "zeta beta"},
    ]
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (
                {"id": "first", "input": "Alpha beta", "label": "one"},
                {"id": "second", "input": "eta theta beta", "label": "two"},
            )
        )
    )
    params = {**_fit_params({"mode": "last_valid"}), "numeric_mode": "ibm_cast"}
    config = ExperimentConfig.model_validate(
        {
            "schema_version": "mi.core/v1",
            "experiment": {"name": "tiny-cast-contract-only"},
            "environment": {
                "model": {"backend": "transformers", "source": str(model), "revision": "fixture"},
                "data": {
                    "pairs": {
                        "source": str(path),
                        "loader": "jsonl",
                        "fields": {key: key for key in ("id", "positive", "negative")},
                        "pairing": {"mode": "paired", "fields": ["positive", "negative"]},
                    },
                    "records": {
                        "source": str(prompts),
                        "loader": "jsonl",
                        "fields": {key: key for key in ("id", "input", "label")},
                        "groups": {"condition": "label"},
                        "tokenization": {
                            "special_tokens": "none",
                            "padding": "none",
                            "overflow": {"mode": "error"},
                        },
                    },
                },
                "runtime": {
                    "device": "cpu",
                    "dtype": "float16",
                    "seed": 0,
                    "cache_dir": str(tmp_path / "cache"),
                    "output_dir": str(tmp_path / "outputs"),
                },
            },
            "steps": [
                {
                    "id": "pca",
                    "operator": "fit_contrastive_pca_direction",
                    "inputs": {"data": "$env.data.pairs"},
                    "params": params,
                }
            ],
            "outputs": ["$steps.pca.direction", "$steps.pca.diagnostics"],
        },
        strict=True,
    )
    context = build_context(config, tmp_path / "config.yaml")
    assert context.tokenizer.eos_token_id == 3
    return context, params


@pytest.mark.parametrize("reduction", ["last_valid", "mean_valid"])
def test_cast_repository_fit_preserves_order_pooling_and_model(cast_context, reduction) -> None:
    ctx, params = cast_context
    params["tokens"] = {"mode": reduction}
    runtime = ctx.model_runtime
    runtime.model.train()
    before = snapshot_model(runtime.model)
    calls = []

    def observe(model, _args, kwargs):
        assert not model.training
        assert set(kwargs) == {"input_ids", "attention_mask", "output_hidden_states"}
        assert kwargs["output_hidden_states"] is True
        calls.append(kwargs["input_ids"].cpu().tolist())

    handle = runtime.model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        result = fit_contrastive_pca_direction(ctx, {"data": ctx.datasets["pairs"]}, params, "pca")
    finally:
        handle.remove()
    assert_model_unchanged(runtime.model, before)
    fit = result["diagnostics"].payload["repository_fit"]
    assert [(r["record_id"], r["role"]) for r in fit["forwards"]] == [
        ("a", "positive"),
        ("a", "negative"),
        ("b", "positive"),
        ("b", "negative"),
    ]
    assert calls == [row["input_ids"] for row in fit["forwards"]]
    assert fit["hiddens"]["dtype"] == fit["pca_input"]["dtype"] == "float16"
    pooled = []
    for raw in fit["raw_activations"]:
        value = torch.tensor(raw["values"], dtype=torch.float16)
        pooled.append(torch.mean(value[-1:] if reduction == "last_valid" else value, dim=0).numpy())
    np.testing.assert_array_equal(fit["hiddens"]["values"], np.vstack(pooled))
    assert result["direction"].payload["provenance"]["numeric_mode"] == "ibm_cast"
    assert fit["pca_seed"] == ctx.seed == 0


@pytest.mark.parametrize(
    "change,match",
    [
        ({"layer": 1}, "non-final"),
        ({"component": "layer.input"}, "layer.output"),
        ({"tokens": {"mode": "last_valid", "unknown": True}}, "selector"),
        ({"tokens": {"mode": "span", "field": "prompt"}}, "selector"),
        ({"positive_member": "missing"}, "present text"),
    ],
)
def test_cast_repository_fit_rejects_unsupported_inputs(cast_context, change, match) -> None:
    ctx, params = cast_context
    with pytest.raises(ValueError, match=match):
        fit_contrastive_pca_direction(
            ctx, {"data": ctx.datasets["pairs"]}, {**params, **change}, "pca"
        )


@pytest.mark.parametrize(
    "kind", ["sharding", "padding", "truncation", "special_tokens", "duplicate", "dtype"]
)
def test_cast_repository_fit_rejects_unsupported_execution(cast_context, monkeypatch, kind) -> None:
    ctx, params = cast_context
    runtime = ctx.model_runtime
    data = ctx.datasets["pairs"]
    if kind == "sharding":
        monkeypatch.setattr(runtime.model, "hf_device_map", {"": "cpu"}, raising=False)
    elif kind == "padding":
        data.config.tokenization.padding = "max_length"
    elif kind == "truncation":
        data.config.tokenization.overflow.mode = "truncate"
    elif kind == "special_tokens":
        data.config.tokenization.special_tokens = "none"
    elif kind == "duplicate":
        data.records[1]["id"] = data.records[0]["id"]
    else:
        runtime.dtype = torch.bfloat16
        runtime.model.to(dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        fit_contrastive_pca_direction(ctx, {"data": data}, params, "pca")


def test_cast_repository_fit_restores_on_forward_failure(cast_context) -> None:
    ctx, params = cast_context
    model = ctx.model_runtime.model
    model.train()

    def fail(_model, _args):
        raise RuntimeError("intentional-forward-failure")

    handle = model.register_forward_pre_hook(fail)
    before = snapshot_model(model)
    try:
        with pytest.raises(RuntimeError, match="intentional-forward-failure"):
            fit_contrastive_pca_direction(ctx, {"data": ctx.datasets["pairs"]}, params, "pca")
        assert_model_unchanged(model, before)
    finally:
        handle.remove()


def _generation_inputs(cast_context):
    ctx, fit_params = cast_context
    direction = fit_contrastive_pca_direction(
        ctx, {"data": ctx.datasets["pairs"]}, fit_params, "generation-direction"
    )["direction"]
    return ctx, {"data": ctx.datasets["records"], "condition": direction, "behavior": direction}


def _generation_params(**overrides):
    return GenerateWithConditionalDirectionParams.model_validate(
        {
            "condition_layer": 0,
            "condition_component": "layer.input",
            "condition_reduction": "mean_valid",
            "comparator": "greater_than",
            "threshold": -2.0,
            "behavior_layer": 1,
            "behavior_component": "layer.input",
            "strength": 1.5,
            "schedule": "prefill_and_decode",
            "strategy": "greedy",
            "max_new_tokens": 3,
            "numeric_mode": "ibm_cast",
            **overrides,
        },
        strict=True,
    ).model_dump()


@pytest.mark.parametrize("threshold,active", [(-2.0, True), (2.0, False)])
def test_cast_native_generation_preserves_calls_latch_tensors_and_model(
    cast_context, threshold, active
):
    ctx, inputs = _generation_inputs(cast_context)
    model = ctx.model_runtime.model
    model.train()
    before = snapshot_model(model)
    pad = ctx.tokenizer.tokenizer.pad_token
    configuration = model.generation_config
    config_values = copy.deepcopy(configuration.to_dict())
    result = generate_with_conditional_direction(
        ctx, inputs, _generation_params(threshold=threshold), "cast-generation"
    )
    assert_model_unchanged(model, before)
    assert ctx.tokenizer.tokenizer.pad_token == pad
    assert model.generation_config is configuration and configuration.to_dict() == config_values
    output = result["generations"].payload["rows"]
    decisions = result["decisions"].payload["rows"]
    traces = result["decisions"].payload["repository_generation"]["records"]
    assert [r["record_id"] for r in output] == ["first", "second"]
    assert all(row["active"] is active for row in decisions)
    for row, trace in zip(output, traces, strict=True):
        tokens = row["generated_token_ids"]
        assert (
            len(trace["forwards"])
            == len(trace["conditions"])
            == len(trace["behaviors"])
            == len(tokens)
        )
        assert [r["forward_index"] for r in trace["forwards"]] == list(range(len(tokens)))
        assert "reduced" in trace["conditions"][0]
        assert all("reduced" not in r for r in trace["conditions"][1:])
        selected = [r for r in decisions if r["record_id"] == row["record_id"]]
        assert len({r["score"] for r in selected}) == 1
        control = torch.from_numpy(load_tensor_sidecar(trace["control"]))
        for token, forward, behavior in zip(
            tokens, trace["forwards"], trace["behaviors"], strict=True
        ):
            logits = load_tensor_sidecar(forward["logits"])
            scores = load_tensor_sidecar(forward["processed_scores"])
            assert logits.ndim == 3 and scores.shape == (1, logits.shape[-1])
            assert scores.dtype == np.float32
            assert int(scores[0].argmax()) == token
            assert forward["kwargs"]["use_cache"] is True
            assert forward["output_cache"]["type"] == "DynamicCache"
            initial = torch.from_numpy(load_tensor_sidecar(behavior["before"]))
            expected = initial.clone()
            if active:
                expected[0] = initial[0] + control.to(initial.dtype)
            np.testing.assert_array_equal(load_tensor_sidecar(behavior["after"]), expected.numpy())
            assert behavior["active"] is active


def test_cast_native_strict_equality_does_not_enable_behavior(cast_context):
    ctx, inputs = _generation_inputs(cast_context)
    initial = generate_with_conditional_direction(ctx, inputs, _generation_params(), "measure")
    scores = {r["record_id"]: r["score"] for r in initial["decisions"].payload["rows"]}
    for comparator in ("greater_than", "less_than"):
        result = generate_with_conditional_direction(
            ctx,
            inputs,
            _generation_params(threshold=scores["first"], comparator=comparator),
            "equal",
        )
        first = [r for r in result["decisions"].payload["rows"] if r["record_id"] == "first"]
        assert first and not any(r["active"] for r in first)


def test_cast_native_eos_stops_without_an_extra_forward(cast_context):
    ctx, inputs = _generation_inputs(cast_context)
    model = ctx.model_runtime.model
    eos = ctx.tokenizer.eos_token_id

    def force_eos(_model, _args, output):
        output.logits.fill_(-1)
        output.logits[:, -1, eos] = 1

    hook = model.register_forward_hook(force_eos)
    before = snapshot_model(model)
    try:
        result = generate_with_conditional_direction(ctx, inputs, _generation_params(), "eos")
        assert all(
            r["generated_token_ids"] == [eos] and r["finish_reason"] == "eos"
            for r in result["generations"].payload["rows"]
        )
        assert len(result["decisions"].payload["rows"]) == 2
        assert_model_unchanged(model, before)
    finally:
        hook.remove()


@pytest.mark.parametrize(
    "change,match",
    [
        ({"comparator": "greater_or_equal"}, "strict greater/less"),
        ({"comparator": "less_or_equal"}, "strict greater/less"),
        ({"condition_component": "layer.output"}, "block-input"),
        ({"behavior_component": "layer.output"}, "block-input"),
        ({"condition_layer": 1, "behavior_layer": 0}, "after"),
    ],
)
def test_cast_native_rejects_unsupported_modes(cast_context, change, match):
    ctx, inputs = _generation_inputs(cast_context)
    with pytest.raises(ValueError, match=match):
        generate_with_conditional_direction(ctx, inputs, _generation_params(**change), "invalid")


@pytest.mark.parametrize(
    "kind,match",
    [
        ("padding", "no special tokens/padding"),
        ("truncation", "no special tokens/padding"),
        ("special_tokens", "no special tokens/padding"),
        ("provenance", "explicit ibm_cast direction provenance"),
        ("dimension", "matching direction dimensions"),
        ("missing_eos", "tokenizer eos_token_id"),
        ("sharding", "unsharded, single-process"),
    ],
)
def test_cast_native_rejects_unsupported_execution(cast_context, monkeypatch, kind, match):
    ctx, inputs = _generation_inputs(cast_context)
    data = inputs["data"]
    if kind == "padding":
        data.config.tokenization.padding = "max_length"
    elif kind == "truncation":
        data.config.tokenization.overflow.mode = "truncate"
    elif kind == "special_tokens":
        data.config.tokenization.special_tokens = "tokenizer_default"
    elif kind == "provenance":
        inputs["condition"].payload["provenance"]["numeric_mode"] = "canonical"
    elif kind == "dimension":
        inputs["condition"].payload["values"] = [1.0]
    elif kind == "missing_eos":
        monkeypatch.setattr(ctx.tokenizer.tokenizer, "eos_token", None)
    else:
        monkeypatch.setattr(ctx.model_runtime.model, "hf_device_map", {"": "cpu"}, raising=False)
    with pytest.raises(ValueError, match=match):
        generate_with_conditional_direction(ctx, inputs, _generation_params(), "invalid")


def test_cast_native_failure_restores_hooks_layers_tokenizer_and_mode(cast_context):
    ctx, inputs = _generation_inputs(cast_context)
    model = ctx.model_runtime.model
    model.train()
    layers = list(model.model.layers)
    pad = ctx.tokenizer.tokenizer.pad_token

    def fail(_layer, _args, _output):
        raise RuntimeError("intentional-behavior-layer-failure")

    caller_hook = model.model.layers[1].register_forward_hook(fail)
    before = snapshot_model(model)
    try:
        with pytest.raises(RuntimeError, match="intentional-behavior-layer-failure"):
            generate_with_conditional_direction(ctx, inputs, _generation_params(), "failure")
        assert_model_unchanged(model, before)
        assert all(a is b for a, b in zip(layers, model.model.layers, strict=True))
        assert ctx.tokenizer.tokenizer.pad_token == pad
    finally:
        caller_hook.remove()


def test_cast_native_observes_real_processed_scores_not_raw_argmax(cast_context):
    ctx, inputs = _generation_inputs(cast_context)
    model = ctx.model_runtime.model
    eos = ctx.tokenizer.eos_token_id
    model.generation_config.sequence_bias = {(eos,): 10.0}

    def force_raw_logits(_model, _args, output):
        output.logits.fill_(-1)
        output.logits[:, -1, 0] = 1

    hook = model.register_forward_hook(force_raw_logits)
    before = snapshot_model(model)
    try:
        result = generate_with_conditional_direction(ctx, inputs, _generation_params(), "scores")
        for trace in result["decisions"].payload["repository_generation"]["records"]:
            assert len(trace["forwards"]) == 1
            forward = trace["forwards"][0]
            raw = load_tensor_sidecar(forward["logits"])[0, -1]
            scores = load_tensor_sidecar(forward["processed_scores"])[0]
            assert int(raw.argmax()) == 0 and int(scores.argmax()) == eos
            assert scores[eos] == raw[eos] + 10.0
        assert all(
            row["generated_token_ids"] == [eos] for row in result["generations"].payload["rows"]
        )
        assert_model_unchanged(model, before)
        assert sys.getprofile() is None
    finally:
        hook.remove()


def test_cast_native_processor_failure_keeps_original_exception_and_cleans_up(
    cast_context, monkeypatch
):
    ctx, inputs = _generation_inputs(cast_context)
    model = ctx.model_runtime.model
    original_builder = model._get_logits_processor

    class FailingScores:
        def __call__(self, input_ids, scores):
            raise RuntimeError("intentional-logits-processor-failure")

    def with_failure(*args, **kwargs):
        processors = original_builder(*args, **kwargs)
        processors.append(FailingScores())
        return processors

    monkeypatch.setattr(model, "_get_logits_processor", with_failure)
    before = snapshot_model(model)
    with pytest.raises(RuntimeError, match="intentional-logits-processor-failure"):
        generate_with_conditional_direction(ctx, inputs, _generation_params(), "failed-scores")
    assert_model_unchanged(model, before)
    assert sys.getprofile() is None


def test_cast_native_does_not_replace_a_callers_profiler(cast_context):
    ctx, inputs = _generation_inputs(cast_context)
    model = ctx.model_runtime.model
    before = snapshot_model(model)
    previous = sys.getprofile()

    def caller_profile(_frame, _event, _result):
        pass

    sys.setprofile(caller_profile)
    try:
        with pytest.raises(RuntimeError, match="unoccupied Python profiler"):
            generate_with_conditional_direction(ctx, inputs, _generation_params(), "busy-profile")
        assert sys.getprofile() is caller_profile
        assert_model_unchanged(model, before)
    finally:
        sys.setprofile(previous)


def test_cast_generation_default_and_cache_boundary(cast_context):
    ctx, inputs = _generation_inputs(cast_context)
    params = _generation_params(numeric_mode="canonical")
    explicit = generate_with_conditional_direction(ctx, inputs, params, "canonical")
    del params["numeric_mode"]
    assert (
        GenerateWithConditionalDirectionParams.model_validate(params, strict=True).numeric_mode
        == "canonical"
    )
    implicit = generate_with_conditional_direction(ctx, inputs, params, "canonical")
    for name in ("generations", "decisions"):
        assert explicit[name].payload == implicit[name].payload
    with pytest.raises(ValueError, match="numeric_mode"):
        GenerateWithConditionalDirectionParams.model_validate(
            {**params, "numeric_mode": "auto"}, strict=True
        )
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get("generate_with_conditional_direction")
    assert definition is not None
    assert definition.implementation_version == "expansion-cast-native-generation-v2"
