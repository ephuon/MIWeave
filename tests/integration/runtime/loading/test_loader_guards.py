import importlib
from types import SimpleNamespace

import pytest
import torch

from mi.runtime.loading import inspect_model_environment, load_model_runtime
from mi.runtime.loading.numeric_compatibility import (
    _apply_transformers_compatibility,
    _legacy_bert_embeddings_forward,
    _LegacyTFLayerNorm,
    _replace_layer_norms_with_legacy_tf,
)
from mi.runtime.loading.tiny import _builtin_model
from mi.runtime.loading.transformer_lens import _load_transformer_lens_model
from tests.fixtures.loading import _environment


def _owner(function):
    return importlib.import_module(function.__module__)


@pytest.mark.parametrize("affine,bias", [(False, True), (True, False)])
def test_legacy_layer_norm_requires_affine_weight_and_bias(affine, bias):
    with pytest.raises(ValueError, match="requires affine weight and bias"):
        _LegacyTFLayerNorm(torch.nn.LayerNorm(2, elementwise_affine=affine, bias=bias))


def test_legacy_replacement_requires_layer_norm_modules():
    with pytest.raises(ValueError, match="no LayerNorm modules"):
        _replace_layer_norms_with_legacy_tf(torch.nn.Linear(2, 2))


@pytest.mark.parametrize(
    "implementation,family,pattern",
    [
        ("legacy_tf", "gpt2", "only supported for BERT"),
        ("other", "bert", "unknown LayerNorm implementation"),
    ],
)
def test_legacy_compatibility_rejects_invalid_model_or_mode(implementation, family, pattern):
    env = _environment("builtin://tiny-bert")
    env.model.layer_norm_implementation = implementation
    model = SimpleNamespace(config=SimpleNamespace(model_type=family))
    with pytest.raises(ValueError, match=pattern):
        _apply_transformers_compatibility(model, env)


def test_legacy_embeddings_require_explicit_inputs():
    with pytest.raises(ValueError, match="require input_ids or inputs_embeds"):
        _legacy_bert_embeddings_forward(torch.nn.Module())


def test_builtin_unknown_config_override_rejects_and_restores_rng():
    state = torch.random.get_rng_state().clone()
    with pytest.raises(ValueError, match="model config has no field 'guess'"):
        _builtin_model("builtin://tiny-gpt2", {"guess": 1})
    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.mark.parametrize(
    "layers,pattern", [(0, "positive block count"), ("two", "positive block count")]
)
def test_metadata_rejects_invalid_block_count_without_loading_weights(monkeypatch, layers, pattern):
    module = _owner(inspect_model_environment)
    calls = []

    def config(source, **kwargs):
        calls.append((source, kwargs))
        return SimpleNamespace(model_type="gpt2", num_hidden_layers=layers)

    def forbidden(*args, **kwargs):
        raise AssertionError("metadata inspection must not load weights")

    monkeypatch.setattr(module.transformers.AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(module.transformers.AutoModelForCausalLM, "from_pretrained", forbidden)
    with pytest.raises(ValueError, match=pattern):
        inspect_model_environment(_environment("fixed/model"))
    assert len(calls) == 1
    assert calls[0][1]["local_files_only"] is True


@pytest.mark.parametrize(
    "family,layers,width,pattern",
    [
        ("bert", 12, 768, "require GPT-2 architecture"),
        ("gpt2", 2, 16, "unsupported size"),
    ],
)
def test_local_transformer_lens_conversion_rejects_unsupported_checkpoints(
    tmp_path,
    monkeypatch,
    family,
    layers,
    width,
    pattern,
):
    module = _owner(_load_transformer_lens_model)
    model = SimpleNamespace(config=SimpleNamespace(model_type=family, n_layer=layers, n_embd=width))
    monkeypatch.setattr(module, "_load_transformers_model", lambda env: model)
    with pytest.raises(ValueError, match=pattern):
        _load_transformer_lens_model(_environment(str(tmp_path), backend="transformer_lens"))


@pytest.mark.parametrize(
    "requested,loaded,expected,casts_buffer",
    [
        ("auto", torch.float16, torch.float16, False),
        ("float16", torch.float16, torch.float16, False),
        ("float16", torch.float32, torch.float16, True),
    ],
)
def test_runtime_dtype_preserves_existing_conversion_and_buffer_policy(
    monkeypatch,
    requested,
    loaded,
    expected,
    casts_buffer,
):
    module = _owner(load_model_runtime)
    env = _environment("fixed/model")
    env.runtime.dtype = requested
    model = torch.nn.Linear(2, 2).to(dtype=loaded)
    model.register_buffer("precise", torch.ones(1, dtype=torch.float32))
    model.config = SimpleNamespace(model_type="gpt2", to_dict=lambda: {"model_type": "gpt2"})
    monkeypatch.setattr(module, "_load_transformers_model", lambda env: model)
    monkeypatch.setattr(
        module, "_load_tokenizer", lambda env: SimpleNamespace(fingerprint="tokenizer")
    )
    runtime = load_model_runtime(env)
    assert runtime.dtype is expected
    assert next(runtime.model.parameters()).dtype is expected
    assert model.precise.dtype is (expected if casts_buffer else torch.float32)
    assert not model.training


@pytest.mark.parametrize(
    "backend,source,pattern",
    [
        ("toy", "not-toy", "toy backend requires"),
        ("unsupported", "model", "unsupported model backend"),
    ],
)
def test_loading_and_inspection_reject_invalid_backend_source(backend, source, pattern):
    env = _environment(source, backend=backend)
    for function in (load_model_runtime, inspect_model_environment):
        with pytest.raises(ValueError, match=pattern):
            function(env)
