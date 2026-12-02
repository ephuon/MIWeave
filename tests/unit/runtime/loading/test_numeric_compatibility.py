import importlib.util
from types import SimpleNamespace

import torch

from mi.core.schema import EnvironmentConfig
from mi.models.handle import ModelHandle
from mi.runtime.loading import api as loading_module
from mi.runtime.loading import load_model_runtime
from mi.runtime.loading.numeric_compatibility import _LegacyExactBertGELU, _LegacyTFLayerNorm
from mi.runtime.loading.transformers import _model_loading_kwargs


def _environment() -> EnvironmentConfig:
    return EnvironmentConfig.model_validate(
        {
            "model": {
                "backend": "transformers",
                "source": "builtin://tiny-bert",
                "revision": "builtin-v1",
                "attention_implementation": "eager",
                "layer_norm_implementation": "legacy_tf",
            },
            "data": {"unused": {"source": "./unused.jsonl", "loader": "jsonl"}},
            "runtime": {"device": "cpu", "dtype": "float32"},
        },
        strict=True,
    )


def _hide_unusable_torch_npu(monkeypatch) -> None:
    original_find_spec = importlib.util.find_spec

    def find_spec(name: str, *args, **kwargs):
        if name == "torch_npu":
            return None
        return original_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_transformers_attention_implementation_is_forwarded_explicitly() -> None:
    kwargs = _model_loading_kwargs(_environment())

    assert kwargs["attn_implementation"] == "eager"
    assert kwargs["torch_dtype"] is torch.float32


def test_runtime_numeric_configuration_is_part_of_model_identity() -> None:
    model = torch.nn.Linear(2, 2, bias=False)
    baseline = ModelHandle.from_model(
        model,
        source="locked-model",
        revision="revision",
        backend="transformers",
    )
    eager = ModelHandle.from_model(
        model,
        source="locked-model",
        revision="revision",
        backend="transformers",
        runtime_config={"attention_implementation": "eager"},
    )

    assert eager.fingerprint != baseline.fingerprint


def test_transformers_loader_does_not_recast_fp32_buffers_when_weights_match(
    monkeypatch,
) -> None:
    environment = _environment()
    environment.runtime.device = "cpu"
    environment.runtime.dtype = "float16"

    class Config:
        model_type = "llama"

        @staticmethod
        def to_dict() -> dict[str, str]:
            return {"model_type": "llama"}

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float16))
            self.register_buffer("precision_buffer", torch.ones(1, dtype=torch.float32))
            self.config = Config()

    model = Model()
    monkeypatch.setattr(loading_module, "_load_transformers_model", lambda _env: model)
    monkeypatch.setattr(
        loading_module,
        "_load_tokenizer",
        lambda _env: SimpleNamespace(fingerprint="tokenizer"),
    )

    runtime = load_model_runtime(environment)

    assert runtime.dtype is torch.float16
    assert model.weight.dtype is torch.float16
    assert model.precision_buffer.dtype is torch.float32


def test_legacy_tf_layer_norm_matches_official_explicit_formula() -> None:
    source = torch.nn.LayerNorm(4, eps=1.0e-5)
    with torch.no_grad():
        source.weight.copy_(torch.tensor([0.5, 1.0, 1.5, 2.0]))
        source.bias.copy_(torch.tensor([-0.2, -0.1, 0.1, 0.2]))
    value = torch.tensor(
        [[1.0, 2.0, 4.0, 8.0], [-3.0, -1.0, 2.0, 5.0]], dtype=torch.float32
    )
    layer = _LegacyTFLayerNorm(source)

    mean = value.mean(-1, keepdim=True)
    variance = (value - mean).pow(2).mean(-1, keepdim=True)
    expected = source.weight * (
        (value - mean) / torch.sqrt(variance + source.eps)
    ) + source.bias

    assert torch.equal(layer(value), expected)
    assert layer.weight is source.weight
    assert layer.bias is source.bias


def test_legacy_tf_bert_matches_official_embedding_and_gelu_order(monkeypatch) -> None:
    _hide_unusable_torch_npu(monkeypatch)
    runtime = load_model_runtime(_environment())
    model = runtime.model
    embeddings = model.bert.embeddings
    input_ids = torch.tensor([[2, 5, 7, 11]], dtype=torch.long)
    token_type_ids = torch.tensor([[0, 1, 0, 1]], dtype=torch.long)
    position_ids = torch.arange(input_ids.shape[1], dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        words = embeddings.word_embeddings(input_ids)
        positions = embeddings.position_embeddings(position_ids)
        token_types = embeddings.token_type_embeddings(token_type_ids)
        expected_embeddings = embeddings.LayerNorm(words + positions + token_types)

    assert torch.equal(
        embeddings(input_ids=input_ids, token_type_ids=token_type_ids),
        expected_embeddings,
    )
    value = torch.tensor([[-2.0, -0.5, 0.0, 0.5, 2.0]], dtype=torch.float32)
    expected_gelu = value * 0.5 * (
        1.0 + torch.erf(value / torch.tensor(2.0).sqrt())
    )
    activations = [
        layer.intermediate.intermediate_act_fn for layer in model.bert.encoder.layer
    ]
    activations.append(model.cls.predictions.transform.transform_act_fn)
    assert all(isinstance(activation, _LegacyExactBertGELU) for activation in activations)
    assert all(torch.equal(activation(value), expected_gelu) for activation in activations)


def test_native_bert_does_not_install_legacy_execution_order(monkeypatch) -> None:
    _hide_unusable_torch_npu(monkeypatch)
    environment = _environment()
    environment.model.layer_norm_implementation = "native"

    runtime = load_model_runtime(environment)

    assert any(isinstance(module, torch.nn.LayerNorm) for module in runtime.model.modules())
    assert not any(
        isinstance(module, _LegacyExactBertGELU) for module in runtime.model.modules()
    )
