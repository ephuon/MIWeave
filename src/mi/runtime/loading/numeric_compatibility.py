from __future__ import annotations

import math
from types import MethodType
from typing import Protocol, cast

import torch

from mi.core.schema import EnvironmentConfig


class _BertEmbeddings(Protocol):
    """Attributes used by the existing masked-LM BERT compatibility path."""

    word_embeddings: torch.nn.Embedding
    position_embeddings: torch.nn.Embedding
    token_type_embeddings: torch.nn.Embedding
    LayerNorm: torch.nn.Module
    dropout: torch.nn.Dropout


class _BertConfig(Protocol):
    num_hidden_layers: int


class _LegacyTFLayerNorm(torch.nn.Module):
    """BERT's original TensorFlow-style explicit mean/variance normalization."""

    def __init__(self, source: torch.nn.LayerNorm) -> None:
        super().__init__()
        if source.elementwise_affine is not True or source.bias is None:
            raise ValueError("legacy_tf LayerNorm requires affine weight and bias")
        self.weight = source.weight
        self.bias = source.bias
        self.variance_epsilon = float(source.eps)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        mean = value.mean(-1, keepdim=True)
        variance = (value - mean).pow(2).mean(-1, keepdim=True)
        normalized = (value - mean) / torch.sqrt(
            variance + self.variance_epsilon
        )
        return self.weight * normalized + self.bias


class _LegacyExactBertGELU(torch.nn.Module):
    """Exact operation order used by the fixed Knowledge Neurons BERT."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * 0.5 * (1.0 + torch.erf(value / math.sqrt(2.0)))


def _legacy_bert_embeddings_forward(
    module: torch.nn.Module,
    input_ids: torch.Tensor | None = None,
    token_type_ids: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    past_key_values_length: int = 0,
) -> torch.Tensor:
    del past_key_values_length
    if input_ids is not None:
        input_shape = input_ids.size()
        device = input_ids.device
    elif inputs_embeds is not None:
        input_shape = inputs_embeds.size()[:-1]
        device = inputs_embeds.device
    else:
        raise ValueError("BERT embeddings require input_ids or inputs_embeds")
    if position_ids is None:
        position_ids = torch.arange(input_shape[1], dtype=torch.long, device=device)
        position_ids = position_ids.unsqueeze(0).expand(input_shape)
    if token_type_ids is None:
        token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)
    bert_embeddings = cast(_BertEmbeddings, module)
    if inputs_embeds is None:
        inputs_embeds = bert_embeddings.word_embeddings(input_ids)
    position_embeddings = bert_embeddings.position_embeddings(position_ids)
    token_type_embeddings = bert_embeddings.token_type_embeddings(token_type_ids)
    embeddings = inputs_embeds + position_embeddings + token_type_embeddings
    embeddings = bert_embeddings.LayerNorm(embeddings)
    return bert_embeddings.dropout(embeddings)


def _replace_layer_norms_with_legacy_tf(model: torch.nn.Module) -> None:
    replacements = 0

    def visit(module: torch.nn.Module) -> None:
        nonlocal replacements
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.LayerNorm):
                setattr(module, name, _LegacyTFLayerNorm(child))
                replacements += 1
            else:
                visit(child)

    visit(model)
    if replacements == 0:
        raise ValueError(
            "legacy_tf LayerNorm requested but the model has no LayerNorm modules"
        )


def _replace_bert_execution_with_legacy_exact(model: torch.nn.Module) -> None:
    bert = getattr(model, "bert", None)
    embeddings = getattr(bert, "embeddings", None)
    encoder = getattr(bert, "encoder", None)
    layers = getattr(encoder, "layer", None)
    predictions = getattr(getattr(model, "cls", None), "predictions", None)
    prediction_transform = getattr(predictions, "transform", None)
    if embeddings is None or layers is None or prediction_transform is None:
        raise ValueError("legacy_tf BERT execution requires masked-LM BERT modules")
    if getattr(embeddings, "position_embedding_type", "absolute") != "absolute":
        raise ValueError("legacy_tf BERT execution requires absolute position embeddings")
    embeddings.forward = MethodType(_legacy_bert_embeddings_forward, embeddings)
    replacements = 0
    for layer in layers:
        intermediate = getattr(layer, "intermediate", None)
        if intermediate is None or not hasattr(intermediate, "intermediate_act_fn"):
            raise ValueError("legacy_tf BERT layer has no intermediate activation")
        intermediate.intermediate_act_fn = _LegacyExactBertGELU()
        replacements += 1
    if not hasattr(prediction_transform, "transform_act_fn"):
        raise ValueError("legacy_tf BERT masked-LM head has no activation")
    prediction_transform.transform_act_fn = _LegacyExactBertGELU()
    replacements += 1
    config = cast(_BertConfig, model.config)
    if replacements != int(config.num_hidden_layers) + 1:
        raise ValueError("legacy_tf BERT GELU replacement count is inconsistent")


def _apply_transformers_compatibility(
    model: torch.nn.Module, environment: EnvironmentConfig
) -> torch.nn.Module:
    implementation = environment.model.layer_norm_implementation
    if implementation == "native":
        return model
    if implementation != "legacy_tf":
        raise ValueError(f"unknown LayerNorm implementation: {implementation}")
    if getattr(getattr(model, "config", None), "model_type", None) != "bert":
        raise ValueError("legacy_tf LayerNorm is only supported for BERT models")
    _replace_layer_norms_with_legacy_tf(model)
    _replace_bert_execution_with_legacy_exact(model)
    return model
