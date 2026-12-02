from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import uuid4

import torch

from mi.models.coordinates import (
    ModelCapabilities,
    ModelComponent,
    ModelCoordinate,
    ModelParameterComponent,
    ParameterCoordinate,
)

_COMMON = frozenset(
    {
        ModelComponent.EMBEDDING_OUTPUT,
        ModelComponent.LAYER_INPUT,
        ModelComponent.ATTENTION_OUTPUT,
        ModelComponent.MLP_INPUT,
        ModelComponent.MLP_NONLINEARITY_OUTPUT,
        ModelComponent.MLP_POST_ACTIVATION,
        ModelComponent.MLP_OUTPUT,
        ModelComponent.LAYER_OUTPUT,
    }
)


def transformers_capabilities(family: str) -> ModelCapabilities:
    if family not in {
        "gpt2",
        "gptj",
        "gpt_neo",
        "bert",
        "llama",
        "mistral",
        "phi",
        "gemma",
        "gemma2",
        "qwen2",
    }:
        raise ValueError(f"unsupported Transformers architecture: {family}")
    components = set(_COMMON)
    supports_attention_capture = family in {"llama", "mistral", "phi"}
    if supports_attention_capture:
        components.update({ModelComponent.ATTENTION_LOGITS, ModelComponent.ATTENTION_PROBABILITIES})
    return ModelCapabilities(
        frozenset(components),
        supports_intermediate_logits=family != "bert",
        supports_kv_cache_intervention=family != "bert",
        supports_weight_updates=True,
        supports_mlp_unit_intervention=True,
        supports_attention_capture=supports_attention_capture,
        supports_residual_intervention=True,
        supports_residual_writer_inventory=family not in {"bert", "gpt_neo"},
        supports_output_projection=family != "bert",
        supports_attention_head_intervention=family
        in {"gpt2", "gptj", "bert", "llama", "mistral", "qwen2"},
        supports_checkpoint_restore=True,
        supports_representation_training=family != "bert",
    )


class Replacement(Protocol):
    def __call__(self, value: torch.Tensor) -> torch.Tensor: ...


@dataclass
class TransformersAdapter:
    # Architecture-specific attributes are provided dynamically by
    # Hugging Face model subclasses rather than torch.nn.Module itself.
    model: Any

    @property
    def family(self) -> str:
        model_type = getattr(getattr(self.model, "config", None), "model_type", "")
        if model_type in {
            "gpt2",
            "gptj",
            "gpt_neo",
            "bert",
            "llama",
            "mistral",
            "phi",
            "gemma",
            "gemma2",
            "qwen2",
        }:
            return model_type
        raise ValueError(f"unsupported Transformers architecture: {model_type or type(self.model)}")

    @property
    def capabilities(self) -> ModelCapabilities:
        return transformers_capabilities(self.family)

    @contextmanager
    def attention_capture_mode(
        self, coordinate: ModelCoordinate
    ) -> Iterator[dict[int, tuple[torch.Tensor, torch.Tensor]] | None]:
        """Temporarily expose eager probabilities or post-RoPE QK logits.

        The custom attention implementation is registered under a unique name and
        removed in ``finally`` so concurrent model instances and failed forwards do
        not inherit MI capture state.
        """

        self.capabilities.require(coordinate)
        setter = getattr(self.model, "set_attn_implementation", None)
        if not callable(setter):
            raise ValueError(
                "this Transformers version cannot select eager attention for probability capture"
            )
        original = getattr(self.model.config, "_attn_implementation", None)
        if not isinstance(original, str) or not original:
            raise ValueError("model does not declare its active attention implementation")
        if coordinate.component is ModelComponent.ATTENTION_PROBABILITIES:
            try:
                setter("eager")
                yield None
            finally:
                setter(original)
            return

        if coordinate.component is not ModelComponent.ATTENTION_LOGITS:
            raise ValueError(f"unsupported attention capture coordinate: {coordinate.component}")

        from transformers.modeling_utils import AttentionInterface

        captures: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        implementation = f"mi_attention_logits_{uuid4().hex}"

        def capture_attention_forward(
            module: torch.nn.Module,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attention_mask: torch.Tensor | None,
            scaling: float,
            dropout: float = 0.0,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
                raise ValueError("attention logits require rank-4 query/key/value tensors")
            if query.shape[0] != key.shape[0] or key.shape[:2] != value.shape[:2]:
                raise ValueError("attention query/key/value batch or head axes do not match")
            if query.shape[-2] != key.shape[-2]:
                raise ValueError("attention logits capture does not accept decode-cache shapes")
            groups = int(getattr(module, "num_key_value_groups", 0))
            if groups < 1 or query.shape[1] != key.shape[1] * groups:
                raise ValueError("attention key/value head grouping is invalid")
            if groups > 1:
                batch, heads, length, width = key.shape
                key_states = (
                    key[:, :, None, :, :]
                    .expand(batch, heads, groups, length, width)
                    .reshape(batch, heads * groups, length, width)
                )
                value_states = (
                    value[:, :, None, :, :]
                    .expand(batch, heads, groups, length, width)
                    .reshape(batch, heads * groups, length, width)
                )
            else:
                key_states, value_states = key, value

            raw_logits = torch.matmul(query, key_states.transpose(2, 3)) * float(scaling)
            query_length, key_length = raw_logits.shape[-2:]
            if attention_mask is None:
                valid = torch.ones(
                    (raw_logits.shape[0], 1, query_length, key_length),
                    dtype=torch.bool,
                    device=raw_logits.device,
                ).tril()
                masked_logits = raw_logits.masked_fill(~valid, torch.finfo(raw_logits.dtype).min)
            else:
                causal_mask = attention_mask[:, :, :query_length, :key_length]
                if causal_mask.shape[-2:] != (query_length, key_length):
                    raise ValueError("attention mask does not cover captured query/key coordinates")
                valid = causal_mask >= 0
                masked_logits = raw_logits + causal_mask
            if valid.shape[1] == 1 and raw_logits.shape[1] != 1:
                valid = valid.expand(-1, raw_logits.shape[1], -1, -1)
            if valid.shape != raw_logits.shape:
                raise ValueError("attention validity mask does not match captured logits")
            if not torch.isfinite(raw_logits[valid]).all():
                raise ValueError("valid attention logits must be finite")

            layer = getattr(module, "layer_idx", None)
            if not isinstance(layer, int) or layer < 0:
                raise ValueError("attention module does not expose a valid layer index")
            captures[layer] = (
                raw_logits.detach().float().cpu(),
                valid.detach().cpu(),
            )

            probabilities = torch.softmax(masked_logits, dim=-1, dtype=torch.float32).to(
                query.dtype
            )
            probabilities = torch.nn.functional.dropout(
                probabilities, p=dropout, training=module.training
            )
            attention_output = torch.matmul(probabilities, value_states)
            return attention_output.transpose(1, 2).contiguous(), probabilities

        if implementation in AttentionInterface._global_mapping:
            raise ValueError("temporary attention implementation name collision")
        AttentionInterface.register(implementation, capture_attention_forward)
        try:
            setter(implementation)
            yield captures
        finally:
            setter(original)
            AttentionInterface._global_mapping.pop(implementation, None)

    @property
    def num_layers(self) -> int:
        return len(self._blocks())

    def attention_head_count(self, stage: str) -> int:
        config = self.model.config
        query_heads = int(getattr(config, "num_attention_heads", getattr(config, "n_head", 0)))
        key_value_heads = int(getattr(config, "num_key_value_heads", query_heads))
        if stage == "q_pre_rope":
            return query_heads
        if stage in {"k_pre_rope", "value_head_output"}:
            return key_value_heads
        raise ValueError(f"unsupported attention stage: {stage}")

    def _attention_stage_module(self, layer: int, stage: str) -> tuple[Any, int, int]:
        if layer < 0 or layer >= self.num_layers:
            raise ValueError("attention layer is out of range")
        block = self._blocks()[layer]
        query_heads = self.attention_head_count("q_pre_rope")
        hidden = int(
            getattr(self.model.config, "hidden_size", getattr(self.model.config, "n_embd", 0))
        )
        head_dim = hidden // query_heads
        if self.family == "gpt2":
            offsets = {"q_pre_rope": 0, "k_pre_rope": hidden, "value_head_output": 2 * hidden}
            return block.attn.c_attn, offsets[stage], head_dim
        if self.family == "gptj":
            module = {
                "q_pre_rope": block.attn.q_proj,
                "k_pre_rope": block.attn.k_proj,
                "value_head_output": block.attn.v_proj,
            }[stage]
            return module, 0, head_dim
        if self.family == "bert":
            module = {
                "q_pre_rope": block.attention.self.query,
                "k_pre_rope": block.attention.self.key,
                "value_head_output": block.attention.self.value,
            }[stage]
            return module, 0, head_dim
        attention = block.self_attn
        module = {
            "q_pre_rope": attention.q_proj,
            "k_pre_rope": attention.k_proj,
            "value_head_output": attention.v_proj,
        }[stage]
        return module, 0, head_dim

    @contextmanager
    def replace_attention_head(
        self, layer: int, head: int, stage: str, replacement: Replacement
    ) -> Iterator[None]:
        count = self.attention_head_count(stage)
        if head < 0 or head >= count:
            raise ValueError("attention head is out of range for the requested stage")
        module, offset, head_dim = self._attention_stage_module(layer, stage)
        start, stop = offset + head * head_dim, offset + (head + 1) * head_dim

        def hook(_module: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            if not isinstance(output, torch.Tensor):
                raise ValueError("attention projection did not return a tensor")
            selected = output[..., start:stop]
            candidate = replacement(selected)
            if candidate.shape != selected.shape or not torch.isfinite(candidate).all():
                raise ValueError("attention head replacement is invalid")
            result = output.clone()
            result[..., start:stop] = candidate.to(output)
            return result

        handle = module.register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    def attention_projection_inventory(
        self, layer: int, head: int, projections: list[str]
    ) -> list[dict[str, Any]]:
        if layer < 0 or layer >= self.num_layers:
            raise ValueError("attention layer is out of range")
        query_heads = self.attention_head_count("q_pre_rope")
        kv_heads = self.attention_head_count("k_pre_rope")
        hidden = int(
            getattr(self.model.config, "hidden_size", getattr(self.model.config, "n_embd", 0))
        )
        head_dim = hidden // query_heads
        rows: list[dict[str, Any]] = []
        if self.family == "gpt2":
            for projection in projections:
                count = query_heads
                if head >= count:
                    raise ValueError("attention projection head is out of range")
                if projection in {"q", "k", "v"}:
                    offset = {"q": 0, "k": hidden, "v": 2 * hidden}[projection]
                    rows.append(
                        {
                            "name": f"transformer.h.{layer}.attn.c_attn.weight",
                            "axis": 1,
                            "start": offset + head * head_dim,
                            "stop": offset + (head + 1) * head_dim,
                            "projection": projection,
                        }
                    )
                else:
                    rows.append(
                        {
                            "name": f"transformer.h.{layer}.attn.c_proj.weight",
                            "axis": 0,
                            "start": head * head_dim,
                            "stop": (head + 1) * head_dim,
                            "projection": projection,
                        }
                    )
            return rows
        prefix = (
            "transformer.h"
            if self.family == "gptj"
            else ("bert.encoder.layer" if self.family == "bert" else "model.layers")
        )
        attention_name = (
            "attn"
            if self.family == "gptj"
            else ("attention.self" if self.family == "bert" else "self_attn")
        )
        names = {
            "q": "q_proj",
            "k": "k_proj",
            "v": "v_proj",
            "o": "out_proj" if self.family == "gptj" else "o_proj",
        }
        if self.family == "bert":
            names = {"q": "query", "k": "key", "v": "value", "o": "attention.output.dense"}
        for projection in projections:
            count = query_heads if projection in {"q", "o"} else kv_heads
            if head >= count:
                raise ValueError("attention projection head is out of range")
            name = f"{prefix}.{layer}.{attention_name}.{names[projection]}.weight"
            axis = 1 if projection == "o" else 0
            rows.append(
                {
                    "name": name,
                    "axis": axis,
                    "start": head * head_dim,
                    "stop": (head + 1) * head_dim,
                    "projection": projection,
                }
            )
        return rows

    def residual_writer_inventory(self) -> list[dict[str, Any]]:
        if self.family == "gpt2":
            rows = [{"name": "transformer.wte.weight", "axis": 1}]
            for layer in range(self.num_layers):
                rows.extend(
                    [
                        {"name": f"transformer.h.{layer}.attn.c_proj.weight", "axis": 1},
                        {"name": f"transformer.h.{layer}.mlp.c_proj.weight", "axis": 1},
                    ]
                )
            return rows
        if self.family == "gptj":
            rows = [{"name": "transformer.wte.weight", "axis": 1}]
            for layer in range(self.num_layers):
                rows.extend(
                    [
                        {"name": f"transformer.h.{layer}.attn.out_proj.weight", "axis": 0},
                        {"name": f"transformer.h.{layer}.mlp.fc_out.weight", "axis": 0},
                    ]
                )
            return rows
        if self.family == "bert":
            raise ValueError("BERT has no causal residual-writer inventory")
        rows = [{"name": "model.embed_tokens.weight", "axis": 1}]
        for layer in range(self.num_layers):
            rows.extend(
                [
                    {"name": f"model.layers.{layer}.self_attn.o_proj.weight", "axis": 0},
                    {"name": f"model.layers.{layer}.mlp.down_proj.weight", "axis": 0},
                ]
            )
        return rows

    def _blocks(self) -> Any:
        if self.family in {"gpt2", "gptj", "gpt_neo"}:
            return self.model.transformer.h
        if self.family == "bert":
            return self.model.bert.encoder.layer
        if self.family == "phi":
            return self.model.model.layers
        return self.model.model.layers

    def _module_for(self, coordinate: ModelCoordinate) -> tuple[torch.nn.Module, bool]:
        self.capabilities.require(coordinate)
        if coordinate.component is ModelComponent.EMBEDDING_OUTPUT:
            if self.family in {"gpt2", "gptj", "gpt_neo"}:
                return self.model.transformer.drop, False
            if self.family == "bert":
                return self.model.bert.embeddings, False
            return self.model.model.embed_tokens, False
        assert coordinate.layer is not None
        blocks = self._blocks()
        if coordinate.layer >= len(blocks):
            raise ValueError(f"block layer out of range: {coordinate.layer}")
        block = blocks[coordinate.layer]
        if coordinate.component is ModelComponent.LAYER_INPUT:
            return block, True
        if coordinate.component is ModelComponent.LAYER_OUTPUT:
            return block, False
        if coordinate.component is ModelComponent.MLP_INPUT:
            if self.family in {"gpt2", "gptj", "gpt_neo"}:
                return block.mlp, True
            if self.family == "bert":
                return block.intermediate, True
            return block.mlp, True
        if self.family == "gpt2":
            mapping = {
                ModelComponent.ATTENTION_OUTPUT: block.attn.c_proj,
                ModelComponent.MLP_NONLINEARITY_OUTPUT: block.mlp.act,
                ModelComponent.MLP_POST_ACTIVATION: block.mlp.act,
                ModelComponent.MLP_OUTPUT: block.mlp.c_proj,
            }
        elif self.family == "gptj":
            mapping = {
                ModelComponent.ATTENTION_OUTPUT: block.attn.out_proj,
                ModelComponent.MLP_NONLINEARITY_OUTPUT: block.mlp.act,
                ModelComponent.MLP_POST_ACTIVATION: block.mlp.act,
                ModelComponent.MLP_OUTPUT: block.mlp.fc_out,
            }
        elif self.family == "gpt_neo":
            mapping = {
                ModelComponent.ATTENTION_OUTPUT: block.attn.attention.out_proj,
                ModelComponent.MLP_NONLINEARITY_OUTPUT: block.mlp.act,
                ModelComponent.MLP_POST_ACTIVATION: block.mlp.act,
                ModelComponent.MLP_OUTPUT: block.mlp.c_proj,
            }
        elif self.family == "bert":
            mapping = {
                ModelComponent.ATTENTION_OUTPUT: block.attention.output.dense,
                ModelComponent.MLP_NONLINEARITY_OUTPUT: block.intermediate,
                ModelComponent.MLP_POST_ACTIVATION: block.intermediate,
                ModelComponent.MLP_OUTPUT: block.output.dense,
            }
        elif self.family in {"llama", "mistral", "gemma", "gemma2", "qwen2"}:
            mapping = {
                ModelComponent.ATTENTION_OUTPUT: block.self_attn.o_proj,
                ModelComponent.MLP_NONLINEARITY_OUTPUT: block.mlp.act_fn,
                ModelComponent.MLP_POST_ACTIVATION: block.mlp.down_proj,
                ModelComponent.MLP_OUTPUT: block.mlp.down_proj,
            }
        else:
            mapping = {
                ModelComponent.ATTENTION_OUTPUT: block.self_attn.dense,
                ModelComponent.MLP_NONLINEARITY_OUTPUT: block.mlp.activation_fn,
                ModelComponent.MLP_POST_ACTIVATION: block.mlp.fc2,
                ModelComponent.MLP_OUTPUT: block.mlp.fc2,
            }
        module = mapping.get(coordinate.component)
        if not isinstance(module, torch.nn.Module):
            raise ValueError(
                f"coordinate requires an architecture-specific composite hook: {coordinate}"
            )
        return (
            module,
            coordinate.component is ModelComponent.MLP_POST_ACTIVATION
            and self.family in {"llama", "mistral", "gemma", "gemma2", "qwen2", "phi"},
        )

    @contextmanager
    def capture(self, coordinate: ModelCoordinate) -> Iterator[list[torch.Tensor]]:
        module, pre_hook = self._module_for(coordinate)
        captured: list[torch.Tensor] = []

        def before(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            captured.append(args[0].detach().clone())

        def after(_module: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            captured.append(tensor.detach().clone())

        handle = (
            module.register_forward_pre_hook(before)
            if pre_hook
            else module.register_forward_hook(after)
        )
        try:
            yield captured
        finally:
            handle.remove()

    @contextmanager
    def replace(
        self,
        coordinate: ModelCoordinate,
        replacement: torch.Tensor | Replacement,
    ) -> Iterator[None]:
        module, pre_hook = self._module_for(coordinate)

        def apply(value: torch.Tensor) -> torch.Tensor:
            candidate = replacement(value) if callable(replacement) else replacement
            if candidate.shape != value.shape:
                raise ValueError(
                    f"replacement shape {tuple(candidate.shape)} does not match "
                    f"activation shape {tuple(value.shape)}"
                )
            if not torch.isfinite(candidate).all():
                raise ValueError("replacement activation contains non-finite values")
            return candidate.to(device=value.device, dtype=value.dtype)

        def before(_module: torch.nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            if not args or not isinstance(args[0], torch.Tensor):
                raise ValueError("coordinate pre-hook did not receive a tensor input")
            return (apply(args[0]), *args[1:])

        def after(_module: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, torch.Tensor):
                return apply(output)
            if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
                return (apply(output[0]), *output[1:])
            raise ValueError("coordinate hook did not produce a replaceable tensor")

        handle = (
            module.register_forward_pre_hook(before)
            if pre_hook
            else module.register_forward_hook(after)
        )
        try:
            yield
        finally:
            handle.remove()

    def intermediate_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if not self.capabilities.supports_intermediate_logits:
            raise ValueError(f"{self.family} does not support intermediate logits")
        normalized = self.final_norm(hidden)
        return self.project_logits(normalized)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if not self.capabilities.supports_intermediate_logits:
            raise ValueError(f"{self.family} does not support logit projection")
        return self.model.lm_head(hidden)

    def final_norm(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.family in {"gpt2", "gptj", "gpt_neo"}:
            return self.model.transformer.ln_f(hidden)
        elif self.family == "bert":
            return hidden
        elif self.family == "phi":
            return self.model.model.final_layernorm(hidden)
        return self.model.model.norm(hidden)

    def resolve_parameter(self, coordinate: ParameterCoordinate) -> tuple[str, torch.nn.Parameter]:
        if coordinate.component is ModelParameterComponent.TOKEN_EMBEDDING:
            if self.family in {"gpt2", "gptj", "gpt_neo"}:
                name = "transformer.wte.weight"
            elif self.family == "bert":
                name = "bert.embeddings.word_embeddings.weight"
            else:
                name = "model.embed_tokens.weight"
            parameter = dict(self.model.named_parameters()).get(name)
            if parameter is None:
                raise ValueError(f"model parameter is unavailable: {name}")
            return name, parameter
        if coordinate.component is ModelParameterComponent.UNEMBEDDING:
            if self.family == "bert":
                raise ValueError("BERT does not expose a causal-LM unembedding")
            name = "lm_head.weight"
            parameter = dict(self.model.named_parameters()).get(name)
            if parameter is None:
                raise ValueError(f"model parameter is unavailable: {name}")
            return name, parameter
        if coordinate.component is not ModelParameterComponent.MLP_OUTPUT_PROJECTION:
            raise ValueError(f"unsupported parameter coordinate: {coordinate.component}")
        if coordinate.layer is None:
            raise ValueError("MLP output projection requires an explicit layer")
        blocks = self._blocks()
        if coordinate.layer >= len(blocks):
            raise ValueError(f"parameter layer out of range: {coordinate.layer}")
        if self.family == "gpt2":
            name = f"transformer.h.{coordinate.layer}.mlp.c_proj.weight"
        elif self.family == "gptj":
            name = f"transformer.h.{coordinate.layer}.mlp.fc_out.weight"
        elif self.family == "gpt_neo":
            name = f"transformer.h.{coordinate.layer}.mlp.c_proj.weight"
        elif self.family == "bert":
            name = f"bert.encoder.layer.{coordinate.layer}.output.dense.weight"
        elif self.family in {"llama", "mistral", "gemma", "gemma2", "qwen2"}:
            name = f"model.layers.{coordinate.layer}.mlp.down_proj.weight"
        else:
            name = f"model.layers.{coordinate.layer}.mlp.fc2.weight"
        parameter = dict(self.model.named_parameters()).get(name)
        if parameter is None:
            raise ValueError(f"model parameter is unavailable: {name}")
        return name, parameter

    def public_weight(self, coordinate: ParameterCoordinate) -> torch.Tensor:
        _, parameter = self.resolve_parameter(coordinate)
        # Hugging Face GPT-2 Conv1D stores [input, output]; public linear
        # coordinates are always [output, input].
        return parameter.T if self.family == "gpt2" else parameter

    def public_delta_to_storage(
        self, coordinate: ParameterCoordinate, delta: torch.Tensor
    ) -> torch.Tensor:
        public = self.public_weight(coordinate)
        if tuple(delta.shape) != tuple(public.shape):
            raise ValueError(
                f"public weight update shape mismatch: {tuple(delta.shape)} != "
                f"{tuple(public.shape)}"
            )
        return delta.T if self.family == "gpt2" else delta

    @contextmanager
    def patch_weights(self, updates: dict[str, torch.Tensor]) -> Iterator[None]:
        parameters = dict(self.model.named_parameters())
        originals: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, delta in updates.items():
                    if name not in parameters:
                        raise ValueError(f"unknown model parameter: {name}")
                    parameter = parameters[name]
                    if parameter.shape != delta.shape:
                        raise ValueError(
                            f"weight patch shape mismatch for {name}: "
                            f"{tuple(delta.shape)} != {tuple(parameter.shape)}"
                        )
                    if not torch.isfinite(delta).all():
                        raise ValueError(f"weight patch for {name} contains non-finite values")
                    originals[name] = parameter.detach().clone()
                    parameter.add_(delta.to(parameter.device, parameter.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, original in originals.items():
                    parameters[name].copy_(original)
