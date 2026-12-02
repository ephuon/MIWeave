from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Protocol

import torch

from mi.models.adapters.transformer_lens import TransformerLensAdapter
from mi.models.adapters.transformers import Replacement, TransformersAdapter
from mi.models.coordinates import (
    ModelCapabilities,
    ModelComponent,
    ModelCoordinate,
    ModelParameterComponent,
    ParameterCoordinate,
)
from mi.models.handle import ModelHandle, reversible_parameter_patch
from mi.runtime.tokenizer import TokenizerHandle


class ModelAdapter(Protocol):
    @property
    def capabilities(self) -> ModelCapabilities: ...

    @property
    def num_layers(self) -> int: ...

    def capture(self, coordinate: ModelCoordinate) -> Any: ...

    def replace(
        self, coordinate: ModelCoordinate, replacement: torch.Tensor | Replacement
    ) -> Any: ...

    def intermediate_logits(self, hidden: torch.Tensor) -> torch.Tensor: ...

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor: ...

    def final_norm(self, hidden: torch.Tensor) -> torch.Tensor: ...

    def patch_weights(self, updates: dict[str, torch.Tensor]) -> Any: ...

    def resolve_parameter(
        self, coordinate: ParameterCoordinate
    ) -> tuple[str, torch.nn.Parameter]: ...

    def public_weight(self, coordinate: ParameterCoordinate) -> torch.Tensor: ...

    def public_delta_to_storage(
        self, coordinate: ParameterCoordinate, delta: torch.Tensor
    ) -> torch.Tensor: ...

    def attention_head_count(self, stage: str) -> int: ...

    def replace_attention_head(
        self, layer: int, head: int, stage: str, replacement: Replacement
    ) -> Any: ...

    def attention_projection_inventory(
        self, layer: int, head: int, projections: list[str]
    ) -> list[dict[str, Any]]: ...

    def residual_writer_inventory(self) -> list[dict[str, Any]]: ...


@dataclass
class ToyAdapter:
    handle: ModelHandle

    @property
    def model(self) -> Any:
        return self.handle.model

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            frozenset(ModelComponent),
            supports_intermediate_logits=True,
            supports_kv_cache_intervention=False,
            supports_weight_updates=True,
            supports_mlp_unit_intervention=True,
            supports_attention_capture=True,
            supports_residual_intervention=True,
            supports_residual_writer_inventory=True,
            supports_output_projection=True,
            supports_attention_head_intervention=True,
            supports_checkpoint_restore=True,
            supports_representation_training=True,
        )

    @property
    def num_layers(self) -> int:
        return len(self.model.blocks)

    @contextmanager
    def capture(self, coordinate: ModelCoordinate) -> Iterator[list[torch.Tensor]]:
        module, pre_hook = self._module_for(coordinate)
        captured: list[torch.Tensor] = []

        def before(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            captured.append(args[0].detach().clone())

        def after(_module: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            captured.append(tensor.detach().clone())

        hook = (
            module.register_forward_pre_hook(before)
            if pre_hook
            else module.register_forward_hook(after)
        )
        try:
            yield captured
        finally:
            hook.remove()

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
                raise ValueError("replacement activation shape mismatch")
            return candidate.to(value.device, value.dtype)

        def before(_module: torch.nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            return (apply(args[0]), *args[1:])

        def after(_module: torch.nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, tuple):
                return (apply(output[0]), *output[1:])
            return apply(output)

        hook = (
            module.register_forward_pre_hook(before)
            if pre_hook
            else module.register_forward_hook(after)
        )
        try:
            yield
        finally:
            hook.remove()

    def _module_for(self, coordinate: ModelCoordinate) -> tuple[torch.nn.Module, bool]:
        self.capabilities.require(coordinate)
        if coordinate.component is ModelComponent.EMBEDDING_OUTPUT:
            return self.model.embedding, False
        assert coordinate.layer is not None
        if coordinate.layer >= len(self.model.blocks):
            raise ValueError("toy block layer out of range")
        block = self.model.blocks[coordinate.layer]
        if coordinate.component is ModelComponent.LAYER_INPUT:
            return block, True
        if coordinate.component is ModelComponent.LAYER_OUTPUT:
            return block, False
        if coordinate.component in {
            ModelComponent.MLP_NONLINEARITY_OUTPUT,
            ModelComponent.MLP_POST_ACTIVATION,
        }:
            return block.fc_out, True
        if coordinate.component is ModelComponent.MLP_INPUT:
            return block.fc_in, True
        if coordinate.component is ModelComponent.MLP_OUTPUT:
            return block.fc_out, False
        if coordinate.component is ModelComponent.ATTENTION_OUTPUT:
            return block.attention, False
        raise ValueError(f"unsupported toy coordinate: {coordinate}")

    def intermediate_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(hidden)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(hidden)

    def final_norm(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden

    def patch_weights(self, updates: dict[str, torch.Tensor]) -> Any:
        return reversible_parameter_patch(self.handle, updates)

    def resolve_parameter(self, coordinate: ParameterCoordinate) -> tuple[str, torch.nn.Parameter]:
        if coordinate.component is ModelParameterComponent.MLP_OUTPUT_PROJECTION:
            name = f"blocks.{coordinate.layer}.fc_out.weight"
        elif coordinate.component is ModelParameterComponent.TOKEN_EMBEDDING:
            name = "embedding.weight"
        elif coordinate.component is ModelParameterComponent.UNEMBEDDING:
            name = "lm_head.weight"
        else:
            raise ValueError(f"unsupported parameter coordinate: {coordinate.component}")
        parameter = dict(self.model.named_parameters()).get(name)
        if parameter is None:
            raise ValueError(f"model parameter is unavailable: {name}")
        return name, parameter

    def public_weight(self, coordinate: ParameterCoordinate) -> torch.Tensor:
        return self.resolve_parameter(coordinate)[1]

    def public_delta_to_storage(
        self, coordinate: ParameterCoordinate, delta: torch.Tensor
    ) -> torch.Tensor:
        parameter = self.public_weight(coordinate)
        if tuple(parameter.shape) != tuple(delta.shape):
            raise ValueError("public weight update shape mismatch")
        return delta

    def attention_head_count(self, stage: str) -> int:
        if stage not in {"q_pre_rope", "k_pre_rope", "value_head_output"}:
            raise ValueError(f"unsupported attention stage: {stage}")
        return 1

    @contextmanager
    def replace_attention_head(
        self, layer: int, head: int, stage: str, replacement: Replacement
    ) -> Iterator[None]:
        if head != 0:
            raise ValueError("toy model exposes only synthetic head 0")
        if stage not in {"q_pre_rope", "k_pre_rope", "value_head_output"}:
            raise ValueError(f"unsupported attention stage: {stage}")
        coordinate = ModelCoordinate(ModelComponent.ATTENTION_OUTPUT, layer)
        with self.replace(coordinate, replacement):
            yield

    def attention_projection_inventory(
        self, layer: int, head: int, projections: list[str]
    ) -> list[dict[str, Any]]:
        if head != 0 or layer < 0 or layer >= self.num_layers:
            raise ValueError("toy attention head coordinate is out of range")
        unsupported = set(projections) - {"q", "k", "v", "o"}
        if unsupported:
            raise ValueError(f"unsupported projection names: {sorted(unsupported)}")
        return [
            {
                "name": f"blocks.{layer}.attention.weight",
                "axis": 0,
                "start": 0,
                "stop": self.model.blocks[layer].attention.weight.shape[0],
                "projections": sorted(projections),
            }
        ]

    def residual_writer_inventory(self) -> list[dict[str, Any]]:
        rows = [{"name": "embedding.weight", "axis": 1}]
        for layer in range(self.num_layers):
            rows.extend(
                [
                    {"name": f"blocks.{layer}.attention.weight", "axis": 0},
                    {"name": f"blocks.{layer}.fc_out.weight", "axis": 0},
                ]
            )
        return rows


@dataclass
class ModelRuntime:
    handle: ModelHandle
    tokenizer: TokenizerHandle
    adapter: ModelAdapter
    device: torch.device
    dtype: torch.dtype

    @property
    def model(self) -> Any:
        return self.handle.model

    @property
    def capabilities(self) -> ModelCapabilities:
        return self.adapter.capabilities

    @property
    def num_layers(self) -> int:
        return self.adapter.num_layers

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        interventions: list[dict[str, Any]] | None = None,
    ) -> Any:
        input_ids = input_ids.to(self.device)
        if self.handle.identity.backend == "toy":
            logits, activations = self.model(
                input_ids,
                capture=output_hidden_states,
                interventions=interventions,
            )
            return SimpleNamespace(
                logits=logits,
                hidden_states=activations if output_hidden_states else None,
                attentions=None,
                past_key_values=None,
            )
        if self.handle.identity.backend == "transformer_lens":
            if past_key_values is not None or use_cache:
                raise ValueError("TransformerLens v1 runtime does not expose KV-cache decoding")
            logits = self.model(input_ids, return_type="logits")
            return SimpleNamespace(logits=logits, hidden_states=None, past_key_values=None)
        if interventions:
            raise ValueError("Transformers interventions must be installed through adapter hooks")
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "output_hidden_states": output_hidden_states,
            "output_attentions": output_attentions,
            "return_dict": True,
        }
        if self.capabilities.supports_kv_cache_intervention:
            kwargs["use_cache"] = use_cache
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask.to(self.device)
        if past_key_values is not None:
            if not self.capabilities.supports_kv_cache_intervention:
                raise ValueError("model backend does not support past_key_values")
            kwargs["past_key_values"] = past_key_values
        return self.model(**kwargs)

    def capture(self, coordinate: ModelCoordinate) -> Any:
        return self.adapter.capture(coordinate)

    def replace(
        self,
        coordinate: ModelCoordinate,
        replacement: torch.Tensor | Replacement,
    ) -> Any:
        return self.adapter.replace(coordinate, replacement)

    def intermediate_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.adapter.intermediate_logits(hidden)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project a residual stream without applying the model's final norm."""
        return self.adapter.project_logits(hidden)

    def final_norm(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.adapter.final_norm(hidden)

    def patch_weights(self, updates: dict[str, torch.Tensor]) -> Any:
        return self.adapter.patch_weights(updates)

    def resolve_parameter(self, coordinate: ParameterCoordinate) -> tuple[str, torch.nn.Parameter]:
        return self.adapter.resolve_parameter(coordinate)

    def public_weight(self, coordinate: ParameterCoordinate) -> torch.Tensor:
        return self.adapter.public_weight(coordinate)

    def public_delta_to_storage(
        self, coordinate: ParameterCoordinate, delta: torch.Tensor
    ) -> torch.Tensor:
        return self.adapter.public_delta_to_storage(coordinate, delta)

    def attention_head_count(self, stage: str) -> int:
        return self.adapter.attention_head_count(stage)

    def replace_attention_head(
        self, layer: int, head: int, stage: str, replacement: Replacement
    ) -> Any:
        return self.adapter.replace_attention_head(layer, head, stage, replacement)

    def attention_projection_inventory(
        self, layer: int, head: int, projections: list[str]
    ) -> list[dict[str, Any]]:
        return self.adapter.attention_projection_inventory(layer, head, projections)

    def residual_writer_inventory(self) -> list[dict[str, Any]]:
        return self.adapter.residual_writer_inventory()

    def with_handle(self, handle: ModelHandle) -> ModelRuntime:
        if handle.fingerprint == self.handle.fingerprint:
            return self
        if handle.identity.backend != self.handle.identity.backend:
            raise ValueError("model handle backend does not match the execution runtime")
        if handle.identity.architecture != self.handle.identity.architecture:
            raise ValueError("model handle architecture does not match the execution runtime")
        handle.model.to(device=self.device)
        expected_index = self.device.index
        misplaced = [
            name
            for name, tensor in [
                *handle.model.named_parameters(),
                *handle.model.named_buffers(),
            ]
            if tensor.device.type != self.device.type
            or (expected_index is not None and tensor.device.index != expected_index)
        ]
        if misplaced:
            raise ValueError(
                f"derived model contains tensors outside the execution device: {misplaced[:5]}"
            )
        if handle.identity.backend == "toy":
            adapter: ModelAdapter = ToyAdapter(handle)
        elif handle.identity.backend == "transformer_lens":
            adapter = TransformerLensAdapter(handle.model)
        else:
            adapter = TransformersAdapter(handle.model)
        return ModelRuntime(
            handle=handle,
            tokenizer=self.tokenizer,
            adapter=adapter,
            device=self.device,
            dtype=next(handle.model.parameters()).dtype,
        )


def transformers_runtime(
    handle: ModelHandle,
    tokenizer: TokenizerHandle,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> ModelRuntime:
    return ModelRuntime(
        handle=handle,
        tokenizer=tokenizer,
        adapter=TransformersAdapter(handle.model),
        device=device,
        dtype=dtype,
    )
