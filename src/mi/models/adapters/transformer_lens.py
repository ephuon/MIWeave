from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from mi.models.coordinates import (
    ModelCapabilities,
    ModelComponent,
    ModelCoordinate,
    ModelParameterComponent,
    ParameterCoordinate,
)


@dataclass
class TransformerLensAdapter:
    model: Any

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            frozenset(ModelComponent),
            supports_intermediate_logits=True,
            supports_kv_cache_intervention=False,
            supports_weight_updates=True,
            supports_mlp_unit_intervention=True,
            supports_residual_intervention=True,
            supports_residual_writer_inventory=True,
            supports_output_projection=True,
            supports_attention_head_intervention=True,
            supports_checkpoint_restore=True,
        )

    @property
    def num_layers(self) -> int:
        return int(self.model.cfg.n_layers)

    def attention_head_count(self, stage: str) -> int:
        if stage not in {"q_pre_rope", "k_pre_rope", "value_head_output"}:
            raise ValueError(f"unsupported attention stage: {stage}")
        if stage in {"k_pre_rope", "value_head_output"}:
            return int(getattr(self.model.cfg, "n_key_value_heads", self.model.cfg.n_heads))
        return int(self.model.cfg.n_heads)

    @contextmanager
    def replace_attention_head(
        self, layer: int, head: int, stage: str, replacement: Any
    ) -> Iterator[None]:
        count = self.attention_head_count(stage)
        if layer < 0 or layer >= self.num_layers or head < 0 or head >= count:
            raise ValueError("TransformerLens attention head coordinate is out of range")
        suffix = {
            "q_pre_rope": "hook_q",
            "k_pre_rope": "hook_k",
            "value_head_output": "hook_v",
        }[stage]
        hook_name = f"blocks.{layer}.attn.{suffix}"

        def apply(value: torch.Tensor, hook: Any) -> torch.Tensor:
            del hook
            selected = value[:, :, head, :]
            candidate = replacement(selected)
            if candidate.shape != selected.shape or not torch.isfinite(candidate).all():
                raise ValueError("TransformerLens attention head replacement is invalid")
            result = value.clone()
            result[:, :, head, :] = candidate.to(value)
            return result

        with self.model.hooks(fwd_hooks=[(hook_name, apply)]):
            yield

    def attention_projection_inventory(
        self, layer: int, head: int, projections: list[str]
    ) -> list[dict[str, Any]]:
        if layer < 0 or layer >= self.num_layers:
            raise ValueError("TransformerLens attention layer is out of range")
        rows = []
        for projection in projections:
            count = self.attention_head_count(
                "q_pre_rope" if projection in {"q", "o"} else "k_pre_rope"
            )
            if head < 0 or head >= count:
                raise ValueError("TransformerLens projection head is out of range")
            name = f"blocks.{layer}.attn.W_{projection.upper()}"
            rows.append(
                {
                    "name": name,
                    "axis": 0,
                    "start": head,
                    "stop": head + 1,
                    "projection": projection,
                }
            )
        return rows

    def residual_writer_inventory(self) -> list[dict[str, Any]]:
        rows = [{"name": "W_E", "axis": 1}]
        parameters = dict(self.model.named_parameters())
        for layer in range(self.num_layers):
            for name, axis in (
                (f"blocks.{layer}.attn.W_O", 2),
                (f"blocks.{layer}.mlp.W_out", 1),
                (f"blocks.{layer}.attn.b_O", 0),
                (f"blocks.{layer}.mlp.b_out", 0),
            ):
                if name in parameters:
                    rows.append({"name": name, "axis": axis})
        return rows

    def hook_name(self, coordinate: ModelCoordinate) -> str:
        self.capabilities.require(coordinate)
        if coordinate.component is ModelComponent.EMBEDDING_OUTPUT:
            return "blocks.0.hook_resid_pre"
        if coordinate.component is ModelComponent.TOKEN_EMBEDDING_OUTPUT:
            return "hook_embed"
        if coordinate.component is ModelComponent.POSITION_EMBEDDING_OUTPUT:
            return "hook_pos_embed"
        if coordinate.component is ModelComponent.MODEL_OUTPUT:
            return "ln_final.hook_normalized"
        assert coordinate.layer is not None
        if coordinate.layer >= self.num_layers:
            raise ValueError(f"TransformerLens layer out of range: {coordinate.layer}")
        mapping = {
            ModelComponent.LAYER_INPUT: "hook_resid_pre",
            ModelComponent.ATTENTION_INPUT: (
                "hook_resid_pre"
                if coordinate.port == "combined"
                else f"hook_{coordinate.port}_input"
            ),
            ModelComponent.ATTENTION_HEAD_RESULT: "attn.hook_result",
            ModelComponent.ATTENTION_OUTPUT: "hook_attn_out",
            ModelComponent.MLP_INPUT: "hook_mlp_in",
            ModelComponent.MLP_NONLINEARITY_OUTPUT: "mlp.hook_post",
            ModelComponent.MLP_POST_ACTIVATION: "mlp.hook_post",
            ModelComponent.MLP_OUTPUT: "hook_mlp_out",
            ModelComponent.LAYER_OUTPUT: "hook_resid_post",
        }
        suffix = mapping[coordinate.component]
        return f"blocks.{coordinate.layer}.{suffix}"

    def _index(self, value: torch.Tensor, coordinate: ModelCoordinate) -> tuple[Any, ...]:
        position: Any = slice(None) if coordinate.position is None else coordinate.position
        feature: Any = slice(None) if coordinate.feature is None else coordinate.feature
        if value.ndim == 4:
            head: Any = slice(None) if coordinate.head is None else coordinate.head
            return (slice(None), position, head, feature)
        if value.ndim == 3:
            return (slice(None), position, feature)
        raise ValueError("TransformerLens coordinate activation has an unsupported rank")

    @contextmanager
    def capture(self, coordinate: ModelCoordinate) -> Iterator[list[torch.Tensor]]:
        captured: list[torch.Tensor] = []

        def save(value: torch.Tensor, hook: Any) -> torch.Tensor:
            del hook
            captured.append(value[self._index(value, coordinate)].detach().clone())
            return value

        with self.model.hooks(fwd_hooks=[(self.hook_name(coordinate), save)]):
            yield captured

    @contextmanager
    def replace(
        self,
        coordinate: ModelCoordinate,
        replacement: torch.Tensor | Any,
    ) -> Iterator[None]:
        def apply(value: torch.Tensor, hook: Any) -> torch.Tensor:
            del hook
            index = self._index(value, coordinate)
            selected = value[index]
            candidate = replacement(selected) if callable(replacement) else replacement
            if candidate.shape != selected.shape:
                raise ValueError("TransformerLens replacement shape mismatch")
            if not torch.isfinite(candidate).all():
                raise ValueError("TransformerLens replacement contains non-finite values")
            result = value.clone()
            result[index] = candidate.to(value.device, value.dtype)
            return result

        with self.model.hooks(fwd_hooks=[(self.hook_name(coordinate), apply)]):
            yield

    def intermediate_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.project_logits(self.final_norm(hidden))

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.unembed(hidden)

    def final_norm(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.ln_final(hidden)

    def resolve_parameter(self, coordinate: ParameterCoordinate) -> tuple[str, torch.nn.Parameter]:
        if coordinate.component is not ModelParameterComponent.MLP_OUTPUT_PROJECTION:
            raise ValueError(f"unsupported parameter coordinate: {coordinate.component}")
        if coordinate.layer is None:
            raise ValueError("MLP output projection requires an explicit layer")
        if coordinate.layer >= self.num_layers:
            raise ValueError("TransformerLens parameter layer out of range")
        name = f"blocks.{coordinate.layer}.mlp.W_out"
        parameter = dict(self.model.named_parameters()).get(name)
        if parameter is None:
            raise ValueError(f"TransformerLens parameter is unavailable: {name}")
        return name, parameter

    def public_weight(self, coordinate: ParameterCoordinate) -> torch.Tensor:
        return self.resolve_parameter(coordinate)[1].T

    def public_delta_to_storage(
        self, coordinate: ParameterCoordinate, delta: torch.Tensor
    ) -> torch.Tensor:
        if tuple(delta.shape) != tuple(self.public_weight(coordinate).shape):
            raise ValueError("TransformerLens public update shape mismatch")
        return delta.T

    @contextmanager
    def patch_weights(self, updates: dict[str, torch.Tensor]) -> Iterator[None]:
        parameters = dict(self.model.named_parameters())
        originals: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, delta in updates.items():
                    if name not in parameters:
                        raise ValueError(f"unknown TransformerLens parameter: {name}")
                    parameter = parameters[name]
                    if parameter.shape != delta.shape:
                        raise ValueError("TransformerLens weight patch shape mismatch")
                    originals[name] = parameter.detach().clone()
                    parameter.add_(delta.to(parameter.device, parameter.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, original in originals.items():
                    parameters[name].copy_(original)
