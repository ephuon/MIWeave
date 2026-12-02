from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F


class LoReFTOverlay(nn.Module):
    def __init__(self, hidden_size: int, rank: int, *, generator: torch.Generator):
        super().__init__()
        basis = torch.randn((rank, hidden_size), generator=generator)
        basis = torch.linalg.qr(basis.T, mode="reduced").Q.T.contiguous()
        # PyReFT stores a tall [hidden, rank] matrix and constrains its columns;
        # the public formula uses its transpose as row-orthogonal R.
        rotation = nn.Linear(rank, hidden_size, bias=False)
        with torch.no_grad():
            rotation.weight.copy_(basis.T)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.rotation_layer = torch.nn.utils.parametrizations.orthogonal(rotation, "weight")
        self.learned_source = nn.Parameter(basis.clone())
        self.bias = nn.Parameter(torch.zeros(rank))

    @property
    def rotation(self) -> torch.Tensor:
        """Realized row-orthogonal rotation used by the paper LoReFT formula."""
        return cast(torch.Tensor, self.rotation_layer.weight).T

    def forward(self, hidden: torch.Tensor, positions: list[int]) -> torch.Tensor:
        if not positions:
            return hidden
        selected = hidden[:, positions, :]
        compute = selected.to(self.learned_source.dtype)
        correction = F.linear(
            F.linear(compute, self.learned_source, self.bias) - F.linear(compute, self.rotation),
            self.rotation.T,
        )
        result = hidden.clone()
        result[:, positions, :] = selected + correction.to(selected.dtype)
        return result


class TransformersLoReFTModel(nn.Module):
    """Persistent, serializable LoReFT wrapper for supported causal HF models."""

    def __init__(
        self,
        base_model: nn.Module,
        layers: list[int],
        rank: int,
        positions: dict[str, Any],
        *,
        seed: int,
    ):
        super().__init__()
        self.base_model = base_model
        base = cast(Any, base_model)
        self.config = base.config
        blocks = self._blocks()
        hidden_size = int(cast(Any, self.config).hidden_size)
        if rank > hidden_size:
            raise ValueError("LoReFT rank exceeds hidden size")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.reft_overlays = nn.ModuleDict(
            {str(layer): LoReFTOverlay(hidden_size, rank, generator=generator) for layer in layers}
        )
        if any(layer < 0 or layer >= len(blocks) for layer in layers):
            raise ValueError("LoReFT layer is outside the model depth")
        self.layers = list(layers)
        self.prefix_count = int(positions["prefix_count"])
        self.suffix_count = int(positions["suffix_count"])
        self.reft_active_positions: dict[str, list[int]] | None = None

    def _blocks(self) -> Any:
        base = cast(Any, self.base_model)
        model_type = str(base.config.model_type)
        if model_type == "gpt2":
            return base.transformer.h
        if model_type == "gptj":
            return base.transformer.h
        return base.model.layers

    @property
    def model(self) -> Any:
        return cast(Any, self.base_model).model

    @property
    def transformer(self) -> Any:
        return cast(Any, self.base_model).transformer

    @property
    def lm_head(self) -> Any:
        return cast(Any, self.base_model).lm_head

    def get_input_embeddings(self) -> Any:
        return cast(Any, self.base_model).get_input_embeddings()

    def get_output_embeddings(self) -> Any:
        return cast(Any, self.base_model).get_output_embeddings()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is None:
            raise ValueError("LoReFT forward requires input_ids")
        is_decode = kwargs.get("past_key_values") is not None
        handles = []
        if not is_decode:
            sequence_length = int(input_ids.shape[1])
            for layer in self.layers:
                key = str(layer)
                if self.reft_active_positions is not None:
                    selected = self.reft_active_positions.get(key, [])
                else:
                    selected = list(range(min(self.prefix_count, sequence_length)))
                    start = max(len(selected), sequence_length - self.suffix_count)
                    selected.extend(range(start, sequence_length))
                overlay = self.reft_overlays[key]

                def apply(
                    _module: nn.Module,
                    _inputs: Any,
                    output: Any,
                    *,
                    overlay=overlay,
                    selected=selected,
                ) -> Any:
                    hidden = output[0] if isinstance(output, tuple) else output
                    changed = overlay(hidden, selected)
                    return (changed, *output[1:]) if isinstance(output, tuple) else changed

                handles.append(self._blocks()[layer].register_forward_hook(apply))
        try:
            return cast(Any, self.base_model)(*args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
