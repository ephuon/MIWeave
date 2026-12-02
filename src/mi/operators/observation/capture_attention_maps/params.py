from __future__ import annotations

from typing import Literal

from pydantic import field_validator

from mi.operators.shared.params import (
    NonNegativeInt,
    StrictParams,
    _unique,
)


class CaptureAttentionMapsParams(StrictParams):
    layers: list[NonNegativeInt]
    quantity: Literal["logits", "probabilities"]
    head_reduction: Literal["none", "mean", "max"] = "none"

    @field_validator("layers")
    @classmethod
    def valid_attention_layers(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("layers must not be empty")
        return _unique(value, "layers")
