from __future__ import annotations

from typing import Literal

from pydantic import field_validator

from mi.operators.shared.params import (
    StrictParams,
    _unique,
)


class AblateAttentionProjectionHeadsParams(StrictParams):
    projections: list[Literal["q", "k", "v", "o"]]
    mode: Literal["zero", "scale", "head_mean"] = "zero"
    scale_factor: float = 0.0

    @field_validator("projections")
    @classmethod
    def valid_projections(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("projections must not be empty")
        return _unique(value, "projections")
