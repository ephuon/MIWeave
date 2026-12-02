from __future__ import annotations

from typing import Literal

from mi.operators.shared.params import (
    NonNegativeInt,
    StrictParams,
)


class ScoreDirectionProjectionParams(StrictParams):
    component: Literal["layer.output"]
    layer: NonNegativeInt
    span_field: str
    token_reduction: Literal["mean_span", "last"]
    projection: Literal["dot_over_direction_norm", "cosine"]
