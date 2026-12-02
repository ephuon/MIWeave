from __future__ import annotations

from typing import Any, Literal

from mi.operators.shared.params import (
    NonNegativeInt,
    StrictParams,
)


class BuildContrastiveMeanDirectionParams(StrictParams):
    positive_member: str
    negative_member: str
    component: Literal["layer.input", "layer.output"]
    layer: NonNegativeInt
    tokens: Any
    aggregation: Literal["mean_paired_difference"] = "mean_paired_difference"
    normalization: Literal["none", "l2"] = "l2"
