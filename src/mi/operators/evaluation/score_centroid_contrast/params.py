from __future__ import annotations

from typing import Any, Literal

from mi.operators.shared.params import (
    GroupValue,
    NonNegativeInt,
    StrictParams,
)


class ScoreCentroidContrastParams(StrictParams):
    layer: NonNegativeInt
    component: Literal["layer.input", "layer.output"]
    span_field: str
    token_selector: Any
    native_token_mean: bool = False
    threshold: float
    positive_label: GroupValue
    negative_label: GroupValue
    ground_truth_field: str | None = None
