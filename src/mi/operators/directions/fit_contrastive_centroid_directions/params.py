from __future__ import annotations

from typing import Any, Literal

from mi.operators.shared.params import (
    GroupValue,
    LayerList,
    StrictParams,
)


class FitContrastiveCentroidDirectionsParams(StrictParams):
    class_field: str
    positive_value: GroupValue
    negative_value: GroupValue
    component: Literal["layer.input", "layer.output"]
    layers: LayerList
    span_field: str
    token_selector: Any
    native_token_mean: bool = False
    direction: Literal["positive_minus_negative", "negative_minus_positive"]
