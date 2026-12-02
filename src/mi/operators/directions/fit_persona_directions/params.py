from __future__ import annotations

from typing import Literal

from mi.operators.shared.params import (
    LayerList,
    StrictParams,
)


class FitPersonaDirectionsParams(StrictParams):
    positive_member: str
    negative_member: str
    positive_response_span_field: str
    negative_response_span_field: str
    component: Literal["layer.output"]
    layers: LayerList
    token_reduction: Literal["mean_span"] = "mean_span"
    record_reduction: Literal["difference_of_means"] = "difference_of_means"
    normalization: Literal["none", "l2"] = "l2"
