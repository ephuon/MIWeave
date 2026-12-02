from __future__ import annotations

from typing import Any, Literal

from mi.operators.shared.params import (
    LayerList,
    PositiveFloat,
    StrictParams,
)


class ComputeCETTContributionsParams(StrictParams):
    component: Literal["mlp.post_activation"]
    layers: LayerList
    regions: Any
    aggregation: Literal["sum", "mean"] = "sum"
    use_absolute_activation: bool = True
    weight_magnitude: Literal["column_l2"] = "column_l2"
    normalizer: Literal["down_projection_output_l2"] = "down_projection_output_l2"
    epsilon: PositiveFloat = 1e-12
