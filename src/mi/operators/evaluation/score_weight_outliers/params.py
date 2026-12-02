from __future__ import annotations

from typing import Literal

from mi.operators.shared.params import (
    LayerList,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    StrictParams,
)


class ScoreWeightOutliersParams(StrictParams):
    parameter: Literal["mlp.output_projection"]
    layers: LayerList
    statistic: Literal[
        "entry_absolute", "column_max_absolute", "entry_relative", "axis_max_mean_ratio"
    ]
    axis: Literal["input", "output", "row", "column"]
    threshold_multiplier: PositiveFloat = 1000.0
    denominator_epsilon: NonNegativeFloat = 1e-12
    top_k_per_layer: PositiveInt
    max_outliers_per_layer: PositiveInt | None = None
