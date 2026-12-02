from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from mi.operators.shared.params import (
    LayerList,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    StrictParams,
)


class ScoreActivationOutliersParams(StrictParams):
    component: Literal["layer.output", "mlp.post_activation"]
    layers: LayerList = "all"
    relative_baseline: Literal["median", "mean"] = "median"
    relative_multiplier: PositiveFloat | None = None
    median_multiplier: PositiveFloat | None = None
    absolute_threshold: NonNegativeFloat = 100.0
    top_k: PositiveInt = 3
    max_outliers_per_record_layer: PositiveInt

    @model_validator(mode="after")
    def validate_multiplier_alias(self) -> ScoreActivationOutliersParams:
        if self.relative_multiplier is not None and self.median_multiplier is not None:
            raise ValueError("use either relative_multiplier or median_multiplier")
        if self.median_multiplier is not None and self.relative_baseline != "median":
            raise ValueError("median_multiplier requires relative_baseline='median'")
        if self.relative_multiplier is None and self.median_multiplier is None:
            self.relative_multiplier = 1000.0
        return self
