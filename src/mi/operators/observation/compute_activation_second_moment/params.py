from __future__ import annotations

from typing import Literal

from mi.operators.shared.params import (
    NonNegativeInt,
    PositiveInt,
    StrictParams,
)


class ComputeActivationSecondMomentParams(StrictParams):
    component: Literal["mlp.post_activation"]
    layer: NonNegativeInt
    sample_size: PositiveInt | None = None
    sample_mode: Literal["random", "first"] = "random"
