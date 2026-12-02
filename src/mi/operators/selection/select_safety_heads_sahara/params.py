from __future__ import annotations

from typing import Any, Literal

from mi.operators.shared.params import (
    LayerList,
    NonNegativeInt,
    PositiveInt,
    StrictParams,
)


class SelectSafetyHeadsSaharaParams(StrictParams):
    search_steps: PositiveInt
    layers: LayerList = "all"
    heads: Literal["all"] | list[NonNegativeInt] = "all"
    stage: Literal["q_pre_rope", "k_pre_rope", "value_head_output"] = "value_head_output"
    mode: Literal["zero", "scale"] = "zero"
    scale_factor: float = 0.0
    representation: Any = None
    subspace_rank: PositiveInt = 1
    comparison: Any = None
    score: Any = None
