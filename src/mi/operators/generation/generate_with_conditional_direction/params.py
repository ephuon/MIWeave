from __future__ import annotations

from typing import Literal

from mi.operators.shared.params import (
    NonNegativeInt,
    PositiveInt,
    StrictParams,
)


class GenerateWithConditionalDirectionParams(StrictParams):
    condition_layer: NonNegativeInt
    condition_component: Literal["layer.input", "layer.output"]
    condition_reduction: Literal["mean_valid"]
    score_transform: Literal["tanh_projection_cosine"] = "tanh_projection_cosine"
    comparator: Literal["greater_than", "greater_or_equal", "less_than", "less_or_equal"]
    threshold: float
    behavior_layer: NonNegativeInt
    behavior_component: Literal["layer.input", "layer.output"]
    strength: float
    schedule: Literal["prefill_and_decode"]
    strategy: Literal["greedy"]
    max_new_tokens: PositiveInt
    numeric_mode: Literal["canonical", "ibm_cast"] = "canonical"
