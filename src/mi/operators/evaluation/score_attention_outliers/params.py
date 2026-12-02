from __future__ import annotations

from typing import Literal

from mi.operators.shared.params import (
    PositiveFloat,
    PositiveInt,
    StrictParams,
    UnitFloat,
)


class ScoreAttentionOutliersParams(StrictParams):
    query_reduction: Literal["max", "mean", "sum"]
    head_aggregation: Literal["none", "mean", "max", "mean_before_scoring"]
    threshold_rule: Literal["baseline_multiplier", "mean_multiplier", "sequence_fraction"]
    key_baseline: Literal["mean", "median"]
    threshold_multiplier: PositiveFloat = 1000.0
    sequence_fraction: UnitFloat = 0.0
    comparison: Literal["gt", "ge"]
    top_k_keys: PositiveInt
