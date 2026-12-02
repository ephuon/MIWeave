from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from mi.operators.shared.params import (
    GroupValue,
    LayerList,
    NonNegativeFloat,
    PositiveFloat,
    StrictParams,
    UnitFloat,
    _unique,
)


class SelectContrastiveDirectionParams(StrictParams):
    positive_value: GroupValue
    negative_value: GroupValue
    nuisance_positive_value: GroupValue | None = None
    nuisance_negative_value: GroupValue | None = None
    layers: LayerList = "all"
    token_offsets_from_end: list[int]
    orthogonalization: Literal["none", "project_out_nuisance", "per_candidate_projection"] = "none"
    orthogonalization_lambda: NonNegativeFloat = 1.0
    normalize_orthogonalized: bool = True
    filter_by_baseline: bool = True
    filter_threshold: float = 0.0
    proxy_epsilon: PositiveFloat = 1e-8
    kl_epsilon: PositiveFloat = 1e-8
    max_kl: NonNegativeFloat | None = None
    min_induce_score: float | None = None
    max_source_layer_fraction: UnitFloat = 1.0

    @model_validator(mode="after")
    def validate_contrastive_values(self) -> SelectContrastiveDirectionParams:
        if self.positive_value == self.negative_value:
            raise ValueError("positive_value and negative_value must differ")
        if not self.token_offsets_from_end:
            raise ValueError("token_offsets_from_end must not be empty")
        _unique(self.token_offsets_from_end, "token_offsets_from_end")
        if any(value >= 0 for value in self.token_offsets_from_end):
            raise ValueError("token_offsets_from_end must use negative Python-style offsets")
        nuisance = (self.nuisance_positive_value, self.nuisance_negative_value)
        if (
            self.orthogonalization in {"project_out_nuisance", "per_candidate_projection"}
            and None in nuisance
        ):
            raise ValueError("nuisance projection requires both nuisance class values")
        return self
