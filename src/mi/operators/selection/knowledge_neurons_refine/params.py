from __future__ import annotations

from typing import Annotated

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    NonNegativeFloat,
    OpenUnitFloat,
    PositiveInt,
    StrictParams,
)


class KnowledgeNeuronsRefineParams(StrictParams):
    fact_group: str
    relation_group: str
    initial_share: Annotated[float, Field(gt=0, le=1)] = 0.7
    share_step: OpenUnitFloat = 0.05
    target_mean_min: NonNegativeFloat = 2.0
    target_mean_max: NonNegativeFloat = 5.0
    max_iterations: PositiveInt = 6
    min_prompt_occurrences: PositiveInt = 3
    relation_share: Annotated[float, Field(gt=0, le=1)] = 0.1

    @model_validator(mode="after")
    def validate_groups_and_bounds(self) -> KnowledgeNeuronsRefineParams:
        if self.fact_group == self.relation_group:
            raise ValueError("fact_group and relation_group must differ")
        if self.target_mean_min > self.target_mean_max:
            raise ValueError("target_mean_min must not exceed target_mean_max")
        return self
