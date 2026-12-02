from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from mi.operators.shared.params import (
    GroupValue,
    PositiveInt,
    StrictParams,
)


class SelectSourceOnlyParams(StrictParams):
    source_group: GroupValue
    target_group: GroupValue
    k: PositiveInt
    ranking: Literal["style_activation", "pairwise_difference"] = "style_activation"

    @model_validator(mode="after")
    def groups_differ(self) -> SelectSourceOnlyParams:
        if self.source_group == self.target_group:
            raise ValueError("source_group and target_group must differ")
        return self
