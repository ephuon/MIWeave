from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    PositiveInt,
    StrictParams,
    _finite,
)


class SelectUnitsParams(StrictParams):
    threshold: float | None = None
    threshold_ratio: Annotated[float, Field(gt=0, le=1)] | None = None
    threshold_mode: Literal["absolute", "relative"] | None = None
    top_k: PositiveInt | None = None
    per: Literal["record", "group", "global"] | None = None

    @model_validator(mode="after")
    def validate_selection_mode(self) -> SelectUnitsParams:
        criteria = [
            name
            for name in ("threshold", "threshold_ratio", "top_k")
            if getattr(self, name) is not None
        ]
        if not criteria:
            self.threshold_ratio = 0.2
        elif len(criteria) > 1:
            raise ValueError("select exactly one of threshold, threshold_ratio, or top_k")
        if self.threshold is not None:
            _finite(self.threshold, "threshold")
        return self
