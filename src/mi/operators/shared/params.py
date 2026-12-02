from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0)]
UnitFloat = Annotated[float, Field(ge=0, le=1)]
OpenUnitFloat = Annotated[float, Field(gt=0, lt=1)]
GroupValue = str | int | bool
LayerList = Literal["all"] | list[NonNegativeInt]
LayerSelection = Literal["all"] | NonNegativeInt | list[NonNegativeInt]


def _unique(values: list[Any], field_name: str) -> list[Any]:
    if len(values) != len({repr(value) for value in values}):
        raise ValueError(f"{field_name} must not contain duplicates")
    return values


def _finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    return value


class StrictParams(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class EmptyParams(StrictParams):
    pass


class TokenSelectorParams(StrictParams):
    mode: Literal["last", "span", "all_valid"] | None = None
    field: str | None = None
    position: Literal["last", "all"] | None = None
    scope: Literal["input", "prefill", "generated"] | None = None

    @model_validator(mode="after")
    def validate_span(self) -> TokenSelectorParams:
        if self.mode == "span" and not self.field:
            raise ValueError("span token selector requires field")
        if self.field is not None and self.mode != "span":
            raise ValueError("token selector field is only valid for mode='span'")
        return self


def _score_metrics() -> list[Literal["mean_nll", "perplexity"]]:
    return ["mean_nll", "perplexity"]
