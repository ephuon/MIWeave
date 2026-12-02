from __future__ import annotations

from typing import Literal

from pydantic import field_validator, model_validator

from mi.operators.shared.params import (
    StrictParams,
    _unique,
)


class EvaluateGenerationsParams(StrictParams):
    match: Literal["exact", "contains_any"] = "exact"
    case_sensitive: bool = True
    strip_whitespace: bool | None = None
    strip: bool | None = None
    group_by: list[str] | None = None

    @field_validator("group_by")
    @classmethod
    def group_dimensions_are_unique(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else _unique(value, "group_by")

    @model_validator(mode="after")
    def strip_aliases_agree(self) -> EvaluateGenerationsParams:
        if (
            self.strip is not None
            and self.strip_whitespace is not None
            and self.strip != self.strip_whitespace
        ):
            raise ValueError("strip and strip_whitespace disagree")
        return self
