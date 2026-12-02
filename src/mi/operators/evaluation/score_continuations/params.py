from __future__ import annotations

from pydantic import field_validator, model_validator

from mi.operators.shared.params import (
    GroupValue,
    StrictParams,
    _unique,
)


class ScoreContinuationsParams(StrictParams):
    group_by: str | None = None
    unit_by: str | None = None
    harmonic_mean_groups: list[GroupValue] | None = None

    @field_validator("harmonic_mean_groups")
    @classmethod
    def harmonic_groups_are_unique(cls, value: list[GroupValue] | None) -> list[GroupValue] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("harmonic_mean_groups must not be empty")
        return _unique(value, "harmonic_mean_groups")

    @model_validator(mode="after")
    def grouping_dimensions_differ(self) -> ScoreContinuationsParams:
        if self.group_by is not None and self.group_by == self.unit_by:
            raise ValueError("group_by and unit_by must differ")
        if self.harmonic_mean_groups is not None and self.group_by is None:
            raise ValueError("harmonic_mean_groups requires group_by")
        return self
