from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator

from mi.operators.shared.params import (
    StrictParams,
    _unique,
)


def _target_metrics() -> list[Literal["probability", "log_probability"]]:
    return ["probability"]


class ScoreTargetsParams(StrictParams):
    target_field: str = "target"
    group_by: str | None = None
    metrics: list[Literal["probability", "log_probability"]] = Field(
        default_factory=_target_metrics
    )

    @field_validator("metrics")
    @classmethod
    def metrics_are_valid(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("metrics must not be empty")
        return _unique(value, "metrics")
