from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    StrictParams,
    _unique,
)


class AnalyzeBinnedOutcomesParams(StrictParams):
    outcome_field: str
    x_field: str
    x_edges: list[float]
    y_field: str | None = None
    y_edges: list[float] | None = None
    interval: Literal["left_closed_right_open", "right_closed_left_open"] = "left_closed_right_open"
    underflow: Literal["drop", "separate", "error"] = "drop"
    overflow: Literal["drop", "separate", "separate_bin", "error"] = "drop"
    eligibility_field: str | None = None
    group_by: list[str] = Field(default_factory=list)
    metrics: list[Literal["count", "mean", "rate", "standard_error"]] = Field(
        default_factory=lambda: ["count", "mean"]  # type: ignore[arg-type]
    )

    @model_validator(mode="after")
    def validate_edges(self) -> AnalyzeBinnedOutcomesParams:
        if len(self.x_edges) < 2 or self.x_edges != sorted(self.x_edges):
            raise ValueError("x_edges must be strictly increasing")
        _unique(self.x_edges, "x_edges")
        if (self.y_field is None) != (self.y_edges is None):
            raise ValueError("y_field and y_edges must be provided together")
        return self
