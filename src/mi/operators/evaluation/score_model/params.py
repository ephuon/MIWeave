from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator

from mi.operators.shared.params import (
    PositiveInt,
    StrictParams,
    _score_metrics,
    _unique,
)


class ScoreModelParams(StrictParams):
    metrics: list[Literal["mean_nll", "perplexity"]] = Field(default_factory=_score_metrics)
    group_by: str | None = None
    return_token_scores: bool = False
    exclude_intervention_positions: bool = False
    max_input_tokens_per_group: PositiveInt | None = None
    score_span_field: str | None = None

    @field_validator("metrics")
    @classmethod
    def metrics_are_valid(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("metrics must not be empty")
        return _unique(value, "metrics")
