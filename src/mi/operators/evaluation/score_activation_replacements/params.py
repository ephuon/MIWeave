from __future__ import annotations

from typing import Literal

from pydantic import Field

from mi.operators.shared.params import (
    StrictParams,
    _score_metrics,
)


class ScoreActivationReplacementsParams(StrictParams):
    replacement: Literal["zero", "reference"]
    metrics: list[Literal["mean_nll", "perplexity"]] = Field(default_factory=_score_metrics)
    group_by: str | None = None
