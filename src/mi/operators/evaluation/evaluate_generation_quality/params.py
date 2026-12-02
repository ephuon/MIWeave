from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    PositiveFloat,
    PositiveInt,
    StrictParams,
    _unique,
)


def _quality_metrics() -> list[Literal["ngram_entropy", "reference_similarity"]]:
    return ["ngram_entropy", "reference_similarity"]


class EvaluateGenerationQualityParams(StrictParams):
    group_by: str | None = None
    metrics: list[Literal["ngram_entropy", "reference_similarity"]] = Field(
        default_factory=_quality_metrics
    )
    ngram_orders: list[PositiveInt] = Field(default_factory=lambda: [2, 3])
    ngram_weights: list[PositiveFloat] = Field(default_factory=lambda: [0.6666666667, 1.3333333333])
    entropy_base: Annotated[float, Field(gt=1)] = 2.0
    text_scope: Literal["continuation", "input_and_continuation"] = "continuation"
    generated_text_normalization: Literal["none", "nfkd_cleanup"] = "none"
    normalization: Literal["none", "nfkd_cleanup"] | None = None
    reference_similarity: bool | None = None

    @model_validator(mode="after")
    def validate_metric_configuration(self) -> EvaluateGenerationQualityParams:
        if not self.metrics:
            raise ValueError("metrics must not be empty")
        _unique(self.metrics, "metrics")
        if not self.ngram_orders or self.ngram_orders != sorted(self.ngram_orders):
            raise ValueError("ngram_orders must be non-empty and strictly increasing")
        _unique(self.ngram_orders, "ngram_orders")
        if len(self.ngram_orders) != len(self.ngram_weights):
            raise ValueError("ngram_orders and ngram_weights must have equal length")
        if self.normalization is not None and (
            self.generated_text_normalization != "none"
            and self.normalization != self.generated_text_normalization
        ):
            raise ValueError("normalization aliases disagree")
        return self
