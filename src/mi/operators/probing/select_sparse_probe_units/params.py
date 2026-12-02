from __future__ import annotations

from typing import Literal

from pydantic import Field

from mi.operators.shared.params import (
    GroupValue,
    PositiveFloat,
    PositiveInt,
    StrictParams,
)


class SelectSparseProbeUnitsParams(StrictParams):
    class_field: str
    positive_values: list[GroupValue]
    negative_values: list[GroupValue]
    split_field: str
    train_values: list[GroupValue] = Field(
        default_factory=lambda: ["train"]  # type: ignore[arg-type]
    )
    validation_values: list[GroupValue] = Field(
        default_factory=lambda: ["validation"]  # type: ignore[arg-type]
    )
    test_values: list[GroupValue] = Field(
        default_factory=lambda: ["test"]  # type: ignore[arg-type]
    )
    penalty: Literal["l1"]
    regularization_c: PositiveFloat = 1.0
    solver: Literal["liblinear", "saga"] = "liblinear"
    max_iterations: PositiveInt = 1000
    coefficient_rule: Literal["nonzero", "positive"]
