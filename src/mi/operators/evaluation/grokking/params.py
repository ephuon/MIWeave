from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from mi.operators.shared.params import (
    GroupValue,
    NonNegativeInt,
    PositiveInt,
    StrictParams,
)


class MeasureCheckpointSeriesParams(StrictParams):
    operation: str
    modulus: PositiveInt
    input_fields: list[str]
    target_field: str
    split_group: str
    train_value: GroupValue
    test_value: GroupValue
    key_frequencies: list[NonNegativeInt]
    measures: list[str]
    embedding_component: Any = Field(
        default_factory=lambda: {"component": "token_embedding.weight"}
    )
    mlp_component: Any = Field(
        default_factory=lambda: {"component": "mlp.post_activation", "layer": 0}
    )
    unembedding_component: Any = Field(default_factory=lambda: {"component": "unembedding.weight"})
    compute_dtype: Literal["float32", "float64"] = "float64"
