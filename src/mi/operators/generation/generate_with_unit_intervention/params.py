from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from mi.operators.shared.params import (
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictParams,
)


class UnitInterventionGenerationParams(StrictParams):
    strategy: Literal["greedy", "sample"]
    max_new_tokens: PositiveInt
    temperature: PositiveFloat = 1.0
    top_p: Annotated[float, Field(gt=0, le=1)] = 1.0
    top_k: NonNegativeInt = 0
    repetition_penalty: PositiveFloat = 1.0
    num_return_sequences: PositiveInt = 1
    stop: list[str] = Field(default_factory=list)
