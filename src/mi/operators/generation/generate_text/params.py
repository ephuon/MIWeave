from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictParams,
)


class GenerateTextParams(StrictParams):
    strategy: Literal["greedy", "sample"] | None = None
    decoding: Literal["greedy", "sample"] | None = None
    max_new_tokens: PositiveInt = 10
    max_total_tokens: PositiveInt | None = None
    stop_on_eos: bool = True
    temperature: PositiveFloat = 1.0
    top_k: NonNegativeInt = 0
    top_p: Annotated[float, Field(gt=0, le=1)] = 1.0
    frequency_penalty: NonNegativeFloat = 0.0
    num_return_sequences: PositiveInt = 1
    emit_trace: bool = False

    @model_validator(mode="after")
    def validate_decoding(self) -> GenerateTextParams:
        if (
            self.strategy is not None
            and self.decoding is not None
            and self.strategy != self.decoding
        ):
            raise ValueError("strategy and decoding disagree")
        mode = self.strategy or self.decoding or "greedy"
        if mode == "greedy" and (
            self.temperature != 1.0
            or self.top_k != 0
            or self.top_p != 1.0
            or self.frequency_penalty != 0.0
            or self.num_return_sequences != 1
        ):
            raise ValueError("greedy decoding requires canonical sampling parameter values")
        return self
