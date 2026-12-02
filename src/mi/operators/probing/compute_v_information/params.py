from __future__ import annotations

from typing import Annotated

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    PositiveFloat,
    StrictParams,
    _finite,
)


class ComputeVInformationParams(StrictParams):
    log_base: PositiveFloat = 2.0
    probability_offset: Annotated[float, Field(ge=0, lt=1)] | None = None
    epsilon: Annotated[float, Field(ge=0, lt=1)] | None = None

    @model_validator(mode="after")
    def validate_aliases(self) -> ComputeVInformationParams:
        _finite(self.log_base, "log_base")
        if self.log_base == 1:
            raise ValueError("log_base must not equal 1")
        if (
            self.probability_offset is not None
            and self.epsilon is not None
            and self.probability_offset != self.epsilon
        ):
            raise ValueError("probability_offset and epsilon disagree")
        return self
