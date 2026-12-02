from __future__ import annotations

from typing import Literal

from pydantic import field_validator, model_validator

from mi.operators.editing._params import OptimizationCompatParams, _merge_optimization_compat
from mi.operators.shared.params import (
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictParams,
)


class RomeComputeUpdateParams(StrictParams):
    layer: NonNegativeInt
    preconditioning_solver: Literal["stable_solve", "repository_inverse"] = "stable_solve"
    optimization: OptimizationCompatParams | None = None
    optimization_steps: PositiveInt = 20
    learning_rate: PositiveFloat = 0.5
    weight_decay: NonNegativeFloat = 0.5
    kl_factor: NonNegativeFloat = 0.0625
    clamp_norm_factor: PositiveFloat = 4.0
    early_stop_loss: NonNegativeFloat | None = 0.05
    preservation_template: str = "{subject} is a"
    emit_diagnostics: bool = False

    @field_validator("preservation_template")
    @classmethod
    def valid_template(cls, value: str) -> str:
        if not value or value.count("{subject}") != 1:
            raise ValueError("preservation_template must contain {subject} exactly once")
        return value

    @model_validator(mode="after")
    def merge_optimization_compat(self) -> RomeComputeUpdateParams:
        _merge_optimization_compat(self)
        return self
