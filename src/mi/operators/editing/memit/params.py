from __future__ import annotations

from pydantic import field_validator, model_validator

from mi.operators.editing._params import OptimizationCompatParams, _merge_optimization_compat
from mi.operators.shared.params import (
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictParams,
    _unique,
)


class MemitComputeUpdatesParams(StrictParams):
    layers: list[NonNegativeInt]
    moment_weight: PositiveFloat
    optimization: OptimizationCompatParams | None = None
    optimization_steps: PositiveInt = 25
    learning_rate: PositiveFloat = 0.5
    weight_decay: NonNegativeFloat = 0.5
    kl_factor: NonNegativeFloat = 0.0625
    clamp_norm_factor: PositiveFloat = 0.75
    early_stop_loss: NonNegativeFloat | None = 0.05
    preservation_template: str = "{subject} is a"
    emit_diagnostics: bool = False

    @field_validator("layers")
    @classmethod
    def layers_are_strictly_increasing(cls, value: list[int]) -> list[int]:
        if not value or value != sorted(value):
            raise ValueError("layers must be non-empty and strictly increasing")
        return _unique(value, "layers")

    @field_validator("preservation_template")
    @classmethod
    def valid_template(cls, value: str) -> str:
        if not value or value.count("{subject}") != 1:
            raise ValueError("preservation_template must contain {subject} exactly once")
        return value

    @model_validator(mode="after")
    def merge_optimization_compat(self) -> MemitComputeUpdatesParams:
        _merge_optimization_compat(self)
        return self
