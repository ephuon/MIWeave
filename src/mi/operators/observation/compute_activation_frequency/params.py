from __future__ import annotations

from typing import Literal

from pydantic import field_validator, model_validator

from mi.operators.shared.params import (
    LayerSelection,
    PositiveInt,
    StrictParams,
    TokenSelectorParams,
    _finite,
)


class ActivationConditionParams(StrictParams):
    op: Literal["gt"] = "gt"
    value: float = 0.0

    @field_validator("value")
    @classmethod
    def value_is_finite(cls, value: float) -> float:
        return _finite(value, "condition.value")


class ComputeActivationFrequencyParams(StrictParams):
    component: Literal["mlp.post_activation", "mlp.nonlinearity_output"]
    layers: LayerSelection = "all"
    token_selector: TokenSelectorParams | None = None
    group_by: str
    condition: ActivationConditionParams | None = None
    activation_threshold: float | None = None
    max_tokens_per_group: PositiveInt | None = None

    @model_validator(mode="after")
    def validate_threshold_aliases(self) -> ComputeActivationFrequencyParams:
        if self.activation_threshold is not None:
            _finite(self.activation_threshold, "activation_threshold")
        if (
            self.condition is not None
            and self.activation_threshold is not None
            and self.condition.value != self.activation_threshold
        ):
            raise ValueError("condition.value and activation_threshold disagree")
        return self
