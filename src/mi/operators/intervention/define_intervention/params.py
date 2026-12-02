from __future__ import annotations

from typing import Any, Literal

from pydantic import model_validator

from mi.operators.shared.params import (
    GroupValue,
    NonNegativeInt,
    PositiveFloat,
    StrictParams,
    _finite,
    _unique,
)


class DefineInterventionParams(StrictParams):
    mode: Literal["add", "zero", "scale"] | None = None
    action: Literal["add", "zero", "scale"] | None = None
    strength: float | None = None
    factor: PositiveFloat | None = None
    scope: Literal["forward", "prompt_only", "decode_only", "all_generation_steps"] | None = None
    position: Literal["front", "mid", "back"] | None = None
    tokens: Any = "all_valid"
    component: Literal["mlp.post_activation", "mlp.nonlinearity_output"] | None = None
    value: float | None = None
    apply_during: (
        Literal["forward", "prompt_only", "decode_only", "all_generation_steps"] | None
    ) = None
    schedule: Literal["forward", "prompt_only", "decode_only", "all_generation_steps"] | None = None
    alignment: Literal["front", "mid", "back"] | None = None
    target_layer: NonNegativeInt | None = None
    target_component: (
        Literal["layer.input", "layer.output", "attention.output", "mlp.output"] | None
    ) = None
    group_values: list[GroupValue] | None = None

    @model_validator(mode="after")
    def validate_variant(self) -> DefineInterventionParams:
        if self.mode is not None and self.action is not None and self.mode != self.action:
            raise ValueError("mode and action disagree")
        action = self.action or self.mode
        if action is None:
            raise ValueError("action is required")
        schedules = {
            value for value in (self.scope, self.schedule, self.apply_during) if value is not None
        }
        alignments = {value for value in (self.position, self.alignment) if value is not None}
        if len(schedules) > 1 or len(alignments) > 1:
            raise ValueError("intervention compatibility aliases disagree")
        if action == "add":
            if self.strength is None:
                raise ValueError("add intervention requires strength")
            _finite(self.strength, "strength")
            if self.factor is not None or self.value is not None:
                raise ValueError("add intervention does not accept factor/value")
            if schedules and next(iter(schedules)) not in {
                "prompt_only",
                "forward",
                "decode_only",
                "all_generation_steps",
            }:
                raise ValueError("unsupported direction addition schedule")
            if self.component is not None or self.group_values is not None:
                raise ValueError("direction addition does not accept component/group_values")
        elif action == "scale":
            if self.factor is None and self.value is None:
                raise ValueError("scale intervention requires factor")
            if self.value is not None and self.value <= 0:
                raise ValueError("scale intervention value must be positive")
            if self.factor is not None and self.value is not None and self.factor != self.value:
                raise ValueError("factor and value disagree")
            if self.strength is not None:
                raise ValueError("scale intervention does not accept strength")
        elif self.factor is not None or self.value is not None or self.strength is not None:
            raise ValueError("zero intervention does not accept strength/factor/value")
        if action in {"zero", "scale"}:
            if self.target_layer is not None or alignments:
                raise ValueError("unit intervention does not accept target_layer/alignment")
        if isinstance(self.tokens, list):
            if not self.tokens:
                raise ValueError("tokens must not be empty")
            _unique(self.tokens, "tokens")
        if self.group_values is not None:
            if not self.group_values:
                raise ValueError("group_values must not be empty")
            _unique(self.group_values, "group_values")
        return self
