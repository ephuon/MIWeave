from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from mi.operators.shared.params import (
    GroupValue,
    NonNegativeFloat,
    OpenUnitFloat,
    PositiveFloat,
    PositiveInt,
    StrictParams,
    _unique,
)


def _probe_controls() -> list[Literal["zero_input"]]:
    return ["zero_input"]


class TrainProbeParams(StrictParams):
    probe: Literal["linear"] = "linear"
    loss_input: Literal["logits", "probabilities"] = "logits"
    group_by: str | None = None
    label_field: str = "label"
    batch_size: PositiveInt | None = None
    learning_rate: PositiveFloat = 0.0001
    weight_decay: NonNegativeFloat = 0.0
    epochs: PositiveInt = 15
    optimizer: Literal["adam"] = "adam"
    train_fraction: OpenUnitFloat = 0.8
    split_field: str | None = None
    train_values: list[GroupValue] | None = None
    validation_values: list[GroupValue] | None = None
    test_values: list[GroupValue] | None = None
    solver: Literal["torch_adam", "liblinear", "lbfgs"] = "torch_adam"
    max_iterations: PositiveInt = 1000
    regularization_c: PositiveFloat = 1.0
    zero_input_control: bool | None = None
    controls: list[Literal["zero_input"]] | None = Field(default_factory=_probe_controls)

    @field_validator("controls")
    @classmethod
    def controls_are_unique(
        cls, value: list[Literal["zero_input"]] | None
    ) -> list[Literal["zero_input"]] | None:
        return None if value is None else _unique(value, "controls")

    @field_validator("split_field")
    @classmethod
    def split_field_is_nonempty(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("split_field must not be empty")
        return value

    @model_validator(mode="after")
    def control_aliases_agree(self) -> TrainProbeParams:
        if (
            "controls" in self.model_fields_set
            and self.controls is not None
            and self.zero_input_control is not None
        ):
            enabled = "zero_input" in self.controls
            if enabled != self.zero_input_control:
                raise ValueError("controls and zero_input_control disagree")
        split_values = (self.train_values, self.validation_values, self.test_values)
        if self.split_field is None and any(value is not None for value in split_values):
            raise ValueError("explicit split values require split_field")
        has_explicit_values = any(value is not None for value in split_values)
        if (
            self.split_field is not None
            and has_explicit_values
            and any(value is None or not value for value in split_values)
        ):
            raise ValueError("explicit split requires non-empty train/validation/test values")
        if self.split_field is not None and all(value is not None for value in split_values):
            flattened = [item for values in split_values for item in values or []]
            _unique(flattened, "split values")
        return self
