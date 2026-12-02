from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    NonNegativeFloat,
    NonNegativeInt,
    OpenUnitFloat,
    PositiveFloat,
    PositiveInt,
    StrictParams,
    _unique,
)


class ReFTPositionsParams(StrictParams):
    prefix_count: NonNegativeInt = 1
    suffix_count: NonNegativeInt = 1
    short_prompt_policy: Literal["paper_balanced_truncate"] = "paper_balanced_truncate"


class ReFTTrainInterventionParams(StrictParams):
    method: Literal["loreft"] = "loreft"
    component: Literal["layer.output"] = "layer.output"
    layers: list[NonNegativeInt]
    rank: PositiveInt
    positions: ReFTPositionsParams = Field(default_factory=ReFTPositionsParams)
    share_across_positions: bool = False
    dropout: Annotated[float, Field(ge=0, lt=1)] = 0.0
    epochs: PositiveInt
    learning_rate: PositiveFloat
    batch_size: PositiveInt = 4
    gradient_accumulation_steps: PositiveInt = 1
    weight_decay: NonNegativeFloat = 0.0
    adam_beta1: OpenUnitFloat = 0.9
    adam_beta2: OpenUnitFloat = 0.999
    adam_epsilon: PositiveFloat = 1e-8
    warmup_ratio: Annotated[float, Field(ge=0, lt=1)] = 0.0
    lr_scheduler: Literal["linear"] = "linear"
    max_grad_norm: PositiveFloat = 1.0
    shuffle: bool = True
    drop_last: bool = False

    @model_validator(mode="after")
    def validate_reft(self) -> ReFTTrainInterventionParams:
        if not self.layers:
            raise ValueError("layers must not be empty")
        _unique(self.layers, "layers")
        if self.positions.prefix_count + self.positions.suffix_count == 0:
            raise ValueError("at least one intervention position is required")
        if self.adam_beta1 >= self.adam_beta2:
            raise ValueError("adam_beta1 must be smaller than adam_beta2")
        return self
