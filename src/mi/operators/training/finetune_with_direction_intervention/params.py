from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from mi.operators.shared.params import (
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictParams,
)


class DirectionAdapterParams(StrictParams):
    type: Literal["lora"]
    rank: PositiveInt
    alpha: PositiveFloat
    dropout: Annotated[float, Field(ge=0, lt=1)] = 0.0
    target_modules: list[str]
    bias: Literal["none"] = "none"


class FinetuneWithDirectionInterventionParams(StrictParams):
    target_layer: NonNegativeInt
    target_component: Literal["layer.input", "layer.output"]
    strength: float
    tokens: Any
    schedule: Literal["every_training_forward"]
    adapter: DirectionAdapterParams
    epochs: PositiveInt
    learning_rate: PositiveFloat
    batch_size: PositiveInt = 4
    gradient_accumulation_steps: PositiveInt = 1
    optimizer: Literal["adamw"] = "adamw"
    scheduler: Literal["linear", "constant"] = "linear"
    checkpoint_policy: Literal["final_only"] = "final_only"
