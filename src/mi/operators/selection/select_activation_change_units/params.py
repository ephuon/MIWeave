from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    LayerList,
    PositiveInt,
    StrictParams,
)


class TopKUnitChangeSelectionParams(StrictParams):
    mode: Literal["top_k"]
    k: PositiveInt


class TopFractionUnitChangeSelectionParams(StrictParams):
    mode: Literal["top_fraction"]
    fraction: Annotated[float, Field(gt=0, le=1)]


UnitChangeSelectionParams = Annotated[
    TopKUnitChangeSelectionParams | TopFractionUnitChangeSelectionParams,
    Field(discriminator="mode"),
]


class SelectActivationChangeUnitsParams(StrictParams):
    component: Literal["mlp.post_activation"] = "mlp.post_activation"
    layers: LayerList = "all"
    token_scope: Literal["prompt_all", "prompt_last", "completion"] = "completion"
    max_new_tokens: PositiveInt | None = None
    stop_on_eos: bool | None = None
    selection: UnitChangeSelectionParams

    @model_validator(mode="after")
    def validate_token_scope(self) -> SelectActivationChangeUnitsParams:
        if self.token_scope == "completion":
            if self.max_new_tokens is None:
                self.max_new_tokens = 128
            if self.stop_on_eos is None:
                self.stop_on_eos = True
        elif {"max_new_tokens", "stop_on_eos"} & self.model_fields_set:
            raise ValueError("max_new_tokens and stop_on_eos are only valid for completion scope")
        return self
