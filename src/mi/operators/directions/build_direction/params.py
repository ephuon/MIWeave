from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from mi.operators.shared.params import (
    NonNegativeInt,
    StrictParams,
)


class BuildDirectionParams(StrictParams):
    positive_member: str
    negative_member: str
    component: Literal["residual.pre", "layer.input"] = "residual.pre"
    layer: NonNegativeInt
    alignment: Literal["strict", "right_pad"] = "right_pad"
    padding_token: Literal["space", "tokenizer_pad"] | None = None

    @model_validator(mode="after")
    def validate_members_and_padding(self) -> BuildDirectionParams:
        if self.positive_member == self.negative_member:
            raise ValueError("positive_member and negative_member must differ")
        if self.alignment == "strict" and self.padding_token is not None:
            raise ValueError("strict alignment requires padding_token=null")
        return self
