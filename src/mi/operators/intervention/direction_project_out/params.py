from __future__ import annotations

from typing import Literal

from pydantic import field_validator

from mi.operators.shared.params import (
    LayerList,
    StrictParams,
    _unique,
)


class DirectionProjectOutParams(StrictParams):
    layers: LayerList = "all"
    components: list[Literal["layer.input", "layer.output", "attention.output", "mlp.output"]]
    schedule: Literal["forward", "prompt_only", "decode_only", "all_generation_steps"] = (
        "all_generation_steps"
    )

    @field_validator("components")
    @classmethod
    def valid_project_components(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("components must not be empty")
        return _unique(value, "components")
