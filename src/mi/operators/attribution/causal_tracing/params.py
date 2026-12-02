from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    LayerSelection,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictParams,
    _unique,
)


def _trace_components() -> list[Literal["state", "mlp", "attention"]]:
    return ["state", "mlp", "attention"]


class CausalTracingNoiseParams(StrictParams):
    mode: Literal["relative_embedding_std", "absolute"] = "relative_embedding_std"
    value: PositiveFloat = 3.0


class CausalTracingParams(StrictParams):
    replicas: Annotated[int, Field(ge=1, le=128)] = 10
    noise: CausalTracingNoiseParams = Field(default_factory=CausalTracingNoiseParams)
    components: list[Literal["state", "mlp", "attention"]] = Field(
        default_factory=_trace_components
    )
    layers: LayerSelection = "all"
    tokens: Literal["all_valid", "subject_last"] | list[NonNegativeInt] = "all_valid"
    window_size: PositiveInt = 10

    @model_validator(mode="after")
    def validate_scans(self) -> CausalTracingParams:
        if not self.components:
            raise ValueError("components must not be empty")
        _unique(self.components, "components")
        if isinstance(self.layers, list):
            if not self.layers:
                raise ValueError("layers must not be empty")
            _unique(self.layers, "layers")
        if isinstance(self.tokens, list):
            if not self.tokens:
                raise ValueError("tokens must not be empty")
            _unique(self.tokens, "tokens")
        return self
