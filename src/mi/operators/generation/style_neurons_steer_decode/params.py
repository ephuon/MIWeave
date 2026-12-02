from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictParams,
    UnitFloat,
    _unique,
)


class StyleContrastParams(StrictParams):
    mode: Literal["style_layers", "reference_model"] = "style_layers"
    candidate_layers: Literal["last_four_before_final"] | list[NonNegativeInt] | None = None
    relative_top: UnitFloat = 0.1

    @model_validator(mode="after")
    def validate_candidate_layers(self) -> StyleContrastParams:
        if self.mode == "reference_model" and self.candidate_layers is not None:
            raise ValueError("reference_model contrast does not accept candidate_layers")
        if isinstance(self.candidate_layers, list):
            if len(self.candidate_layers) < 2:
                raise ValueError("candidate_layers requires at least two layers")
            _unique(self.candidate_layers, "candidate_layers")
        return self


class StyleGenerationParams(StrictParams):
    max_new_tokens: PositiveInt = 256
    decoding: Literal["greedy", "sample"] = "greedy"
    temperature: PositiveFloat = 0.9
    top_k: NonNegativeInt = 0
    top_p: Annotated[float, Field(gt=0, le=1)] = 0.95
    repetition_penalty: PositiveFloat = 1.2
    stop_on_eos: bool = True


class StyleNeuronDecodeParams(StrictParams):
    contrast: StyleContrastParams = Field(default_factory=StyleContrastParams)
    generation: StyleGenerationParams | None = None
    max_new_tokens: PositiveInt | None = None
    decoding: Literal["greedy", "sample"] | None = None
    temperature: PositiveFloat | None = None
    top_k: NonNegativeInt | None = None
    top_p: Annotated[float, Field(gt=0, le=1)] | None = None
    repetition_penalty: PositiveFloat | None = None
    stop_on_eos: bool | None = None
    emit_diagnostics: bool = False

    @model_validator(mode="after")
    def nested_and_flat_generation_do_not_mix(self) -> StyleNeuronDecodeParams:
        flat = {
            "max_new_tokens",
            "decoding",
            "temperature",
            "top_k",
            "top_p",
            "repetition_penalty",
            "stop_on_eos",
        }
        if self.generation is not None and flat & self.model_fields_set:
            raise ValueError("use either generation object or flat compatibility fields")
        return self
