from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from mi.operators.shared.params import (
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictParams,
    UnitFloat,
    _finite,
    _unique,
)


class DolaGenerationParams(StrictParams):
    max_new_tokens: PositiveInt = 256
    decoding: Literal["greedy", "sample"] = "greedy"
    temperature: PositiveFloat = 0.8
    top_p: Annotated[float, Field(gt=0, le=1)] = 0.95
    top_k: NonNegativeInt = 0
    repetition_penalty: PositiveFloat = 1.2
    stop: list[str] = Field(default_factory=list)

    @field_validator("stop")
    @classmethod
    def stops_are_valid(cls, value: list[str]) -> list[str]:
        if any(not item for item in value):
            raise ValueError("stop strings must not be empty")
        return _unique(value, "stop")


class DolaScoringParams(StrictParams):
    normalization: Literal["log_softmax", "none"] = "log_softmax"


class DolaDecodeParams(StrictParams):
    task: Literal["generate", "score_candidates"]
    selection: Literal["none", "fixed", "dynamic"]
    premature_layers: list[NonNegativeInt] = Field(default_factory=list)
    mature_layer: NonNegativeInt | Literal["final"] = "final"
    divergence: Literal["jsd", "reverse_jsd"] = "jsd"
    relative_top: UnitFloat = 0.1
    implausible_score: float | Literal["negative_infinity"] | None = None
    generation: DolaGenerationParams | None = None
    scoring: DolaScoringParams | None = None
    emit_diagnostics: bool = False

    @model_validator(mode="after")
    def validate_task_and_selection(self) -> DolaDecodeParams:
        _unique(self.premature_layers, "premature_layers")
        if self.selection == "none" and self.premature_layers:
            raise ValueError("selection='none' requires no premature_layers")
        if self.selection == "fixed" and len(self.premature_layers) != 1:
            raise ValueError("selection='fixed' requires exactly one premature layer")
        if self.selection == "dynamic" and len(self.premature_layers) < 2:
            raise ValueError("selection='dynamic' requires at least two premature layers")
        if self.task == "generate" and self.scoring is not None:
            raise ValueError("generate task does not accept scoring parameters")
        if self.task == "score_candidates" and self.generation is not None:
            raise ValueError("score_candidates task does not accept generation parameters")
        if isinstance(self.implausible_score, float):
            _finite(self.implausible_score, "implausible_score")
            if self.implausible_score >= 0:
                raise ValueError("numeric implausible_score must be negative")
        return self
