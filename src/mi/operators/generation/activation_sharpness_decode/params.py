from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mi.operators.generation.dola.params import DolaGenerationParams, DolaScoringParams
from mi.operators.shared.params import (
    NonNegativeFloat,
    NonNegativeInt,
    StrictParams,
)


class ActivationSharpnessDecodeParams(StrictParams):
    task: Literal["generate", "score_candidates"]
    info_layer: NonNegativeInt
    projection: Literal["raw_model_output_head"] = "raw_model_output_head"
    prompt_scope: Literal["all_valid"] = "all_valid"
    sharpness_scope: Literal["prompt_only", "joint_teacher_forced"] | None = None
    sharpness: Literal["prompt_position_entropy"] = "prompt_position_entropy"
    alpha: NonNegativeFloat
    relative_top: Annotated[float, Field(gt=0, le=1)] = 0.1
    base_method: Literal["mature", "dola_dynamic"] = "mature"
    premature_layers: list[NonNegativeInt] = Field(default_factory=list)
    mature_layer: NonNegativeInt | Literal["final"] = "final"
    dola_divergence: Literal["jsd", "reverse_jsd"] = "jsd"
    generation: DolaGenerationParams | None = None
    scoring: DolaScoringParams | None = None

    @model_validator(mode="after")
    def validate_sharpness_task(self) -> ActivationSharpnessDecodeParams:
        required_scope: Literal["prompt_only", "joint_teacher_forced"]
        if self.task == "generate":
            required_scope = "prompt_only"
        else:
            required_scope = "joint_teacher_forced"
        if self.sharpness_scope is None:
            self.sharpness_scope = required_scope
        elif self.sharpness_scope != required_scope:
            raise ValueError(f"{self.task} requires sharpness_scope={required_scope}")
        if self.task == "generate" and self.scoring is not None:
            raise ValueError("generate does not accept scoring")
        if self.task == "score_candidates" and self.generation is not None:
            raise ValueError("score_candidates does not accept generation")
        return self
