from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    NonNegativeInt,
    PositiveFloat,
    StrictParams,
    _unique,
)


class ACDCParentOrderParams(StrictParams):
    head_index: Literal["descending", "ascending"] = "descending"


class ACDCGraphParams(StrictParams):
    attention_inputs: Literal["split_qkv", "combined"] = "split_qkv"
    position_embeddings: Literal["omit", "include"] = "omit"
    features: Literal["component", "individual"] = "component"
    positions: Literal["shared", "all_valid"] = "shared"


class ACDCDiscoverCircuitParams(StrictParams):
    clean_member: str | None = None
    corrupted_member: str | None = None
    objective: Literal["kl_divergence", "scorer"] = "kl_divergence"
    metric_tokens: Literal["last", "all_valid"] | NonNegativeInt | list[NonNegativeInt] | None = (
        "last"
    )
    patch_source: Literal["corrupted", "zero"] = "corrupted"
    threshold: PositiveFloat
    parent_order: ACDCParentOrderParams = Field(default_factory=ACDCParentOrderParams)
    postprocess: Literal["none", "input_output_paths"] = "none"
    graph: ACDCGraphParams = Field(default_factory=ACDCGraphParams)

    @model_validator(mode="after")
    def validate_patch_source(self) -> ACDCDiscoverCircuitParams:
        if self.patch_source == "corrupted":
            if not self.clean_member or not self.corrupted_member:
                raise ValueError("corrupted patching requires clean_member and corrupted_member")
            if self.clean_member == self.corrupted_member:
                raise ValueError("clean_member and corrupted_member must differ")
        if isinstance(self.metric_tokens, list):
            if not self.metric_tokens:
                raise ValueError("metric_tokens must not be empty")
            _unique(self.metric_tokens, "metric_tokens")
        return self
