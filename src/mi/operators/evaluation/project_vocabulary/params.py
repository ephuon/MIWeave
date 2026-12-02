from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from mi.operators.shared.params import (
    LayerList,
    PositiveInt,
    StrictParams,
    TokenSelectorParams,
)


class ProjectVocabularyParams(StrictParams):
    component: Literal["layer.output"] = "layer.output"
    layers: LayerList = "all"
    tokens: TokenSelectorParams = Field(default_factory=lambda: TokenSelectorParams(mode="last"))
    normalization: Literal["model_final_norm"] = "model_final_norm"
    head: Literal["model_output"] = "model_output"
    top_k: PositiveInt = 10
    candidate_token_fields: dict[str, Any] = Field(default_factory=dict)
