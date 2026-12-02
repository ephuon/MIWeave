from __future__ import annotations

from typing import Any, Literal

from mi.operators.shared.params import (
    NonNegativeInt,
    StrictParams,
)


class FitContrastivePCADirectionParams(StrictParams):
    positive_member: str
    negative_member: str
    component: Literal["layer.input", "layer.output"]
    layer: NonNegativeInt
    tokens: Any
    method: Literal["pca_pairwise"]
    numeric_mode: Literal["canonical", "ibm_cast"] = "canonical"
