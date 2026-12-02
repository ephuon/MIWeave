from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from mi.operators.shared.params import (
    NonNegativeInt,
    StrictParams,
    _unique,
)


class CompareDirectionGeometryParams(StrictParams):
    layer_pairs: list[list[NonNegativeInt]]
    measures: list[
        Literal[
            "cosine",
            "absolute_cosine",
            "angle_degrees",
            "l2_distance",
            "left_on_right",
            "right_on_left",
            "orthogonal_residual_fraction",
        ]
    ]

    @model_validator(mode="after")
    def valid_geometry_pairs(self) -> CompareDirectionGeometryParams:
        if not self.layer_pairs or any(len(pair) != 2 for pair in self.layer_pairs):
            raise ValueError("layer_pairs must contain [left_layer, right_layer] pairs")
        _unique(self.layer_pairs, "layer_pairs")
        if not self.measures:
            raise ValueError("measures must not be empty")
        _unique(self.measures, "measures")
        return self
