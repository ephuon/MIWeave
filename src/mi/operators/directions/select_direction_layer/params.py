from __future__ import annotations

from typing import Literal

from mi.operators.shared.params import (
    StrictParams,
)


class SelectDirectionLayerParams(StrictParams):
    strength: float
    objective: str
    minimum_coherence: float
    tie_break: Literal["lower_layer", "higher_layer"]
