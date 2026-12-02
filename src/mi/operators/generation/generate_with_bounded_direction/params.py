from __future__ import annotations

from typing import Any, Literal

from mi.operators.generation.generate_with_unit_intervention.params import (
    UnitInterventionGenerationParams,
)
from mi.operators.shared.params import (
    NonNegativeInt,
    PositiveInt,
)


class GenerateWithBoundedDirectionParams(UnitInterventionGenerationParams):
    source_layer: NonNegativeInt
    target_layers: list[NonNegativeInt]
    target_component: Literal["layer.input", "layer.output"]
    strength: float
    prefill_tokens: Any
    max_generation_forwards: PositiveInt | Literal["all"]
