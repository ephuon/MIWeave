from __future__ import annotations

from typing import TYPE_CHECKING

from mi.operators.shared.params import (
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    StrictParams,
)

if TYPE_CHECKING:
    from mi.operators.editing.memit.params import MemitComputeUpdatesParams
    from mi.operators.editing.rome.params import RomeComputeUpdateParams


class OptimizationCompatParams(StrictParams):
    optimization_steps: PositiveInt | None = None
    steps: PositiveInt | None = None
    learning_rate: PositiveFloat | None = None
    weight_decay: NonNegativeFloat | None = None
    kl_factor: NonNegativeFloat | None = None
    clamp_norm_factor: PositiveFloat | None = None
    early_stop_loss: NonNegativeFloat | None = None


def _merge_optimization_compat(
    params: RomeComputeUpdateParams | MemitComputeUpdatesParams,
) -> None:
    optimization = params.optimization
    if optimization is None:
        return
    nested_steps = optimization.optimization_steps
    if optimization.steps is not None:
        if nested_steps is not None and nested_steps != optimization.steps:
            raise ValueError("optimization.steps and optimization.optimization_steps disagree")
        nested_steps = optimization.steps
    nested_values = {
        "optimization_steps": nested_steps,
        "learning_rate": optimization.learning_rate,
        "weight_decay": optimization.weight_decay,
        "kl_factor": optimization.kl_factor,
        "clamp_norm_factor": optimization.clamp_norm_factor,
        "early_stop_loss": optimization.early_stop_loss,
    }
    for field_name, nested_value in nested_values.items():
        if nested_value is None:
            continue
        if field_name in params.model_fields_set and getattr(params, field_name) != nested_value:
            raise ValueError(f"optimization.{field_name} and top-level {field_name} disagree")
        setattr(params, field_name, nested_value)
