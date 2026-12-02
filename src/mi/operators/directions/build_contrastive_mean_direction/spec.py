from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import build_contrastive_mean_direction
from .params import BuildContrastiveMeanDirectionParams

IMPLEMENTATION = build_contrastive_mean_direction
IMPLEMENTATION_VERSION = "toy-paper-golden-v1-selectors-v2"


def build_definition() -> OperatorDefinition:
    params_model = BuildContrastiveMeanDirectionParams
    return OperatorDefinition(
        name="build_contrastive_mean_direction",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "direction": PortDefinition(
                "ResidualDirection", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformers"]),
        required_operations=frozenset({ModelOperation.ACTIVATION_CAPTURE}),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.GATHER_THEN_FINALIZE,
        parallel_version="parallel-v1",
    )
