from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import generate_with_bounded_direction
from .params import GenerateWithBoundedDirectionParams

IMPLEMENTATION = generate_with_bounded_direction
IMPLEMENTATION_VERSION = "expansion-generate_with_bounded_direction-producer-v2"


def build_definition() -> OperatorDefinition:
    params_model = GenerateWithBoundedDirectionParams
    return OperatorDefinition(
        name="generate_with_bounded_direction",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "directions": PortDefinition(
                "ContrastiveCentroidDirectionSet",
                required=True,
                accepts_many=False,
                accepted_types=frozenset(["ResidualDirectionSet"]),
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "generations": PortDefinition(
                "GenerationTable", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "trace": PortDefinition(
                "DirectionScheduleTrace",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformers"]),
        required_operations=frozenset(
            {ModelOperation.CAUSAL_LM, ModelOperation.RESIDUAL_INTERVENTION}
        ),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
