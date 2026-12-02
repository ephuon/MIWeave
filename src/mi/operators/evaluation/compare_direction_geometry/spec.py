from __future__ import annotations

from mi.operators.registry import OperatorDefinition, ParallelStrategy, PortDefinition

from .operator import compare_direction_geometry
from .params import CompareDirectionGeometryParams

IMPLEMENTATION = compare_direction_geometry
IMPLEMENTATION_VERSION = "toy-paper-golden-v1"


def build_definition() -> OperatorDefinition:
    params_model = CompareDirectionGeometryParams
    return OperatorDefinition(
        name="compare_direction_geometry",
        inputs={
            "left": PortDefinition(
                "ContrastiveCentroidDirectionSet",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
            "right": PortDefinition(
                "ContrastiveCentroidDirectionSet",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
        },
        outputs={
            "geometry": PortDefinition(
                "DirectionGeometryTable",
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
        required_operations=frozenset(),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RANK0_ONLY,
        parallel_version="parallel-v1",
    )
