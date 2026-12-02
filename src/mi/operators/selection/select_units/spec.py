from __future__ import annotations

from mi.operators.registry import OperatorDefinition, ParallelStrategy, PortDefinition

from .operator import select_units
from .params import SelectUnitsParams

IMPLEMENTATION = select_units
IMPLEMENTATION_VERSION = "paper-model-runtime-v5"


def build_definition() -> OperatorDefinition:
    params_model = SelectUnitsParams
    return OperatorDefinition(
        name="select_units",
        inputs={
            "scores": PortDefinition(
                "UnitScores", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "selection": PortDefinition(
                "Selection", required=True, accepts_many=False, accepted_types=frozenset([])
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
        parallel_strategy=ParallelStrategy.GATHER_THEN_FINALIZE,
        parallel_version="parallel-v1",
    )
