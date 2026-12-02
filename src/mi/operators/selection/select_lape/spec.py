from __future__ import annotations

from mi.operators.registry import OperatorDefinition, ParallelStrategy, PortDefinition

from .operator import select_lape
from .params import SelectLapeParams

IMPLEMENTATION = select_lape
IMPLEMENTATION_VERSION = "paper-lape-fp32-topk-v1"


def build_definition() -> OperatorDefinition:
    params_model = SelectLapeParams
    return OperatorDefinition(
        name="select_lape",
        inputs={
            "frequency": PortDefinition(
                "GroupedNeuronScores",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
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
        parallel_strategy=ParallelStrategy.RANK0_ONLY,
        parallel_version="parallel-v1",
    )
