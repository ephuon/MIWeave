from __future__ import annotations

from mi.operators.registry import (
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import compute_v_information
from .params import ComputeVInformationParams

IMPLEMENTATION = compute_v_information
IMPLEMENTATION_VERSION = "common-model-runtime-v2"


def build_definition() -> OperatorDefinition:
    params_model = ComputeVInformationParams
    return OperatorDefinition(
        name="compute_v_information",
        inputs={
            "predictions": PortDefinition(
                "ProbePredictions", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "metrics": PortDefinition(
                "MetricTable", required=True, accepts_many=False, accepted_types=frozenset([])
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
