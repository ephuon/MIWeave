from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import compute_activation_second_moment
from .params import ComputeActivationSecondMomentParams

IMPLEMENTATION = compute_activation_second_moment
IMPLEMENTATION_VERSION = "common-model-runtime-v2"


def build_definition() -> OperatorDefinition:
    params_model = ComputeActivationSecondMomentParams
    return OperatorDefinition(
        name="compute_activation_second_moment",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "moment": PortDefinition(
                "ActivationSecondMoment",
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
        required_operations=frozenset({ModelOperation.ACTIVATION_CAPTURE}),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.ASSOCIATIVE_REDUCE,
        parallel_version="parallel-v1",
    )
