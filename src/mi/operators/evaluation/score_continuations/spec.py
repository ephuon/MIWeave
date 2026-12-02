from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import score_continuations
from .params import ScoreContinuationsParams

IMPLEMENTATION = score_continuations
IMPLEMENTATION_VERSION = "common-model-runtime-v2"


def build_definition() -> OperatorDefinition:
    params_model = ScoreContinuationsParams
    return OperatorDefinition(
        name="score_continuations",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "evaluation": PortDefinition(
                "ContinuationEvaluation",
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
        required_operations=frozenset({ModelOperation.CAUSAL_LM}),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
