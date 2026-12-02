from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import score_targets
from .params import ScoreTargetsParams

IMPLEMENTATION = score_targets
IMPLEMENTATION_VERSION = "paper-score-targets-layout-v1"


def build_definition() -> OperatorDefinition:
    params_model = ScoreTargetsParams
    return OperatorDefinition(
        name="score_targets",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "planlist": PortDefinition(
                "InterventionPlanList",
                required=False,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
        },
        outputs={
            "scores": PortDefinition(
                "ScoreTable", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformers"]),
        required_operations=frozenset(
            {ModelOperation.ACTIVATION_REPLACEMENT, ModelOperation.MASKED_LM}
        ),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
