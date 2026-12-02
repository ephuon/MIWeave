from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import score_activation_replacements
from .params import ScoreActivationReplacementsParams

IMPLEMENTATION = score_activation_replacements
IMPLEMENTATION_VERSION = "expansion-activation-replacements-fp32-loss-v2"


def build_definition() -> OperatorDefinition:
    params_model = ScoreActivationReplacementsParams
    return OperatorDefinition(
        name="score_activation_replacements",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "replacements": PortDefinition(
                "ActivationReplacementSet",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
        },
        outputs={
            "planlist": PortDefinition(
                "InterventionPlanList",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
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
            {ModelOperation.ACTIVATION_REPLACEMENT, ModelOperation.CAUSAL_LM}
        ),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
