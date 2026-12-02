from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    PortDefinition,
)

from .operator import finetune_with_direction_intervention
from .params import FinetuneWithDirectionInterventionParams

IMPLEMENTATION = finetune_with_direction_intervention
IMPLEMENTATION_VERSION = "expansion-direction-training-base-model-v2"


def build_definition() -> OperatorDefinition:
    params_model = FinetuneWithDirectionInterventionParams
    return OperatorDefinition(
        name="finetune_with_direction_intervention",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "direction": PortDefinition(
                "ResidualDirection", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "validation_data": PortDefinition(
                "DatasetView", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "model": PortDefinition(
                "ModelHandle", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "report": PortDefinition(
                "DirectionSteeredTrainingReport",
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
            {ModelOperation.REPRESENTATION_TRAINING, ModelOperation.RESIDUAL_INTERVENTION}
        ),
        allows_multiple_models=False,
        parallel_strategy=None,
        parallel_version="parallel-v1",
    )
