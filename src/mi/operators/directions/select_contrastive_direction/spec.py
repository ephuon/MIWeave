from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import select_contrastive_direction
from .params import SelectContrastiveDirectionParams

IMPLEMENTATION = select_contrastive_direction
IMPLEMENTATION_VERSION = "expansion-contrastive-fixed-source-math-v3"


def build_definition() -> OperatorDefinition:
    params_model = SelectContrastiveDirectionParams
    return OperatorDefinition(
        name="select_contrastive_direction",
        inputs={
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "nuisance_train_data": PortDefinition(
                "DatasetView", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "target_tokens": PortDefinition(
                "Asset", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "train_data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "validation_data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "direction": PortDefinition(
                "ResidualDirection", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "evaluations": PortDefinition(
                "DirectionCandidateTable",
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
        parallel_strategy=ParallelStrategy.GATHER_THEN_FINALIZE,
        parallel_version="parallel-v1",
    )
