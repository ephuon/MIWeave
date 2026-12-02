from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import attribute_units
from .params import AttributeUnitsParams

IMPLEMENTATION = attribute_units
IMPLEMENTATION_VERSION = "paper-attribute-units-layout-v1"


def build_definition() -> OperatorDefinition:
    params_model = AttributeUnitsParams
    return OperatorDefinition(
        name="attribute_units",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "scores": PortDefinition(
                "UnitScores", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformers"]),
        required_operations=frozenset(
            {
                ModelOperation.ACTIVATION_CAPTURE,
                ModelOperation.ACTIVATION_REPLACEMENT,
                ModelOperation.MASKED_LM,
            }
        ),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
