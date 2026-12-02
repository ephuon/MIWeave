from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    PortDefinition,
)

from .operator import select_safety_heads_sahara
from .params import SelectSafetyHeadsSaharaParams

IMPLEMENTATION = select_safety_heads_sahara
IMPLEMENTATION_VERSION = "toy-paper-golden-v1"


def build_definition() -> OperatorDefinition:
    params_model = SelectSafetyHeadsSaharaParams
    return OperatorDefinition(
        name="select_safety_heads_sahara",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "heads": PortDefinition(
                "AttentionHeadSet", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "trace": PortDefinition(
                "SaharaSelectionTrace",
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
        required_operations=frozenset({ModelOperation.ATTENTION_HEAD_INTERVENTION}),
        allows_multiple_models=False,
        parallel_strategy=None,
        parallel_version="parallel-v1",
    )
