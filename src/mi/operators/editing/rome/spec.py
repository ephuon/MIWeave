from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    PortDefinition,
)

from .operator import rome_compute_update
from .params import RomeComputeUpdateParams

IMPLEMENTATION = rome_compute_update
IMPLEMENTATION_VERSION = "paper-rome-diagnostics-v9"


def build_definition() -> OperatorDefinition:
    params_model = RomeComputeUpdateParams
    return OperatorDefinition(
        name="rome.compute_update",
        inputs={
            "contexts": PortDefinition(
                "Asset", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "moment": PortDefinition(
                "ActivationSecondMoment",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
        },
        outputs={
            "diagnostics": PortDefinition(
                "RomeUpdateDiagnostics",
                required=False,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
            "updates": PortDefinition(
                "WeightUpdateSet", required=True, accepts_many=False, accepted_types=frozenset([])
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
                ModelOperation.CAUSAL_LM,
                ModelOperation.PUBLIC_PARAMETER,
                ModelOperation.WEIGHT_UPDATE,
            }
        ),
        allows_multiple_models=False,
        parallel_strategy=None,
        parallel_version="parallel-v1",
    )
