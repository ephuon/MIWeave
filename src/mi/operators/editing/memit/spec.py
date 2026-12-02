from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import memit_compute_updates
from .params import MemitComputeUpdatesParams

IMPLEMENTATION = memit_compute_updates
IMPLEMENTATION_VERSION = "paper-memit-repository-batched-representations-v11"


def build_definition() -> OperatorDefinition:
    params_model = MemitComputeUpdatesParams
    return OperatorDefinition(
        name="memit.compute_updates",
        inputs={
            "contexts": PortDefinition(
                "Asset", required=False, accepts_many=True, accepted_types=frozenset([])
            ),
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "moments": PortDefinition(
                "ActivationSecondMoment",
                required=True,
                accepts_many=True,
                accepted_types=frozenset([]),
            ),
        },
        outputs={
            "diagnostics": PortDefinition(
                "MemitUpdateDiagnostics",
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
        parallel_strategy=ParallelStrategy.CUSTOM_SYNCHRONIZED,
        parallel_version="parallel-v1",
    )
