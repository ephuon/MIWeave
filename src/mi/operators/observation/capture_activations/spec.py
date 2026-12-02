from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import capture_activations
from .params import CaptureActivationsParams

IMPLEMENTATION = capture_activations
IMPLEMENTATION_VERSION = "common-capture-diagnostics-v3"


def build_definition() -> OperatorDefinition:
    params_model = CaptureActivationsParams
    return OperatorDefinition(
        name="capture_activations",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "activations": PortDefinition(
                "ActivationSet", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "diagnostics": PortDefinition(
                "ActivationDiagnostics",
                required=False,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformer_lens", "transformers"]),
        required_operations=frozenset({ModelOperation.ACTIVATION_CAPTURE}),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
