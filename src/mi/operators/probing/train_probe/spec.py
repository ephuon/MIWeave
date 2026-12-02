from __future__ import annotations

from mi.operators.registry import (
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import train_probe
from .params import TrainProbeParams

IMPLEMENTATION = train_probe
IMPLEMENTATION_VERSION = "common-train-probe-prediction-domain-v5"


def build_definition() -> OperatorDefinition:
    params_model = TrainProbeParams
    return OperatorDefinition(
        name="train_probe",
        inputs={
            "activations": PortDefinition(
                "ActivationSet", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "data": PortDefinition(
                "DatasetView", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "predictions": PortDefinition(
                "ProbePredictions", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "probes": PortDefinition(
                "ProbeSet", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformers"]),
        required_operations=frozenset(),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.GATHER_THEN_FINALIZE,
        parallel_version="parallel-v1",
    )
