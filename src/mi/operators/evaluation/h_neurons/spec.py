from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import measure_identification
from .params import MeasureHNeuronIdentificationParams

IMPLEMENTATION = measure_identification
IMPLEMENTATION_VERSION = "h-neurons-genuine-reduced-v1"


def build_definition() -> OperatorDefinition:
    params_model = MeasureHNeuronIdentificationParams
    return OperatorDefinition(
        name="h_neurons.measure_identification",
        inputs={
            "data": PortDefinition("DatasetView", required=True),
            "protocol": PortDefinition("Asset", required=True),
            "model": PortDefinition("ModelHandle", required=False),
        },
        outputs={"report": PortDefinition("HNeuronIdentificationReport")},
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset({"transformers"}),
        required_operations=frozenset(
            {ModelOperation.CAUSAL_LM, ModelOperation.ACTIVATION_CAPTURE}
        ),
        parallel_strategy=ParallelStrategy.RANK0_ONLY,
    )
