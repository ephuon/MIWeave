from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import generate_with_unit_patch
from .params import GenerateWithUnitPatchParams

IMPLEMENTATION = generate_with_unit_patch
IMPLEMENTATION_VERSION = "safety-model-runtime-v1"


def build_definition() -> OperatorDefinition:
    params_model = GenerateWithUnitPatchParams
    return OperatorDefinition(
        name="generate_with_unit_patch",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "guide_model": PortDefinition(
                "ModelHandle", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "selection": PortDefinition(
                "NeuronSelection", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "generations": PortDefinition(
                "GenerationTable", required=True, accepts_many=False, accepted_types=frozenset([])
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
            }
        ),
        allows_multiple_models=True,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
