from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import generate_text
from .params import GenerateTextParams

IMPLEMENTATION = generate_text
IMPLEMENTATION_VERSION = "common-model-runtime-v2"


def build_definition() -> OperatorDefinition:
    params_model = GenerateTextParams
    return OperatorDefinition(
        name="generate_text",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "planlist": PortDefinition(
                "InterventionPlanList",
                required=False,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
        },
        outputs={
            "generations": PortDefinition(
                "GenerationTable", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "trace": PortDefinition(
                "GenerationTrace", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformer_lens", "transformers"]),
        required_operations=frozenset({ModelOperation.CAUSAL_LM}),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
