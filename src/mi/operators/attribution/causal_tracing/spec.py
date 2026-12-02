from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import causal_tracing_run
from .params import CausalTracingParams

IMPLEMENTATION = causal_tracing_run
IMPLEMENTATION_VERSION = "paper-causal-tracing-offsets-v6"


def build_definition() -> OperatorDefinition:
    params_model = CausalTracingParams
    return OperatorDefinition(
        name="causal_tracing.run",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "trace": PortDefinition(
                "CausalTraceTable", required=True, accepts_many=False, accepted_types=frozenset([])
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
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
