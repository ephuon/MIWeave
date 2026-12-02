from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import dola_decode
from .params import DolaDecodeParams

IMPLEMENTATION = dola_decode
IMPLEMENTATION_VERSION = "paper-dola-paper-dtype-projection-v8"


def build_definition() -> OperatorDefinition:
    params_model = DolaDecodeParams
    return OperatorDefinition(
        name="dola.decode",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "diagnostics": PortDefinition(
                "DolaDiagnostics", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "results": PortDefinition(
                "DolaDecodeResult", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformers"]),
        required_operations=frozenset(
            {ModelOperation.CAUSAL_LM, ModelOperation.INTERMEDIATE_LOGITS}
        ),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
