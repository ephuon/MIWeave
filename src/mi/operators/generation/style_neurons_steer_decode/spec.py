from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import style_neurons_steer_decode
from .params import StyleNeuronDecodeParams

IMPLEMENTATION = style_neurons_steer_decode
IMPLEMENTATION_VERSION = "paper-style-neuron-diagnostics-v2"


def build_definition() -> OperatorDefinition:
    params_model = StyleNeuronDecodeParams
    return OperatorDefinition(
        name="style_neurons.steer_decode",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "selection": PortDefinition(
                "Selection", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "diagnostics": PortDefinition(
                "StyleNeuronDiagnostics",
                required=False,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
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
                ModelOperation.ACTIVATION_REPLACEMENT,
                ModelOperation.CAUSAL_LM,
                ModelOperation.INTERMEDIATE_LOGITS,
                ModelOperation.KV_CACHE_INTERVENTION,
            }
        ),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
