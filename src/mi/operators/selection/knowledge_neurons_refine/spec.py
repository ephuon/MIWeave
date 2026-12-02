from __future__ import annotations

from mi.operators.registry import (
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import knowledge_neurons_refine
from .params import KnowledgeNeuronsRefineParams

IMPLEMENTATION = knowledge_neurons_refine
IMPLEMENTATION_VERSION = "paper-model-runtime-v6"


def build_definition() -> OperatorDefinition:
    params_model = KnowledgeNeuronsRefineParams
    return OperatorDefinition(
        name="knowledge_neurons.refine",
        inputs={
            "selections": PortDefinition(
                "Selection", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "relation_selection": PortDefinition(
                "Selection", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "report": PortDefinition(
                "Report", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "selection": PortDefinition(
                "Selection", required=True, accepts_many=False, accepted_types=frozenset([])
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
