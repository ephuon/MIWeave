from __future__ import annotations

from mi.operators.registry import (
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import define_intervention
from .params import DefineInterventionParams

IMPLEMENTATION = define_intervention
IMPLEMENTATION_VERSION = "common-model-runtime-v2"


def build_definition() -> OperatorDefinition:
    params_model = DefineInterventionParams
    return OperatorDefinition(
        name="define_intervention",
        inputs={
            "direction": PortDefinition(
                "ActivationDirection",
                required=False,
                accepts_many=False,
                accepted_types=frozenset(["ResidualDirection"]),
            ),
            "selection": PortDefinition(
                "Selection",
                required=False,
                accepts_many=False,
                accepted_types=frozenset(["NeuronSelection", "StyleNeuronSelection"]),
            ),
        },
        outputs={
            "planlist": PortDefinition(
                "InterventionPlanList",
                required=True,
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
        required_operations=frozenset(),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RANK0_ONLY,
        parallel_version="parallel-v1",
    )
