from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import select_activation_change_units
from .params import SelectActivationChangeUnitsParams

IMPLEMENTATION = select_activation_change_units
IMPLEMENTATION_VERSION = "safety-model-runtime-v1"


def build_definition() -> OperatorDefinition:
    params_model = SelectActivationChangeUnitsParams
    return OperatorDefinition(
        name="select_activation_change_units",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "reference_model": PortDefinition(
                "ModelHandle", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "scores": PortDefinition(
                "UnitChangeScoreTable",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
            "selection": PortDefinition(
                "NeuronSelection", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformers"]),
        required_operations=frozenset(
            {ModelOperation.ACTIVATION_CAPTURE, ModelOperation.CAUSAL_LM}
        ),
        allows_multiple_models=True,
        parallel_strategy=ParallelStrategy.ASSOCIATIVE_REDUCE,
        parallel_version="parallel-v1",
    )
