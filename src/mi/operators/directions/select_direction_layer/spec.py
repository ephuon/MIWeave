from __future__ import annotations

from mi.operators.registry import OperatorDefinition, PortDefinition

from .operator import select_direction_layer
from .params import SelectDirectionLayerParams

IMPLEMENTATION = select_direction_layer
IMPLEMENTATION_VERSION = "toy-paper-golden-v1"


def build_definition() -> OperatorDefinition:
    params_model = SelectDirectionLayerParams
    return OperatorDefinition(
        name="select_direction_layer",
        inputs={
            "directions": PortDefinition(
                "ResidualDirectionSet",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
            "evaluations": PortDefinition(
                "Asset", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "direction": PortDefinition(
                "ResidualDirection", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "report": PortDefinition(
                "DirectionSelectionReport",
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
        supported_backends=frozenset(["toy", "transformers"]),
        required_operations=frozenset(),
        allows_multiple_models=False,
        parallel_strategy=None,
        parallel_version="parallel-v1",
    )
