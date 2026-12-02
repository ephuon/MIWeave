from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    PortDefinition,
)

from .operator import fit_persona_directions
from .params import FitPersonaDirectionsParams

IMPLEMENTATION = fit_persona_directions
IMPLEMENTATION_VERSION = "toy-paper-golden-v1-selectors-v2"


def build_definition() -> OperatorDefinition:
    params_model = FitPersonaDirectionsParams
    return OperatorDefinition(
        name="fit_persona_directions",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "directions": PortDefinition(
                "ResidualDirectionSet",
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
        required_operations=frozenset({ModelOperation.ACTIVATION_CAPTURE}),
        allows_multiple_models=False,
        parallel_strategy=None,
        parallel_version="parallel-v1",
    )
