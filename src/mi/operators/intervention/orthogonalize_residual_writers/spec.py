from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)
from mi.operators.shared.params import EmptyParams

from .operator import orthogonalize_residual_writers

IMPLEMENTATION = orthogonalize_residual_writers
IMPLEMENTATION_VERSION = "toy-paper-golden-v1"


def build_definition() -> OperatorDefinition:
    params_model = EmptyParams
    return OperatorDefinition(
        name="orthogonalize_residual_writers",
        inputs={
            "direction": PortDefinition(
                "ResidualDirection", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "model": PortDefinition(
                "ModelHandle", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformers"]),
        required_operations=frozenset({ModelOperation.RESIDUAL_WRITER_INVENTORY}),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.REPLICATED_STATE_CHANGE,
        parallel_version="parallel-v1",
    )
