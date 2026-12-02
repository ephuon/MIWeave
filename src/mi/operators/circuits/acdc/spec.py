from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    PortDefinition,
)

from .operator import acdc_discover_circuit
from .params import ACDCDiscoverCircuitParams

IMPLEMENTATION = acdc_discover_circuit
IMPLEMENTATION_VERSION = "paper-acdc-repository-semantics-v8"


def build_definition() -> OperatorDefinition:
    params_model = ACDCDiscoverCircuitParams
    return OperatorDefinition(
        name="acdc.discover_circuit",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "scorer": PortDefinition(
                "Asset", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "circuit": PortDefinition(
                "CircuitGraph", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "decisions": PortDefinition(
                "EdgeDecisionTable", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformer_lens"]),
        required_operations=frozenset({ModelOperation.TRANSFORMER_LENS_GRAPH}),
        allows_multiple_models=False,
        parallel_strategy=None,
        parallel_version="parallel-v1",
    )
