from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import eap_discover_circuit
from .params import EAPDiscoverCircuitParams

IMPLEMENTATION = eap_discover_circuit
IMPLEMENTATION_VERSION = "toy-paper-golden-v1"


def build_definition() -> OperatorDefinition:
    params_model = EAPDiscoverCircuitParams
    return OperatorDefinition(
        name="eap.discover_circuit",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
            "scorer": PortDefinition(
                "DifferentiableCircuitScorer",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
        },
        outputs={
            "attributions": PortDefinition(
                "EdgeAttributionTable",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
            "circuit": PortDefinition(
                "CircuitGraph", required=True, accepts_many=False, accepted_types=frozenset([])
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
        parallel_strategy=ParallelStrategy.CUSTOM_SYNCHRONIZED,
        parallel_version="parallel-v1",
    )
