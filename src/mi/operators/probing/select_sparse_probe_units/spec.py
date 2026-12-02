from __future__ import annotations

from mi.operators.registry import (
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import select_sparse_probe_units
from .params import SelectSparseProbeUnitsParams

IMPLEMENTATION = select_sparse_probe_units
IMPLEMENTATION_VERSION = "toy-paper-golden-v1"


def build_definition() -> OperatorDefinition:
    params_model = SelectSparseProbeUnitsParams
    return OperatorDefinition(
        name="select_sparse_probe_units",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "features": PortDefinition(
                "CETTFeatureTable", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "predictions": PortDefinition(
                "ProbePredictions", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "probe": PortDefinition(
                "SparseUnitProbe", required=True, accepts_many=False, accepted_types=frozenset([])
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
        required_operations=frozenset(),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.GATHER_THEN_FINALIZE,
        parallel_version="parallel-v1",
    )
