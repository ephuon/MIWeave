from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import compute_cett_contributions
from .params import ComputeCETTContributionsParams

IMPLEMENTATION = compute_cett_contributions
IMPLEMENTATION_VERSION = "toy-paper-golden-v1-selectors-v2"


def build_definition() -> OperatorDefinition:
    params_model = ComputeCETTContributionsParams
    return OperatorDefinition(
        name="compute_cett_contributions",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "features": PortDefinition(
                "CETTFeatureTable", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset(["toy", "transformers"]),
        required_operations=frozenset(
            {ModelOperation.ACTIVATION_CAPTURE, ModelOperation.PUBLIC_PARAMETER}
        ),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
