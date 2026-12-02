from __future__ import annotations

from mi.operators.registry import (
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import select_probe_ranked_candidates
from .params import SelectProbeRankedCandidatesParams

IMPLEMENTATION = select_probe_ranked_candidates
IMPLEMENTATION_VERSION = "probe-ranked-prediction-domain-v2"


def build_definition() -> OperatorDefinition:
    params_model = SelectProbeRankedCandidatesParams
    return OperatorDefinition(
        name="select_probe_ranked_candidates",
        inputs={
            "candidates": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "predictions": PortDefinition(
                "ProbePredictions", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "selections": PortDefinition(
                "CandidateSelectionTable",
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
        parallel_strategy=ParallelStrategy.GATHER_THEN_FINALIZE,
        parallel_version="parallel-v1",
    )
