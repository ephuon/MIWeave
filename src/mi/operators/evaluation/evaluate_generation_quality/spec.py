from __future__ import annotations

from mi.operators.registry import OperatorDefinition, ParallelStrategy, PortDefinition

from .operator import evaluate_generation_quality
from .params import EvaluateGenerationQualityParams

IMPLEMENTATION = evaluate_generation_quality
IMPLEMENTATION_VERSION = "common-model-runtime-v2"


def build_definition() -> OperatorDefinition:
    params_model = EvaluateGenerationQualityParams
    return OperatorDefinition(
        name="evaluate_generation_quality",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "generations": PortDefinition(
                "GenerationTable", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "scorer": PortDefinition(
                "Asset", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "metrics": PortDefinition(
                "MetricTable", required=True, accepts_many=False, accepted_types=frozenset([])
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
        parallel_strategy=ParallelStrategy.RANK0_ONLY,
        parallel_version="parallel-v1",
    )
