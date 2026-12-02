from __future__ import annotations

from mi.operators.registry import (
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import score_attention_outliers
from .params import ScoreAttentionOutliersParams

IMPLEMENTATION = score_attention_outliers
IMPLEMENTATION_VERSION = "attention-outliers-source-precision-v2"


def build_definition() -> OperatorDefinition:
    params_model = ScoreAttentionOutliersParams
    return OperatorDefinition(
        name="score_attention_outliers",
        inputs={
            "maps": PortDefinition(
                "AttentionMapSet", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "outliers": PortDefinition(
                "AttentionOutlierTable",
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
        parallel_strategy=ParallelStrategy.RANK0_ONLY,
        parallel_version="parallel-v1",
    )
