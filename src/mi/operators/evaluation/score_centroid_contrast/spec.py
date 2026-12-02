from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import score_centroid_contrast
from .params import ScoreCentroidContrastParams

IMPLEMENTATION = score_centroid_contrast
IMPLEMENTATION_VERSION = "expansion-centroid-native-token-mean-v2"


def build_definition() -> OperatorDefinition:
    params_model = ScoreCentroidContrastParams
    return OperatorDefinition(
        name="score_centroid_contrast",
        inputs={
            "centroids": PortDefinition(
                "ContrastiveCentroidDirectionSet",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "scores": PortDefinition(
                "CentroidContrastTable",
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
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
