from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import measure_checkpoint_series
from .params import MeasureCheckpointSeriesParams

IMPLEMENTATION = measure_checkpoint_series
IMPLEMENTATION_VERSION = "toy-paper-golden-v1"


def build_definition() -> OperatorDefinition:
    params_model = MeasureCheckpointSeriesParams
    return OperatorDefinition(
        name="grokking.measure_checkpoint_series",
        inputs={
            "checkpoints": PortDefinition(
                "CheckpointSeriesManifest",
                required=True,
                accepts_many=False,
                accepted_types=frozenset([]),
            ),
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "fourier_basis": PortDefinition(
                "Asset", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "measures": PortDefinition(
                "ProgressMeasureTable",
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
        supported_backends=frozenset(["toy", "transformer_lens", "transformers"]),
        required_operations=frozenset(
            {ModelOperation.CHECKPOINT_RESTORE, ModelOperation.PUBLIC_PARAMETER}
        ),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.CUSTOM_SYNCHRONIZED,
        parallel_version="parallel-v1",
    )
