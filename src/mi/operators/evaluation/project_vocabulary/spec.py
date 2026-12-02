from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import project_vocabulary
from .params import ProjectVocabularyParams

IMPLEMENTATION = project_vocabulary
IMPLEMENTATION_VERSION = "expansion-project-vocabulary-runtime-dtype-v2-selectors-v2"


def build_definition() -> OperatorDefinition:
    params_model = ProjectVocabularyParams
    return OperatorDefinition(
        name="project_vocabulary",
        inputs={
            "data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "model": PortDefinition(
                "ModelHandle", required=False, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "projections": PortDefinition(
                "VocabularyProjectionTable",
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
        required_operations=frozenset(
            {ModelOperation.ACTIVATION_CAPTURE, ModelOperation.OUTPUT_PROJECTION}
        ),
        allows_multiple_models=False,
        parallel_strategy=ParallelStrategy.RECORD_MAP,
        parallel_version="parallel-v1",
    )
