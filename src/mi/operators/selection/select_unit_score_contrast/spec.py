from __future__ import annotations

from mi.operators.registry import (
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import select_unit_score_contrast
from .params import SelectUnitScoreContrastParams

IMPLEMENTATION = select_unit_score_contrast
IMPLEMENTATION_VERSION = "toy-paper-golden-v1"


def build_definition() -> OperatorDefinition:
    params_model = SelectUnitScoreContrastParams
    return OperatorDefinition(
        name="select_unit_score_contrast",
        inputs={
            "left": PortDefinition(
                "UnitScores", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "left_data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "right": PortDefinition(
                "UnitScores", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
            "right_data": PortDefinition(
                "DatasetView", required=True, accepts_many=False, accepted_types=frozenset([])
            ),
        },
        outputs={
            "selection": PortDefinition(
                "RecordNeuronSelection",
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
