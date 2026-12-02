from __future__ import annotations

from mi.operators.shared.params import (
    LayerList,
    PositiveFloat,
    PositiveInt,
    StrictParams,
)


class MeasureHNeuronIdentificationParams(StrictParams):
    model_source: str
    model_revision: str
    expected_record_count: PositiveInt
    layers: LayerList
    epsilon: PositiveFloat = 1e-8
    regularization_c: PositiveFloat = 1.0
    max_iterations: PositiveInt = 1000
    random_state: int = 42
