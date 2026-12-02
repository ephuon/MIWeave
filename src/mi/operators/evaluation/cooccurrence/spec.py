from __future__ import annotations

from mi.operators.registry import (
    ModelOperation,
    OperatorDefinition,
    ParallelStrategy,
    PortDefinition,
)

from .operator import measure_factual_cooccurrence
from .params import MeasureFactualCooccurrenceParams

IMPLEMENTATION = measure_factual_cooccurrence
IMPLEMENTATION_VERSION = "cooccurrence-genuine-reduced-v5"


def build_definition() -> OperatorDefinition:
    params_model = MeasureFactualCooccurrenceParams
    return OperatorDefinition(
        name="cooccurrence.measure_factual_cooccurrence",
        inputs={
            "facts": PortDefinition("DatasetView", required=True),
            "all_facts": PortDefinition("DatasetView", required=True),
            "corpus": PortDefinition("DatasetView", required=True),
            "protocol": PortDefinition("Asset", required=True),
            "nltk_punkt": PortDefinition("Asset", required=True),
            "nltk_punkt_tab": PortDefinition("Asset", required=True),
            "nltk_stopwords": PortDefinition("Asset", required=True),
            "model": PortDefinition("ModelHandle", required=False),
        },
        outputs={"report": PortDefinition("FactualCooccurrenceReport")},
        params_model=params_model,
        allowed_params=frozenset(params_model.model_fields),
        required_params=frozenset(
            name for name, item in params_model.model_fields.items() if item.is_required()
        ),
        supported_backends=frozenset({"transformers"}),
        required_operations=frozenset({ModelOperation.CAUSAL_LM}),
        parallel_strategy=ParallelStrategy.RANK0_ONLY,
    )
