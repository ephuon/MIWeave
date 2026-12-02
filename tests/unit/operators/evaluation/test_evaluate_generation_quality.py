from copy import deepcopy

import pytest

from mi.core.schema import DatasetConfig
from mi.operators.evaluation.evaluate_generation_quality.operator import evaluate_generation_quality
from mi.runtime.toy import DatasetResource


def _inputs(text: str):
    return {
        "data": DatasetResource(
            "quality",
            [{"id": "a", "input": "prompt", "reference": "a b a"}],
            "data-v1",
            DatasetConfig(source="unused.jsonl", loader="jsonl"),
        ),
        "generations": {"rows": [{"record_id": "a", "generated_text": text}]},
    }


def test_generation_quality_matches_hand_computed_bigrams_and_similarity() -> None:
    inputs = _inputs("a b a")
    before = deepcopy(inputs)
    result = evaluate_generation_quality(
        None, inputs, {"ngram_orders": [2], "ngram_weights": [1.0]}, "quality"
    )["metrics"].payload
    assert result["overall"]["group_count"] == 1
    assert result["overall"]["ngram_entropy"] == 1.0
    assert result["overall"]["reference_similarity"] == pytest.approx(1.0)
    assert inputs == before


@pytest.mark.parametrize(
    "metric,text,message",
    [
        ("ngram_entropy", "a", "no observed 2-gram"),
        ("reference_similarity", "", "non-zero text vectors"),
    ],
)
def test_generation_quality_rejects_undefined_metrics_without_mutation(
    metric, text, message
) -> None:
    inputs = _inputs(text)
    before = deepcopy(inputs)
    with pytest.raises(ValueError, match=message):
        evaluate_generation_quality(None, inputs, {"metrics": [metric]}, "quality")
    assert inputs == before
