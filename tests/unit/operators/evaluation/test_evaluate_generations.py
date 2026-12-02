from copy import deepcopy

import pytest

from mi.core.schema import DatasetConfig
from mi.operators.evaluation.evaluate_generations.operator import evaluate_generations
from mi.runtime.toy import DatasetResource


def _inputs(reference="Answer"):
    data = DatasetResource(
        "evaluation",
        [{"id": "a", "reference": reference, "_groups": {"kind": "x"}}],
        "data-v1",
        DatasetConfig(source="unused.jsonl", loader="jsonl"),
    )
    return {
        "data": data,
        "generations": {
            "data_fingerprint": "data-v1",
            "generation_fingerprint": "generation-v1",
            "rows": [
                {"record_id": "a", "generated_text": " answer "},
                {"record_id": "a", "continuation": "wrong"},
            ],
        },
    }


def test_generation_evaluation_preserves_group_sample_and_record_counts() -> None:
    inputs = _inputs()
    before = deepcopy(inputs)
    result = evaluate_generations(
        None, inputs, {"case_sensitive": False, "strip": True, "group_by": ["kind"]}, "eval"
    )["metrics"]
    assert result.payload["rows"] == [
        {
            "group_values": {"kind": "x"},
            "record_count": 1,
            "sample_count": 2,
            "correct_count": 1,
            "accuracy": 0.5,
        }
    ]
    assert result.payload["accuracy"] == 0.5
    assert result.payload["generation_fingerprint"] == "generation-v1"
    assert inputs == before


@pytest.mark.parametrize("invalid", ["fingerprint", "references"])
def test_generation_evaluation_rejects_invalid_inputs_without_mutation(invalid: str) -> None:
    inputs = _inputs([] if invalid == "references" else "Answer")
    if invalid == "fingerprint":
        inputs["generations"]["data_fingerprint"] = "another-data"
    before = deepcopy(inputs)
    with pytest.raises(ValueError, match="fingerprint|non-empty references"):
        evaluate_generations(None, inputs, {}, "eval")
    assert inputs == before
