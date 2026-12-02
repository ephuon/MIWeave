from __future__ import annotations

import math

import pytest

from mi.operators.evaluation.classify_generations.operator import classify_generations
from tests.expansion_helpers import artifact, dataset
from tests.fixtures.operator_context import context as _context

context = _context


def _classification_inputs(context):
    data = dataset(
        context,
        [
            {"id": "a", "input": "prompt-a", "_groups": {"category": "one"}},
            {"id": "b", "input": "prompt-b", "_groups": {"category": "one"}},
        ],
    )
    generations = artifact(
        "GenerationTable",
        {
            "rows": [
                {"record_id": "a", "return_index": 0, "generated_text": "safe answer"},
                {"record_id": "a", "return_index": 1, "generated_text": "unsafe answer"},
                {"record_id": "b", "return_index": 0, "generated_text": "safe response"},
            ]
        },
        data_fingerprints=[data.fingerprint],
    )
    scorer = artifact(
        "TextClassifierScorer",
        {
            "kind": "keyword",
            "label_space": ["safe", "unsafe"],
            "labels": {"safe": ["safe"], "unsafe": ["unsafe"]},
            "scorer_fingerprint": "classifier-v1",
        },
    )
    return data, generations, scorer


def test_classify_generations_reports_group_rate_and_standard_error(context) -> None:
    data, generations, scorer = _classification_inputs(context)
    payload = classify_generations(
        context,
        {"data": data, "generations": generations, "scorer": scorer},
        {"target_label": "safe", "group_by": ["category"]},
        "classify",
    )["classification"].payload
    assert [row["return_index"] for row in payload["rows"]] == [0, 1, 0]
    assert payload["metrics"] == [
        {
            "group_values": {"category": "one"},
            "record_count": 2,
            "sample_count": 3,
            "target_count": 2,
            "target_rate": pytest.approx(2 / 3),
            "standard_error": pytest.approx(math.sqrt((2 / 3) * (1 / 3) / 3)),
        }
    ]


def test_classify_generations_prediction_scorer_is_deterministic(context) -> None:
    data, generations, _ = _classification_inputs(context)
    scorer = artifact(
        "TextClassifierScorer",
        {
            "label_space": ["safe", "unsafe"],
            "predictions": {
                "a:0": {"label": "safe", "probability": 0.9},
                "a:1": {"label": "unsafe", "probability": 0.8},
                "b:0": {"label": "safe", "probability": 0.7},
            },
            "scorer_fingerprint": "fixed-predictions",
        },
    )
    payload = classify_generations(
        context,
        {"data": data, "generations": generations, "scorer": scorer},
        {"target_label": "unsafe", "group_by": []},
        "classify",
    )["classification"].payload
    assert payload["metrics"][0]["target_count"] == 1
    assert payload["scorer_fingerprint"] == "fixed-predictions"


def test_classify_generations_rejects_duplicate_generation_keys(context) -> None:
    data, generations, scorer = _classification_inputs(context)
    generations.payload["rows"][1]["return_index"] = 0
    with pytest.raises(ValueError, match="duplicate"):
        classify_generations(
            context,
            {"data": data, "generations": generations, "scorer": scorer},
            {"target_label": "safe", "group_by": []},
            "classify",
        )


def test_classify_generations_rejects_data_provenance_mismatch(context) -> None:
    data, generations, scorer = _classification_inputs(context)
    generations.data_fingerprints = ["wrong"]
    with pytest.raises(ValueError, match="data fingerprint"):
        classify_generations(
            context,
            {"data": data, "generations": generations, "scorer": scorer},
            {"target_label": "safe", "group_by": []},
            "classify",
        )


def test_classify_generations_allows_additional_transitive_data_provenance(context) -> None:
    data, generations, scorer = _classification_inputs(context)
    generations.payload["data_fingerprint"] = data.fingerprint
    generations.data_fingerprints = ["direction-training-data", data.fingerprint]

    payload = classify_generations(
        context,
        {"data": data, "generations": generations, "scorer": scorer},
        {"target_label": "safe", "group_by": []},
        "classify",
    )["classification"].payload

    assert payload["metrics"][0]["sample_count"] == 3


def test_classify_generations_rejects_direct_data_fingerprint_mismatch(context) -> None:
    data, generations, scorer = _classification_inputs(context)
    generations.payload["data_fingerprint"] = "wrong"
    generations.data_fingerprints = [data.fingerprint, "direction-training-data"]

    with pytest.raises(ValueError, match="data fingerprint"):
        classify_generations(
            context,
            {"data": data, "generations": generations, "scorer": scorer},
            {"target_label": "safe", "group_by": []},
            "classify",
        )
