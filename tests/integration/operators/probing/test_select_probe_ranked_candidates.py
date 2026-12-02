from __future__ import annotations

import math

import pytest

from mi.operators.probing.select_probe_ranked_candidates.operator import (
    select_probe_ranked_candidates,
)
from tests.expansion_helpers import artifact, dataset
from tests.fixtures.operator_context import context as _context

context = _context


def _candidate_inputs(context):
    candidates = dataset(
        context,
        [
            {"id": "a", "input": "a", "question": "q", "candidate": 2, "eligible": True},
            {"id": "b", "input": "b", "question": "q", "candidate": 1, "eligible": True},
            {"id": "c", "input": "c", "question": "z", "candidate": 3, "eligible": True},
        ],
    )
    predictions = artifact(
        "ProbePredictions",
        {
            "rows": [
                {"record_id": "a", "probabilities": {"1": 0.8}},
                {"record_id": "b", "probabilities": {"1": 0.8}},
                {"record_id": "c", "probabilities": {"1": 0.7}},
            ]
        },
        data_fingerprints=[candidates.fingerprint],
    )
    return candidates, predictions


def test_select_probe_ranked_candidates_honors_candidate_order_ties(context) -> None:
    candidates, predictions = _candidate_inputs(context)
    rows = select_probe_ranked_candidates(
        context,
        {"candidates": candidates, "predictions": predictions},
        {
            "group_by": "question",
            "positive_label": 1,
            "candidate_id_field": "candidate",
            "eligibility_field": "eligible",
            "tie_break": "candidate_order",
        },
        "select",
    )["selections"].payload["rows"]
    assert rows[0]["record_id"] == "a"
    assert rows[0]["eligible_count"] == 2


def test_select_probe_ranked_candidates_supports_id_tie_break(context) -> None:
    candidates, predictions = _candidate_inputs(context)
    rows = select_probe_ranked_candidates(
        context,
        {"candidates": candidates, "predictions": predictions},
        {
            "group_by": "question",
            "positive_label": 1,
            "candidate_id_field": "candidate",
            "tie_break": "candidate_id_ascending",
        },
        "select",
    )["selections"].payload["rows"]
    assert rows[0]["candidate_id"] == 1


def test_select_probe_ranked_candidates_rejects_duplicate_predictions(context) -> None:
    candidates, predictions = _candidate_inputs(context)
    predictions.payload["rows"].append(dict(predictions.payload["rows"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        select_probe_ranked_candidates(
            context,
            {"candidates": candidates, "predictions": predictions},
            {
                "group_by": "question",
                "positive_label": 1,
                "candidate_id_field": "candidate",
                "tie_break": "candidate_order",
            },
            "select",
        )


def test_legacy_probe_predictions_reject_stale_data_provenance(context) -> None:
    candidates, predictions = _candidate_inputs(context)
    predictions.data_fingerprints = ["unrelated-training-source"]
    with pytest.raises(ValueError, match="fingerprint does not match candidates"):
        select_probe_ranked_candidates(
            context,
            {"candidates": candidates, "predictions": predictions},
            {
                "group_by": "question",
                "positive_label": 1,
                "candidate_id_field": "candidate",
                "tie_break": "candidate_order",
            },
            "select",
        )


def test_select_probe_ranked_candidates_rejects_nonfinite_probability(context) -> None:
    candidates, predictions = _candidate_inputs(context)
    predictions.payload["rows"][0]["probabilities"]["1"] = math.nan
    with pytest.raises(ValueError, match="finite"):
        select_probe_ranked_candidates(
            context,
            {"candidates": candidates, "predictions": predictions},
            {
                "group_by": "question",
                "positive_label": 1,
                "candidate_id_field": "candidate",
                "tie_break": "candidate_order",
            },
            "select",
        )


@pytest.mark.parametrize("probabilities", [{}, {"1": None}, {1: None}])
def test_select_probe_ranked_candidates_rejects_missing_probability(
    context, probabilities
) -> None:
    candidates, predictions = _candidate_inputs(context)
    predictions.payload["rows"][0]["probabilities"] = probabilities
    with pytest.raises(ValueError, match="positive-label probability is missing"):
        select_probe_ranked_candidates(
            context,
            {"candidates": candidates, "predictions": predictions},
            {
                "group_by": "question",
                "positive_label": 1,
                "candidate_id_field": "candidate",
                "tie_break": "candidate_order",
            },
            "select",
        )
