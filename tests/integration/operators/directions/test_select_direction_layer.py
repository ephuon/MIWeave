from __future__ import annotations

import math

import pytest

from mi.operators.directions.select_direction_layer.operator import select_direction_layer
from tests.expansion_helpers import artifact


def _direction_set():
    return artifact(
        "ResidualDirectionSet",
        {
            "directions": [
                {"layer": 0, "values": [1.0, 0.0]},
                {"layer": 1, "values": [0.0, 1.0]},
            ],
            "direction_set_fingerprint": "directions-v1",
        },
        model_fingerprint="model",
    )


def test_select_direction_layer_filters_coherence_and_ties() -> None:
    directions = _direction_set()
    evaluations = artifact(
        "DirectionLayerEvaluationTable",
        {
            "direction_set_fingerprint": "directions-v1",
            "rows": [
                {
                    "layer": 0,
                    "strength": 2.0,
                    "trait_mean": 0.8,
                    "coherence_mean": 0.9,
                    "sample_count": 2,
                },
                {
                    "layer": 1,
                    "strength": 2.0,
                    "trait_mean": 0.8,
                    "coherence_mean": 0.9,
                    "sample_count": 2,
                },
            ],
        },
        model_fingerprint="model",
    )
    selected = select_direction_layer(
        None,
        {"directions": directions, "evaluations": evaluations},
        {
            "strength": 2.0,
            "objective": "trait_mean",
            "minimum_coherence": 0.5,
            "tie_break": "higher_layer",
        },
        "select",
    )["direction"].payload
    assert selected["layer"] == 1


def test_select_direction_layer_reports_ineligible_rows() -> None:
    directions = _direction_set()
    evaluations = artifact(
        "DirectionLayerEvaluationTable",
        {
            "rows": [
                {
                    "layer": 0,
                    "strength": 1.0,
                    "trait_mean": 0.9,
                    "coherence_mean": 0.1,
                    "sample_count": 1,
                },
                {
                    "layer": 1,
                    "strength": 1.0,
                    "trait_mean": 0.8,
                    "coherence_mean": 0.9,
                    "sample_count": 1,
                },
            ]
        },
        model_fingerprint="model",
    )
    report = select_direction_layer(
        None,
        {"directions": directions, "evaluations": evaluations},
        {
            "strength": 1.0,
            "objective": "trait_mean",
            "minimum_coherence": 0.5,
            "tie_break": "lower_layer",
        },
        "select",
    )["report"].payload["rows"]
    assert report[0]["eligible"] is False and report[1]["selected"] is True


def test_select_direction_layer_rejects_duplicate_evaluations() -> None:
    directions = _direction_set()
    row = {"layer": 0, "strength": 1.0, "trait_mean": 0.5, "coherence_mean": 0.9, "sample_count": 1}
    evaluations = artifact(
        "DirectionLayerEvaluationTable", {"rows": [row, dict(row)]}, model_fingerprint="model"
    )
    with pytest.raises(ValueError, match="exactly one"):
        select_direction_layer(
            None,
            {"directions": directions, "evaluations": evaluations},
            {
                "strength": 1.0,
                "objective": "trait_mean",
                "minimum_coherence": 0.5,
                "tie_break": "lower_layer",
            },
            "select",
        )


def test_select_direction_layer_rejects_nonfinite_metric() -> None:
    directions = _direction_set()
    evaluations = artifact(
        "DirectionLayerEvaluationTable",
        {
            "rows": [
                {
                    "layer": 0,
                    "strength": 1.0,
                    "trait_mean": math.nan,
                    "coherence_mean": 0.9,
                    "sample_count": 1,
                },
                {
                    "layer": 1,
                    "strength": 1.0,
                    "trait_mean": 0.5,
                    "coherence_mean": 0.9,
                    "sample_count": 1,
                },
            ]
        },
        model_fingerprint="model",
    )
    with pytest.raises(ValueError, match="finite"):
        select_direction_layer(
            None,
            {"directions": directions, "evaluations": evaluations},
            {
                "strength": 1.0,
                "objective": "trait_mean",
                "minimum_coherence": 0.5,
                "tie_break": "lower_layer",
            },
            "select",
        )
