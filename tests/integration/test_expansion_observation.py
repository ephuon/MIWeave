from __future__ import annotations

from pathlib import Path

import pytest

from mi.operators.directions.fit_contrastive_centroid_directions.operator import (
    fit_contrastive_centroid_directions,
)
from mi.operators.evaluation.score_centroid_contrast.operator import score_centroid_contrast
from tests.fixtures.capture import _known_capture as _known_capture
from tests.fixtures.directions import _class_data

from ..expansion_helpers import toy_context


@pytest.fixture
def context(tmp_path: Path):
    return toy_context(tmp_path)


def test_centroid_fit_and_score_round_trip(context) -> None:
    data = _class_data(context)
    centroids = fit_contrastive_centroid_directions(
        context,
        {"data": data},
        {
            "class_field": "class",
            "positive_value": "positive",
            "negative_value": "negative",
            "component": "layer.output",
            "layers": [0],
            "span_field": "response",
            "token_selector": {"mode": "span", "field": "response"},
            "direction": "positive_minus_negative",
        },
        "centroids",
    )["centroids"]
    rows = score_centroid_contrast(
        context,
        {"data": data, "centroids": centroids},
        {
            "layer": 0,
            "component": "layer.output",
            "span_field": "response",
            "token_selector": {"mode": "span", "field": "response"},
            "threshold": 0.0,
            "positive_label": "P",
            "negative_label": "N",
            "ground_truth_field": "truth",
        },
        "score",
    )["scores"].payload["rows"]
    assert len(rows) == 4 and {row["ground_truth"] for row in rows} == {"P", "N"}


def test_centroid_score_rejects_absent_layer(context) -> None:
    data = _class_data(context)
    centroids = fit_contrastive_centroid_directions(
        context,
        {"data": data},
        {
            "class_field": "class",
            "positive_value": "positive",
            "negative_value": "negative",
            "component": "layer.output",
            "layers": [0],
            "span_field": "response",
            "token_selector": {"mode": "span", "field": "response"},
            "direction": "positive_minus_negative",
        },
        "centroids",
    )["centroids"]
    with pytest.raises(ValueError, match="requested layer"):
        score_centroid_contrast(
            context,
            {"data": data, "centroids": centroids},
            {
                "layer": 1,
                "component": "layer.output",
                "span_field": "response",
                "token_selector": {"mode": "span", "field": "response"},
                "threshold": 0.0,
                "positive_label": "P",
                "negative_label": "N",
            },
            "score",
        )


def test_centroid_score_threshold_changes_boundary_prediction(context) -> None:
    data = _class_data(context)
    centroids = fit_contrastive_centroid_directions(
        context,
        {"data": data},
        {
            "class_field": "class",
            "positive_value": "positive",
            "negative_value": "negative",
            "component": "layer.output",
            "layers": [0],
            "span_field": "response",
            "token_selector": {"mode": "span", "field": "response"},
            "direction": "positive_minus_negative",
        },
        "centroids",
    )["centroids"]
    low = score_centroid_contrast(
        context,
        {"data": data, "centroids": centroids},
        {
            "layer": 0,
            "component": "layer.output",
            "span_field": "response",
            "token_selector": {"mode": "span", "field": "response"},
            "threshold": -2.0,
            "positive_label": "P",
            "negative_label": "N",
        },
        "low",
    )["scores"].payload["rows"]
    high = score_centroid_contrast(
        context,
        {"data": data, "centroids": centroids},
        {
            "layer": 0,
            "component": "layer.output",
            "span_field": "response",
            "token_selector": {"mode": "span", "field": "response"},
            "threshold": 2.0,
            "positive_label": "P",
            "negative_label": "N",
        },
        "high",
    )["scores"].payload["rows"]
    assert {row["prediction"] for row in low} == {"P"}
    assert {row["prediction"] for row in high} == {"N"}


def test_centroid_score_rejects_wrong_model_provenance(context) -> None:
    data = _class_data(context)
    centroids = fit_contrastive_centroid_directions(
        context,
        {"data": data},
        {
            "class_field": "class",
            "positive_value": "positive",
            "negative_value": "negative",
            "component": "layer.output",
            "layers": [0],
            "span_field": "response",
            "token_selector": {"mode": "span", "field": "response"},
            "direction": "positive_minus_negative",
        },
        "centroids",
    )["centroids"]
    centroids.payload["model_fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="fingerprint"):
        score_centroid_contrast(
            context,
            {"data": data, "centroids": centroids},
            {
                "layer": 0,
                "component": "layer.output",
                "span_field": "response",
                "token_selector": {"mode": "span", "field": "response"},
                "threshold": 0.0,
                "positive_label": "P",
                "negative_label": "N",
            },
            "wrong",
        )
