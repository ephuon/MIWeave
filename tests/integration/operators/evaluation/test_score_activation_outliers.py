from __future__ import annotations

import math

import pytest

from mi.operators.evaluation.score_activation_outliers import operator as expansion
from mi.operators.evaluation.score_activation_outliers.operator import score_activation_outliers
from tests.fixtures.capture import _known_capture
from tests.fixtures.operator_context import context as _context

context = _context


def test_score_activation_outliers_hand_computes_token_feature_coordinates(
    context, monkeypatch
) -> None:
    monkeypatch.setattr(
        expansion,
        "_capture_vectors",
        lambda *args, **kwargs: _known_capture([[1.0, 10.0], [3.0, 2.0]]),
    )
    rows = score_activation_outliers(
        context,
        {"data": context.datasets["records"]},
        {
            "component": "layer.output",
            "layers": [0],
            "relative_baseline": "mean",
            "relative_multiplier": 1.0,
            "absolute_threshold": 0.0,
            "top_k": 2,
            "max_outliers_per_record_layer": 2,
        },
        "outliers",
    )["outliers"].payload["rows"]
    assert [(row["token_offset"], row["feature"], row["magnitude"]) for row in rows] == [
        (0, 1, 10.0)
    ]


def test_score_activation_outliers_applies_atomic_cap(context, monkeypatch) -> None:
    monkeypatch.setattr(
        expansion, "_capture_vectors", lambda *args, **kwargs: _known_capture([[8.0, 7.0, 6.0]])
    )
    rows = score_activation_outliers(
        context,
        {"data": context.datasets["records"]},
        {
            "component": "layer.output",
            "layers": [0],
            "relative_baseline": "median",
            "relative_multiplier": 0.1,
            "absolute_threshold": 0.0,
            "top_k": 3,
            "max_outliers_per_record_layer": 2,
        },
        "outliers",
    )["outliers"].payload["rows"]
    assert [row["feature"] for row in rows] == [0, 1]


def test_score_activation_outliers_rejects_nonfinite_capture(context, monkeypatch) -> None:
    monkeypatch.setattr(
        expansion, "_capture_vectors", lambda *args, **kwargs: _known_capture([[math.nan, 1.0]])
    )
    with pytest.raises(ValueError, match="finite"):
        score_activation_outliers(
            context,
            {"data": context.datasets["records"]},
            {
                "component": "layer.output",
                "layers": [0],
                "relative_baseline": "mean",
                "relative_multiplier": 1.0,
                "absolute_threshold": 0.0,
                "top_k": 1,
                "max_outliers_per_record_layer": 1,
            },
            "outliers",
        )


def test_score_activation_outliers_rejects_invalid_layer(context) -> None:
    with pytest.raises(ValueError, match="outside"):
        score_activation_outliers(
            context,
            {"data": context.datasets["records"]},
            {
                "component": "layer.output",
                "layers": [999],
                "relative_baseline": "mean",
                "relative_multiplier": 1.0,
                "absolute_threshold": 0.0,
                "top_k": 1,
                "max_outliers_per_record_layer": 1,
            },
            "outliers",
        )
