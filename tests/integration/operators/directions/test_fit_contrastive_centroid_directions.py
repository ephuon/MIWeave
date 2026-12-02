from __future__ import annotations

import numpy as np
import pytest
import torch

from mi.operators.directions.fit_contrastive_centroid_directions import operator as expansion
from mi.operators.directions.fit_contrastive_centroid_directions.operator import (
    fit_contrastive_centroid_directions,
)
from tests.fixtures.directions import _class_data
from tests.fixtures.operator_context import context as _context

context = _context


def test_centroid_direction_orientation_reverses(context) -> None:
    data = _class_data(context)
    positive = fit_contrastive_centroid_directions(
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
        "p",
    )["centroids"].payload["directions"][0]["values"]
    negative = fit_contrastive_centroid_directions(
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
            "direction": "negative_minus_positive",
        },
        "n",
    )["centroids"].payload["directions"][0]["values"]
    assert np.asarray(positive) == pytest.approx(-np.asarray(negative))


def test_centroid_fit_rejects_missing_class(context) -> None:
    data = _class_data(context)
    with pytest.raises(ValueError, match="classes are missing"):
        fit_contrastive_centroid_directions(
            context,
            {"data": data},
            {
                "class_field": "class",
                "positive_value": "missing",
                "negative_value": "negative",
                "component": "layer.output",
                "layers": [0],
                "span_field": "response",
                "token_selector": {"mode": "span", "field": "response"},
                "direction": "positive_minus_negative",
            },
            "centroids",
        )


def test_centroid_fit_rejects_identical_class_centroids(context, monkeypatch) -> None:
    data = _class_data(context)
    rows = []
    for record in data.records:
        rows.append(
            {
                "record_id": record["id"],
                "layer": 0,
                "vectors": torch.ones((1, 16)),
                "record": record,
                "groups": record.get("_groups", {}),
            }
        )
    monkeypatch.setattr(expansion, "_capture_vectors", lambda *args, **kwargs: rows)
    with pytest.raises(ValueError, match="zero"):
        fit_contrastive_centroid_directions(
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
            "centroids-zero",
        )
