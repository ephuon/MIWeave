from __future__ import annotations

import math

import pytest

from mi.operators.evaluation.score_direction_projection.operator import score_direction_projection
from tests.expansion_helpers import artifact
from tests.fixtures.directions import _class_data
from tests.fixtures.operator_context import context as _context

context = _context


def test_score_direction_projection_uses_span_mean(context) -> None:
    data = _class_data(context)
    direction = artifact(
        "ResidualDirection",
        {"values": [1.0] + [0.0] * 15},
        model_fingerprint=context.model.fingerprint,
        tokenizer_fingerprint=context.tokenizer.fingerprint,
    )
    rows = score_direction_projection(
        context,
        {"data": data, "direction": direction},
        {
            "component": "layer.output",
            "layer": 0,
            "span_field": "response",
            "token_reduction": "mean_span",
            "projection": "dot_over_direction_norm",
        },
        "projection",
    )["projections"].payload["rows"]
    assert len(rows) == 4 and all(math.isfinite(row["projection"]) for row in rows)


def test_score_direction_projection_cosine_is_bounded(context) -> None:
    data = _class_data(context)
    direction = artifact("ResidualDirection", {"values": [1.0] + [0.0] * 15})
    rows = score_direction_projection(
        context,
        {"data": data, "direction": direction},
        {
            "component": "layer.output",
            "layer": 0,
            "span_field": "response",
            "token_reduction": "last",
            "projection": "cosine",
        },
        "projection",
    )["projections"].payload["rows"]
    assert all(-1.0 <= row["projection"] <= 1.0 for row in rows)


def test_score_direction_projection_rejects_zero_direction(context) -> None:
    data = _class_data(context)
    with pytest.raises(ValueError, match="non-empty vector|finite"):
        score_direction_projection(
            context,
            {"data": data, "direction": artifact("ResidualDirection", {"values": []})},
            {
                "component": "layer.output",
                "layer": 0,
                "span_field": "response",
                "token_reduction": "last",
                "projection": "cosine",
            },
            "projection",
        )


def test_score_direction_projection_rejects_wrong_width(context) -> None:
    data = _class_data(context)
    with pytest.raises(RuntimeError, match="size|shape"):
        score_direction_projection(
            context,
            {"data": data, "direction": artifact("ResidualDirection", {"values": [1.0, 2.0]})},
            {
                "component": "layer.output",
                "layer": 0,
                "span_field": "response",
                "token_reduction": "last",
                "projection": "cosine",
            },
            "projection",
        )
