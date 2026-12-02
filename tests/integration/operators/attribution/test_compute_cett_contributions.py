from __future__ import annotations

import math

import pytest

from mi.operators.attribution.compute_cett_contributions import operator as expansion
from mi.operators.attribution.compute_cett_contributions.operator import (
    compute_cett_contributions,
)
from tests.fixtures.capture import _known_capture as _known_capture
from tests.fixtures.operator_context import context as _context

context = _context


def test_compute_cett_contributions_normalizes_each_token(context) -> None:
    rows = compute_cett_contributions(
        context,
        {"data": context.datasets["records"]},
        {
            "component": "mlp.post_activation",
            "layers": [0],
            "regions": {"mode": "all_valid"},
            "aggregation": "sum",
            "use_absolute_activation": True,
            "weight_magnitude": "column_l2",
            "normalizer": "down_projection_output_l2",
            "epsilon": 1e-12,
        },
        "cett",
    )["features"].payload["rows"]
    assert rows and all(
        sum(abs(value) for value in row["values"]) == pytest.approx(1.0) for row in rows
    )


def test_compute_cett_contributions_preserves_layers(context) -> None:
    rows = compute_cett_contributions(
        context,
        {"data": context.datasets["records"]},
        {
            "component": "mlp.post_activation",
            "layers": [0, 1],
            "regions": {"mode": "all_valid"},
            "aggregation": "mean",
            "use_absolute_activation": False,
            "weight_magnitude": "column_l2",
            "normalizer": "down_projection_output_l2",
            "epsilon": 1e-12,
        },
        "cett",
    )["features"].payload["rows"]
    assert {row["layer"] for row in rows} == {0, 1}


def test_compute_cett_contributions_rejects_bad_layer(context) -> None:
    with pytest.raises(ValueError, match="outside"):
        compute_cett_contributions(
            context,
            {"data": context.datasets["records"]},
            {
                "component": "mlp.post_activation",
                "layers": [8],
                "regions": {},
                "aggregation": "sum",
                "use_absolute_activation": True,
                "weight_magnitude": "column_l2",
                "normalizer": "down_projection_output_l2",
                "epsilon": 1e-12,
            },
            "cett",
        )


def test_compute_cett_contributions_rejects_nonfinite_capture(context, monkeypatch) -> None:
    monkeypatch.setattr(
        expansion, "_capture_vectors", lambda *args, **kwargs: _known_capture([[math.inf] * 32])
    )
    with pytest.raises(ValueError, match="finite"):
        compute_cett_contributions(
            context,
            {"data": context.datasets["records"]},
            {
                "component": "mlp.post_activation",
                "layers": [0],
                "regions": {},
                "aggregation": "sum",
                "use_absolute_activation": True,
                "weight_magnitude": "column_l2",
                "normalizer": "down_projection_output_l2",
                "epsilon": 1e-12,
            },
            "cett",
        )
