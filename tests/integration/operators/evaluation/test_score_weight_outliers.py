from __future__ import annotations

import pytest

from mi.operators.evaluation.score_weight_outliers.operator import score_weight_outliers
from tests.fixtures.operator_context import context as _context

context = _context


def test_score_weight_outliers_matches_public_weight(context) -> None:
    rows = score_weight_outliers(
        context,
        {},
        {
            "parameter": "mlp.output_projection",
            "layers": [0],
            "statistic": "entry_absolute",
            "axis": "input",
            "threshold_multiplier": 0.0001,
            "denominator_epsilon": 0.0,
            "top_k_per_layer": 2,
        },
        "weights",
    )["outliers"].payload["rows"]
    assert len(rows) == 2 and rows[0]["magnitude"] >= rows[1]["magnitude"]


def test_score_weight_outliers_honors_maximum_cap(context) -> None:
    rows = score_weight_outliers(
        context,
        {},
        {
            "parameter": "mlp.output_projection",
            "layers": [0, 1],
            "statistic": "column_max_absolute",
            "axis": "column",
            "threshold_multiplier": 0.0001,
            "denominator_epsilon": 0.0,
            "top_k_per_layer": 5,
            "max_outliers_per_layer": 1,
        },
        "weights",
    )["outliers"].payload["rows"]
    assert len(rows) == 2


def test_score_weight_outliers_rejects_invalid_layer(context) -> None:
    with pytest.raises(ValueError, match="outside"):
        score_weight_outliers(
            context,
            {},
            {
                "parameter": "mlp.output_projection",
                "layers": [99],
                "statistic": "entry_absolute",
                "axis": "input",
                "threshold_multiplier": 1.0,
                "denominator_epsilon": 0.0,
                "top_k_per_layer": 1,
            },
            "weights",
        )


def test_score_weight_outliers_rejects_duplicate_layers(context) -> None:
    with pytest.raises(ValueError, match="unique"):
        score_weight_outliers(
            context,
            {},
            {
                "parameter": "mlp.output_projection",
                "layers": [0, 0],
                "statistic": "entry_absolute",
                "axis": "input",
                "threshold_multiplier": 1.0,
                "denominator_epsilon": 0.0,
                "top_k_per_layer": 1,
            },
            "weights",
        )
