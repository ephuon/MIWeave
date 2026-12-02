from __future__ import annotations

import numpy as np
import pytest

from mi.operators.directions.build_contrastive_mean_direction.operator import (
    build_contrastive_mean_direction,
)
from tests.fixtures.directions import _paired
from tests.fixtures.operator_context import context as _context

context = _context


def test_build_contrastive_mean_direction_returns_unit_vector(context) -> None:
    direction = build_contrastive_mean_direction(
        context,
        {"data": _paired(context)},
        {
            "positive_member": "positive",
            "negative_member": "negative",
            "component": "layer.output",
            "layer": 0,
            "tokens": {"mode": "last"},
            "aggregation": "mean_paired_difference",
            "normalization": "l2",
        },
        "direction",
    )["direction"].payload
    assert np.linalg.norm(direction["values"]) == pytest.approx(1.0)


def test_build_contrastive_mean_direction_is_deterministic(context) -> None:
    data = _paired(context)
    params = {
        "positive_member": "positive",
        "negative_member": "negative",
        "component": "layer.input",
        "layer": 1,
        "tokens": {"mode": "last"},
        "aggregation": "mean_paired_difference",
        "normalization": "none",
    }
    first = build_contrastive_mean_direction(context, {"data": data}, params, "one")[
        "direction"
    ].payload["values"]
    second = build_contrastive_mean_direction(context, {"data": data}, params, "two")[
        "direction"
    ].payload["values"]
    assert first == second


def test_build_contrastive_mean_direction_rejects_zero_direction(context) -> None:
    with pytest.raises(ValueError, match="zero"):
        build_contrastive_mean_direction(
            context,
            {"data": _paired(context, same=True)},
            {
                "positive_member": "positive",
                "negative_member": "negative",
                "component": "layer.output",
                "layer": 0,
                "tokens": {"mode": "last"},
                "aggregation": "mean_paired_difference",
                "normalization": "l2",
            },
            "direction",
        )


def test_build_contrastive_mean_direction_rejects_missing_member(context) -> None:
    with pytest.raises(ValueError, match="input_member"):
        build_contrastive_mean_direction(
            context,
            {"data": _paired(context)},
            {
                "positive_member": "missing",
                "negative_member": "negative",
                "component": "layer.output",
                "layer": 0,
                "tokens": {"mode": "last"},
                "aggregation": "mean_paired_difference",
                "normalization": "none",
            },
            "direction",
        )
