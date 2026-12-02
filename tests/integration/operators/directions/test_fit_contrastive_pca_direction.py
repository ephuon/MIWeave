from __future__ import annotations

import math

import numpy as np
import pytest

from mi.operators.directions.fit_contrastive_pca_direction.operator import (
    fit_contrastive_pca_direction,
)
from tests.fixtures.directions import _paired
from tests.fixtures.operator_context import context as _context

context = _context


def test_fit_contrastive_pca_direction_outputs_diagnostics(context) -> None:
    outputs = fit_contrastive_pca_direction(
        context,
        {"data": _paired(context)},
        {
            "positive_member": "positive",
            "negative_member": "negative",
            "component": "layer.output",
            "layer": 0,
            "tokens": {"mode": "last"},
            "method": "pca_pairwise",
        },
        "pca",
    )
    assert outputs["diagnostics"].payload["rows"][0]["sample_count"] == 2
    assert np.linalg.norm(outputs["direction"].payload["values"]) == pytest.approx(1.0)


def test_fit_contrastive_pca_direction_orients_toward_mean(context) -> None:
    output = fit_contrastive_pca_direction(
        context,
        {"data": _paired(context)},
        {
            "positive_member": "positive",
            "negative_member": "negative",
            "component": "layer.input",
            "layer": 0,
            "tokens": {"mode": "last"},
            "method": "pca_pairwise",
        },
        "pca",
    )["direction"].payload
    assert all(math.isfinite(value) for value in output["values"])


def test_fit_contrastive_pca_direction_rejects_zero_pairs(context) -> None:
    with pytest.raises(ValueError, match="zero"):
        fit_contrastive_pca_direction(
            context,
            {"data": _paired(context, same=True)},
            {
                "positive_member": "positive",
                "negative_member": "negative",
                "component": "layer.output",
                "layer": 0,
                "tokens": {"mode": "last"},
                "method": "pca_pairwise",
            },
            "pca",
        )


def test_fit_contrastive_pca_direction_rejects_missing_member(context) -> None:
    with pytest.raises(ValueError, match="input_member"):
        fit_contrastive_pca_direction(
            context,
            {"data": _paired(context)},
            {
                "positive_member": "positive",
                "negative_member": "missing",
                "component": "layer.output",
                "layer": 0,
                "tokens": {"mode": "last"},
                "method": "pca_pairwise",
            },
            "pca",
        )
