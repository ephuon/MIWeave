from __future__ import annotations

import numpy as np
import pytest

from mi.operators.directions.fit_persona_directions.operator import fit_persona_directions
from tests.fixtures.directions import _paired
from tests.fixtures.operator_context import context as _context

context = _context


def test_fit_persona_directions_uses_declared_spans(context) -> None:
    output = fit_persona_directions(
        context,
        {"data": _paired(context)},
        {
            "positive_member": "positive",
            "negative_member": "negative",
            "positive_response_span_field": "positive_response",
            "negative_response_span_field": "negative_response",
            "component": "layer.output",
            "layers": [0, 1],
            "token_reduction": "mean_span",
            "record_reduction": "difference_of_means",
            "normalization": "l2",
        },
        "persona",
    )["directions"].payload
    assert [item["layer"] for item in output["directions"]] == [0, 1]
    assert all(
        np.linalg.norm(item["values"]) == pytest.approx(1.0) for item in output["directions"]
    )


def test_fit_persona_directions_preserves_model_provenance(context) -> None:
    output = fit_persona_directions(
        context,
        {"data": _paired(context)},
        {
            "positive_member": "positive",
            "negative_member": "negative",
            "positive_response_span_field": "positive_response",
            "negative_response_span_field": "negative_response",
            "component": "layer.output",
            "layers": [0],
            "token_reduction": "mean_span",
            "record_reduction": "difference_of_means",
            "normalization": "none",
        },
        "persona",
    )["directions"]
    assert output.model_fingerprint == context.model.fingerprint


def test_fit_persona_directions_rejects_missing_span(context) -> None:
    with pytest.raises(ValueError, match="resolve exactly once"):
        fit_persona_directions(
            context,
            {"data": _paired(context)},
            {
                "positive_member": "positive",
                "negative_member": "negative",
                "positive_response_span_field": "missing",
                "negative_response_span_field": "negative_response",
                "component": "layer.output",
                "layers": [0],
                "token_reduction": "mean_span",
                "record_reduction": "difference_of_means",
                "normalization": "l2",
            },
            "persona",
        )


def test_fit_persona_directions_rejects_zero_direction(context) -> None:
    with pytest.raises(ValueError, match="zero"):
        fit_persona_directions(
            context,
            {"data": _paired(context, same=True)},
            {
                "positive_member": "positive",
                "negative_member": "negative",
                "positive_response_span_field": "positive_response",
                "negative_response_span_field": "negative_response",
                "component": "layer.output",
                "layers": [0],
                "token_reduction": "mean_span",
                "record_reduction": "difference_of_means",
                "normalization": "l2",
            },
            "persona",
        )
