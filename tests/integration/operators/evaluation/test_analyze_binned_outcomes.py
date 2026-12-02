import math
from pathlib import Path

import pytest

from mi.operators.evaluation.analyze_binned_outcomes.operator import analyze_binned_outcomes
from tests.expansion_helpers import dataset, toy_context
from tests.fixtures.operator_context import context as _context
from tests.fixtures.resources import example_records

context = _context


def test_impact_of_cooccurrence_known_reduced_bins(tmp_path: Path) -> None:
    edges = [0.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]
    records_value = example_records("data.l3_impact_of_cooccurrence_fact_statistics")
    expected_rows = [
        {
            "relation": "country-capital",
            "model": "reduced-model",
            "x_bin": 0,
            "y_bin": 0,
            "count": 8,
            "mean": 0.5,
            "standard_error": math.sqrt(0.25 / 8),
        },
        {
            "relation": "country-capital",
            "model": "reduced-model",
            "x_bin": 0,
            "y_bin": 1,
            "count": 1,
            "mean": 0.0,
            "standard_error": 0.0,
        },
        {
            "relation": "country-capital",
            "model": "reduced-model",
            "x_bin": 1,
            "y_bin": 1,
            "count": 7,
            "mean": 4 / 7,
            "standard_error": math.sqrt((4 / 7) * (3 / 7) / 7),
        },
    ]

    toolkit_root = tmp_path / "toolkit-context"
    toolkit_root.mkdir()
    context = toy_context(toolkit_root)
    toolkit_payload = analyze_binned_outcomes(
        context,
        {"data": dataset(context, records_value)},
        {
            "outcome_field": "correct",
            "x_field": "joint_count",
            "x_edges": edges,
            "y_field": "subject_count",
            "y_edges": edges,
            "interval": "left_closed_right_open",
            "underflow": "error",
            "overflow": "separate_bin",
            "eligibility_field": "counts_available",
            "group_by": ["relation", "model"],
            "metrics": ["count", "mean", "standard_error"],
        },
        "bin_cooccurrence_accuracy",
    )["bins"].payload
    assert toolkit_payload["x_edges"] == edges
    assert toolkit_payload["y_edges"] == edges
    assert toolkit_payload["rows"] == expected_rows


def test_analyze_binned_outcomes_hand_computes_requested_metrics(context) -> None:
    data = dataset(
        context,
        [
            {"id": "a", "input": "a", "x": 0.2, "outcome": 1.0, "kind": "x"},
            {"id": "b", "input": "b", "x": 0.8, "outcome": 0.0, "kind": "x"},
            {"id": "c", "input": "c", "x": 1.2, "outcome": 1.0, "kind": "x"},
        ],
    )
    rows = analyze_binned_outcomes(
        context,
        {"data": data},
        {
            "outcome_field": "outcome",
            "x_field": "x",
            "x_edges": [0.0, 1.0, 2.0],
            "interval": "left_closed_right_open",
            "underflow": "drop",
            "overflow": "drop",
            "group_by": ["kind"],
            "metrics": ["count", "mean", "rate", "standard_error"],
        },
        "bins",
    )["bins"].payload["rows"]
    assert rows[0] == {
        "kind": "x",
        "x_bin": 0,
        "y_bin": None,
        "count": 2,
        "mean": 0.5,
        "rate": 0.5,
        "standard_error": pytest.approx(math.sqrt(0.5 * 0.5 / 2)),
    }
    assert rows[1]["x_bin"] == 1 and rows[1]["count"] == 1


def test_analyze_binned_outcomes_honors_right_closed_interval(context) -> None:
    data = dataset(
        context,
        [
            {"id": "a", "input": "a", "x": 0.0, "outcome": 1.0},
            {"id": "b", "input": "b", "x": 1.0, "outcome": 1.0},
            {"id": "c", "input": "c", "x": 2.0, "outcome": 1.0},
        ],
    )
    rows = analyze_binned_outcomes(
        context,
        {"data": data},
        {
            "outcome_field": "outcome",
            "x_field": "x",
            "x_edges": [0.0, 1.0, 2.0],
            "interval": "right_closed_left_open",
            "underflow": "separate",
            "overflow": "error",
            "group_by": [],
            "metrics": ["count"],
        },
        "bins",
    )["bins"].payload["rows"]
    assert [(row["x_bin"], row["count"]) for row in rows] == [(-1, 1), (0, 1), (1, 1)]


def test_analyze_binned_outcomes_rejects_nonfinite_values(context) -> None:
    data = dataset(context, [{"id": "a", "input": "a", "x": math.nan, "outcome": 1.0}])
    with pytest.raises(ValueError, match="finite"):
        analyze_binned_outcomes(
            context,
            {"data": data},
            {
                "outcome_field": "outcome",
                "x_field": "x",
                "x_edges": [0.0, 1.0],
                "interval": "left_closed_right_open",
                "underflow": "drop",
                "overflow": "drop",
                "group_by": [],
                "metrics": ["count"],
            },
            "bins",
        )


def test_analyze_binned_outcomes_errors_on_underflow(context) -> None:
    data = dataset(context, [{"id": "a", "input": "a", "x": -1.0, "outcome": 1.0}])
    with pytest.raises(ValueError, match="below"):
        analyze_binned_outcomes(
            context,
            {"data": data},
            {
                "outcome_field": "outcome",
                "x_field": "x",
                "x_edges": [0.0, 1.0],
                "interval": "left_closed_right_open",
                "underflow": "error",
                "overflow": "drop",
                "group_by": [],
                "metrics": ["count"],
            },
            "bins",
        )
