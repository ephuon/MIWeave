from __future__ import annotations

import math

import pytest

from mi.operators.probing.select_sparse_probe_units.operator import select_sparse_probe_units
from tests.expansion_helpers import artifact, dataset
from tests.fixtures.operator_context import context as _context

context = _context


def _sparse_inputs(context):
    records = [
        {"id": "p0", "input": "a", "class": "p", "split": "train"},
        {"id": "p1", "input": "b", "class": "p", "split": "train"},
        {"id": "n0", "input": "c", "class": "n", "split": "train"},
        {"id": "n1", "input": "d", "class": "n", "split": "train"},
    ]
    data = dataset(context, records)
    rows = []
    for layer in (0, 1):
        for record in records:
            sign = 1.0 if record["class"] == "p" else -1.0
            rows.append(
                {"record_id": record["id"], "layer": layer, "values": [sign, sign * (layer + 1)]}
            )
    return data, artifact("CETTFeatureTable", {"rows": rows}, data_fingerprints=[data.fingerprint])


def test_select_sparse_probe_units_preserves_each_layer(context) -> None:
    data, features = _sparse_inputs(context)
    output = select_sparse_probe_units(
        context,
        {"data": data, "features": features},
        {
            "class_field": "class",
            "positive_values": ["p"],
            "negative_values": ["n"],
            "split_field": "split",
            "train_values": ["train"],
            "validation_values": ["validation"],
            "test_values": ["test"],
            "penalty": "l1",
            "regularization_c": 10.0,
            "solver": "liblinear",
            "max_iterations": 100,
            "coefficient_rule": "nonzero",
        },
        "sparse",
    )
    assert set(output["selection"].payload["layers"]) == {"0", "1"}
    assert {row["layer"] for row in output["predictions"].payload["rows"]} == {0, 1}


def test_select_sparse_probe_units_positive_rule_is_subset(context) -> None:
    data, features = _sparse_inputs(context)
    output = select_sparse_probe_units(
        context,
        {"data": data, "features": features},
        {
            "class_field": "class",
            "positive_values": ["p"],
            "negative_values": ["n"],
            "split_field": "split",
            "train_values": ["train"],
            "validation_values": ["validation"],
            "test_values": ["test"],
            "penalty": "l1",
            "regularization_c": 10.0,
            "solver": "liblinear",
            "max_iterations": 100,
            "coefficient_rule": "positive",
        },
        "sparse",
    )
    assert all(
        all(index >= 0 for index in values)
        for values in output["selection"].payload["layers"].values()
    )


def test_select_sparse_probe_units_rejects_single_class_train(context) -> None:
    data, features = _sparse_inputs(context)
    for record in data.records:
        record["class"] = "p"
    with pytest.raises(ValueError, match="both classes"):
        select_sparse_probe_units(
            context,
            {"data": data, "features": features},
            {
                "class_field": "class",
                "positive_values": ["p"],
                "negative_values": ["n"],
                "split_field": "split",
                "train_values": ["train"],
                "validation_values": ["validation"],
                "test_values": ["test"],
                "penalty": "l1",
                "regularization_c": 1.0,
                "solver": "liblinear",
                "max_iterations": 100,
                "coefficient_rule": "nonzero",
            },
            "sparse",
        )


def test_select_sparse_probe_units_rejects_nonfinite_features(context) -> None:
    data, features = _sparse_inputs(context)
    features.payload["rows"][0]["values"][0] = math.nan
    with pytest.raises(ValueError, match="finite"):
        select_sparse_probe_units(
            context,
            {"data": data, "features": features},
            {
                "class_field": "class",
                "positive_values": ["p"],
                "negative_values": ["n"],
                "split_field": "split",
                "train_values": ["train"],
                "validation_values": ["validation"],
                "test_values": ["test"],
                "penalty": "l1",
                "regularization_c": 1.0,
                "solver": "liblinear",
                "max_iterations": 100,
                "coefficient_rule": "nonzero",
            },
            "sparse",
        )
