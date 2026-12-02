from __future__ import annotations

import numpy as np
import pytest
import torch

from mi.operators.evaluation.h_neurons.operator import _cett, _classifier_rows, _mean_regions


def test_cett_matches_fixed_source_formula() -> None:
    activation = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    weight = torch.tensor([[3.0, 0.0], [4.0, 5.0]])
    output = torch.tensor([[6.0, 8.0], [0.0, 5.0]])

    result = _cett(activation, weight, output, 1e-8)

    expected = activation.abs() * weight.norm(dim=0) / (output.norm(dim=-1, keepdim=True) + 1e-8)
    assert torch.equal(result, expected)
    assert result[0].abs().sum() != pytest.approx(1.0)


def test_mean_regions_includes_prompt_in_fixed_source_complement() -> None:
    values = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    answer, other = _mean_regions(values, (2, 4))
    assert torch.equal(answer, values[2:4].mean(0))
    assert torch.equal(other, torch.cat((values[:2], values[4:])).mean(0))


def test_classifier_rows_preserve_fixed_3_vs_1_order() -> None:
    records = [
        {"id": "t", "split": "train", "probe_class": "faithful"},
        {"id": "f", "split": "train", "probe_class": "hallucinated"},
    ]
    features = {
        "t": {0: {"answer": [1.0], "other": [2.0]}},
        "f": {0: {"answer": [3.0], "other": [4.0]}},
    }
    x, y, rows = _classifier_rows(features, records, [0])
    assert np.array_equal(x[:, 0], [3.0, 1.0, 2.0, 4.0])
    assert np.array_equal(y, [1, 0, 0, 0])
    assert [(row["record_id"], row["region"]) for row in rows] == [
        ("f", "answer"),
        ("t", "answer"),
        ("t", "other"),
        ("f", "other"),
    ]
