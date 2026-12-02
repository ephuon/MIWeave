from __future__ import annotations

import pytest

from mi.operators.evaluation.score_attention_outliers.operator import score_attention_outliers
from tests.expansion_helpers import artifact
from tests.fixtures.operator_context import context as _context

context = _context


def _attention_maps(values, **extra):
    return artifact(
        "AttentionMapSet",
        {
            "quantity": "probabilities",
            "head_reduction": "none",
            "rows": [{"record_id": "r", "layer": 0, "values": values}],
            **extra,
        },
    )


def test_score_attention_outliers_preserves_head_coordinates() -> None:
    maps = _attention_maps(
        [
            [[1.0, 0.0], [0.25, 0.75]],
            [[1.0, 0.0], [0.75, 0.25]],
        ]
    )
    rows = score_attention_outliers(
        None,
        {"maps": maps},
        {
            "query_reduction": "sum",
            "head_aggregation": "none",
            "threshold_rule": "sequence_fraction",
            "key_baseline": "mean",
            "sequence_fraction": 0.5,
            "comparison": "ge",
            "top_k_keys": 2,
        },
        "score",
    )["outliers"].payload["rows"]
    assert {(row["head"], row["key_index"]) for row in rows} == {(0, 0), (1, 0)}
    assert all(row["threshold"] == 1.0 for row in rows)


def test_score_attention_outliers_means_heads_before_scoring() -> None:
    maps = _attention_maps(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [1.0, 0.0]],
        ]
    )
    rows = score_attention_outliers(
        None,
        {"maps": maps},
        {
            "query_reduction": "sum",
            "head_aggregation": "mean_before_scoring",
            "threshold_rule": "mean_multiplier",
            "key_baseline": "mean",
            "threshold_multiplier": 1.0,
            "comparison": "ge",
            "top_k_keys": 2,
        },
        "score",
    )["outliers"].payload["rows"]
    assert rows[0]["head"] == "aggregate"
    assert rows[0]["key_index"] == 0
    assert rows[0]["score"] == pytest.approx(1.5)


def test_score_attention_outliers_rejects_logits() -> None:
    maps = _attention_maps([[[1.0]]], quantity="logits")
    with pytest.raises(ValueError, match="probabilities"):
        score_attention_outliers(
            None,
            {"maps": maps},
            {
                "query_reduction": "sum",
                "head_aggregation": "none",
                "threshold_rule": "sequence_fraction",
                "key_baseline": "mean",
                "sequence_fraction": 1.0,
                "comparison": "ge",
                "top_k_keys": 1,
            },
            "score",
        )


def test_score_attention_outliers_rejects_invalid_probability_rows() -> None:
    maps = _attention_maps([[[0.2, 0.2], [0.4, 0.4]]])
    with pytest.raises(ValueError, match="sum to one"):
        score_attention_outliers(
            None,
            {"maps": maps},
            {
                "query_reduction": "sum",
                "head_aggregation": "none",
                "threshold_rule": "sequence_fraction",
                "key_baseline": "mean",
                "sequence_fraction": 0.1,
                "comparison": "ge",
                "top_k_keys": 1,
            },
            "score",
        )
