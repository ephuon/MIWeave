from __future__ import annotations

import math

import pytest

from mi.operators.evaluation.compare_direction_geometry.operator import compare_direction_geometry
from tests.expansion_helpers import artifact


def _geometry_sets():
    left = artifact(
        "ContrastiveCentroidDirectionSet",
        {"directions": [{"layer": 0, "values": [1.0, 0.0]}]},
        model_fingerprint="model",
    )
    right = artifact(
        "ContrastiveCentroidDirectionSet",
        {"directions": [{"layer": 1, "values": [1.0, 1.0]}]},
        model_fingerprint="model",
    )
    return left, right


def test_compare_direction_geometry_hand_computes_asymmetric_projections() -> None:
    left, right = _geometry_sets()
    row = compare_direction_geometry(
        None,
        {"left": left, "right": right},
        {
            "layer_pairs": [[0, 1]],
            "measures": [
                "cosine",
                "left_on_right",
                "right_on_left",
                "orthogonal_residual_fraction",
            ],
        },
        "geometry",
    )["geometry"].payload["rows"][0]
    assert row["cosine"] == pytest.approx(1 / math.sqrt(2))
    assert row["left_on_right"] == pytest.approx(0.5)
    assert row["right_on_left"] == pytest.approx(1.0)
    assert row["orthogonal_residual_fraction"] == pytest.approx(1 / math.sqrt(2))


def test_compare_direction_geometry_handles_orthogonal_vectors() -> None:
    left, right = _geometry_sets()
    right.payload["directions"][0]["values"] = [0.0, 2.0]
    row = compare_direction_geometry(
        None,
        {"left": left, "right": right},
        {"layer_pairs": [[0, 1]], "measures": ["cosine", "angle_degrees", "l2_distance"]},
        "geometry",
    )["geometry"].payload["rows"][0]
    assert row == {
        "left_layer": 0,
        "right_layer": 1,
        "cosine": 0.0,
        "angle_degrees": 90.0,
        "l2_distance": pytest.approx(math.sqrt(2)),
        "left_fingerprint": left.fingerprint,
        "right_fingerprint": right.fingerprint,
    }


def test_compare_direction_geometry_rejects_zero_vectors() -> None:
    left, right = _geometry_sets()
    right.payload["directions"][0]["values"] = [0.0, 0.0]
    with pytest.raises(ValueError, match="nonzero"):
        compare_direction_geometry(
            None,
            {"left": left, "right": right},
            {"layer_pairs": [[0, 1]], "measures": ["cosine"]},
            "geometry",
        )


def test_compare_direction_geometry_rejects_model_mismatch() -> None:
    left, right = _geometry_sets()
    right.model_fingerprint = "other"
    with pytest.raises(ValueError, match="model fingerprint"):
        compare_direction_geometry(
            None,
            {"left": left, "right": right},
            {"layer_pairs": [[0, 1]], "measures": ["cosine"]},
            "geometry",
        )
