from __future__ import annotations

import pytest

from mi.operators.selection.select_unit_score_contrast.operator import select_unit_score_contrast
from tests.expansion_helpers import artifact, dataset
from tests.fixtures.operator_context import context as _context

context = _context


def _unit_contrast_inputs(context):
    left_data = dataset(
        context,
        [
            {"id": "a", "input": "same", "target": "left", "_groups": {"kind": "x"}},
            {"id": "b", "input": "also", "target": "left", "_groups": {"kind": "x"}},
        ],
    )
    right_data = dataset(
        context,
        [
            {"id": "b", "input": "also", "target": "right", "_groups": {"kind": "x"}},
            {"id": "a", "input": "same", "target": "right", "_groups": {"kind": "x"}},
        ],
    )
    group_config = left_data.config.model_copy(update={"groups": {"kind": "kind"}})
    left_data.config = group_config
    right_data.config = group_config
    left = artifact(
        "UnitScores",
        {
            "rows": [
                {"record_id": "a", "layer": 0, "neuron": 0, "score": 3.0},
                {"record_id": "a", "layer": 0, "neuron": 1, "score": 1.0},
                {"record_id": "b", "layer": 0, "neuron": 0, "score": -2.0},
            ]
        },
        data_fingerprints=[left_data.fingerprint],
        model_fingerprint="model",
        tokenizer_fingerprint="tokenizer",
    )
    right = artifact(
        "UnitScores",
        {
            "rows": [
                {"record_id": "b", "layer": 0, "neuron": 0, "score": -1.0},
                {"record_id": "a", "layer": 0, "neuron": 1, "score": 0.0},
                {"record_id": "a", "layer": 0, "neuron": 0, "score": 1.0},
            ]
        },
        data_fingerprints=[right_data.fingerprint],
        model_fingerprint="model",
        tokenizer_fingerprint="tokenizer",
    )
    return left_data, right_data, left, right


def test_select_unit_score_contrast_aligns_by_record_and_coordinate(context) -> None:
    left_data, right_data, left, right = _unit_contrast_inputs(context)
    payload = select_unit_score_contrast(
        context,
        {"left": left, "right": right, "left_data": left_data, "right_data": right_data},
        {"operation": "left_minus_right", "threshold_ratio": 0.5},
        "contrast",
    )["selection"].payload
    assert payload["records"][0]["record_id"] == "a"
    assert payload["records"][0]["selected"] == [
        {"layer": 0, "neuron": 0, "gap": 2.0},
        {"layer": 0, "neuron": 1, "gap": 1.0},
    ]
    assert payload["records"][0]["group_values"] == {"kind": "x"}
    assert payload["records"][0]["layers"] == {"0": [0, 1]}
    assert payload["group_dimensions"] == ["kind"]
    assert payload["records"][1]["selected"] == []
    assert payload["records"][1]["layers"] == {}
    assert payload["data_fingerprints"] == [left_data.fingerprint, right_data.fingerprint]


def test_select_unit_score_contrast_allows_different_targets(context) -> None:
    left_data, right_data, left, right = _unit_contrast_inputs(context)
    result = select_unit_score_contrast(
        context,
        {"left": left, "right": right, "left_data": left_data, "right_data": right_data},
        {"operation": "left_minus_right", "threshold_ratio": 1.0},
        "contrast",
    )
    assert result["selection"].payload["records"]


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("missing", [False, True])
def test_select_unit_score_contrast_rejects_absent_or_null_scores(
    context, side, missing
) -> None:
    left_data, right_data, left, right = _unit_contrast_inputs(context)
    row = {"left": left, "right": right}[side].payload["rows"][0]
    if missing:
        row.pop("score")
    else:
        row["score"] = None
    with pytest.raises(ValueError, match="score values must be present and non-null"):
        select_unit_score_contrast(
            context,
            {"left": left, "right": right, "left_data": left_data, "right_data": right_data},
            {"operation": "left_minus_right", "threshold_ratio": 0.5},
            "contrast",
        )


def test_select_unit_score_contrast_preserves_legacy_value_field(context) -> None:
    left_data, right_data, left, right = _unit_contrast_inputs(context)
    for table in (left, right):
        for row in table.payload["rows"]:
            row["value"] = row.pop("score")
    result = select_unit_score_contrast(
        context,
        {"left": left, "right": right, "left_data": left_data, "right_data": right_data},
        {"operation": "left_minus_right", "threshold_ratio": 0.5},
        "contrast",
    )["selection"].payload
    assert [item["gap"] for item in result["records"][0]["selected"]] == [2.0, 1.0]


def test_select_unit_score_contrast_rejects_prompt_mismatch(context) -> None:
    left_data, right_data, left, right = _unit_contrast_inputs(context)
    right_data.records[1]["input"] = "different"
    with pytest.raises(ValueError, match="prompt"):
        select_unit_score_contrast(
            context,
            {"left": left, "right": right, "left_data": left_data, "right_data": right_data},
            {"operation": "left_minus_right", "threshold_ratio": 0.5},
            "contrast",
        )


def test_select_unit_score_contrast_rejects_extra_coordinates(context) -> None:
    left_data, right_data, left, right = _unit_contrast_inputs(context)
    right.payload["rows"].append({"record_id": "b", "layer": 0, "neuron": 1, "score": 0.0})
    with pytest.raises(ValueError, match="identical coordinates"):
        select_unit_score_contrast(
            context,
            {"left": left, "right": right, "left_data": left_data, "right_data": right_data},
            {"operation": "left_minus_right", "threshold_ratio": 0.5},
            "contrast",
        )
