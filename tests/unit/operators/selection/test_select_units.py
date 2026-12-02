from copy import deepcopy

import pytest

from mi.operators.selection.select_units.operator import select_units


def test_select_units_top_k_ties_and_relative_threshold_preserve_coordinates() -> None:
    inputs = {
        "scores": {
            "component": "mlp.post_activation",
            "method": "fixture",
            "records": [{"record_id": "a", "layers": {"1": [1.0, 2.0], "0": [2.0, 0.5]}}],
        }
    }
    before = deepcopy(inputs)
    top = select_units(None, inputs, {"top_k": 1}, "select")["selection"].payload
    assert top["records"][0]["layers"] == {"0": [0]}
    relative = select_units(None, inputs, {"threshold_ratio": 0.5}, "select")["selection"].payload
    assert relative["records"][0]["layers"] == {"1": [0, 1], "0": [0]}
    assert relative["source_method"] == "fixture"
    assert inputs == before


@pytest.mark.parametrize("scores", [[], [float("inf")]])
def test_select_units_rejects_invalid_scores_without_mutation(scores) -> None:
    inputs = {
        "scores": {
            "component": "mlp.post_activation",
            "records": [
                {"record_id": "a", "layers": {"0": scores}},
            ],
        }
    }
    before = deepcopy(inputs)
    with pytest.raises(ValueError, match="invalid scores"):
        select_units(None, inputs, {"top_k": 1}, "select")
    assert inputs == before
