from copy import deepcopy

import pytest

from mi.operators.selection.style_neurons_select_source_only.operator import (
    style_neurons_select_source_only,
)


def _inputs():
    return {
        "frequency": {
            "component": "mlp.nonlinearity_output",
            "dimensions": ["style", "layer", "neuron"],
            "coordinates": {"style": ["source", "target"], "layer": [2], "neuron": [4, 8, 9]},
            "values": [[[0.9, 0.8, 0.1]], [[0.1, 0.8, 0.9]]],
            "scores_fingerprint": "frequency-v1",
            "model_fingerprint": "model-v1",
            "activation_threshold": 0.0,
        }
    }


@pytest.mark.parametrize("ranking", ["style_activation", "pairwise_difference"])
def test_source_only_ranking_keeps_original_neuron_coordinates(ranking: str) -> None:
    inputs = _inputs()
    before = deepcopy(inputs)
    result = style_neurons_select_source_only(
        None,
        inputs,
        {"source_group": "source", "target_group": "target", "k": 2, "ranking": ranking},
        "selection",
    )["selection"].payload
    assert result["layers"] == {"2": [4]}
    assert result["model_fingerprint"] == "model-v1"
    assert inputs == before


@pytest.mark.parametrize("invalid", ["group", "k", "empty"])
def test_source_only_rejects_invalid_selection_without_mutation(invalid: str) -> None:
    inputs = _inputs()
    params = {"source_group": "source", "target_group": "target", "k": 2}
    if invalid == "group":
        params["target_group"] = "missing"
    elif invalid == "k":
        params["k"] = 4
    else:
        inputs["frequency"]["values"][1] = deepcopy(inputs["frequency"]["values"][0])
    before = deepcopy(inputs)
    with pytest.raises(
        ValueError, match="group is absent|exceeds coordinate count|selection is empty"
    ):
        style_neurons_select_source_only(None, inputs, params, "selection")
    assert inputs == before
