import pytest

from mi.operators.selection.select_lape.operator import select_lape


def test_lape_selects_low_entropy_neurons_and_assigns_languages() -> None:
    frequency = {
        "scores_fingerprint": "frequency",
        "model_fingerprint": "model",
        "data_fingerprint": "data",
        "tokenizer_fingerprint": "tokenizer",
        "component": "mlp.nonlinearity_output",
        "activation_threshold": 0.0,
        "dimensions": ["language", "layer", "neuron"],
        "coordinates": {
            "language": ["en", "zh"],
            "layer": [0],
            "neuron": [0, 1, 2, 3],
        },
        "values": [
            [[0.9, 0.1, 0.8, 0.5]],
            [[0.1, 0.9, 0.2, 0.5]],
        ],
    }
    result = select_lape(
        None,  # type: ignore[arg-type]
        {"frequency": frequency},
        {"filter_rate": 0.0, "top_rate": 0.5, "activation_bar_ratio": 0.5},
        "select",
    )["selection"].payload

    assert result["selected_coordinate_count"] == 2
    assert result["groups"]["en"]["0"] == [0]
    assert result["groups"]["zh"]["0"] == [1]
    assert result["model_fingerprint"] == "model"


@pytest.mark.parametrize("values", [[[[0.5]]], [[[float("inf")]], [[0.5]]]])
def test_lape_rejects_shape_or_nonfinite_frequency(values) -> None:
    frequency = {
        "dimensions": ["language", "layer", "neuron"],
        "coordinates": {"language": ["en", "zh"], "layer": [0], "neuron": [0]},
        "values": values,
    }
    with pytest.raises(ValueError, match="shape mismatch|finite values"):
        select_lape(None, {"frequency": frequency}, {}, "select")
