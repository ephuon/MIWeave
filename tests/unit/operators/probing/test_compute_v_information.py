import math

import pytest

from mi.core.artifacts import Artifact
from mi.operators.probing.compute_v_information.operator import compute_v_information


def _predictions():
    return Artifact(
        "ProbePredictions",
        {
            "rows": [
                {
                    "record_id": "a",
                    "component": "layer.output",
                    "layer": 0,
                    "token_slot": "last",
                    "variant": variant,
                    "true_label": "A",
                    "predicted_label": "A",
                    "probabilities": {"A": probability},
                    "true_label_log_probability": math.log(probability),
                    "group_values": {},
                }
                for variant, probability in [("conditional", 0.8), ("zero_input", 0.5)]
            ]
        },
    )


@pytest.mark.parametrize("offset", [0.0, 0.01])
def test_v_information_matches_entropy_difference_without_model(offset):
    output = compute_v_information(
        None, {"predictions": _predictions()}, {"probability_offset": offset}, "info"
    )["metrics"].payload
    assert output["v_information"] == pytest.approx(math.log2((0.8 + offset) / (0.5 + offset)))
    assert output["count"] == 1
    assert output["rows"][0]["conditional_accuracy"] == 1.0


@pytest.mark.parametrize("mismatch", ["variant", "record_id", "true_label"])
def test_v_information_rejects_unpaired_predictions(mismatch):
    predictions = _predictions()
    predictions.payload["rows"][1][mismatch] = "different"
    with pytest.raises(ValueError, match="requires|same test records|disagree"):
        compute_v_information(None, {"predictions": predictions}, {}, "info")
