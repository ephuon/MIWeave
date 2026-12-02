"""Behavior of historical builtin toy entry points, independent of registration."""

import math

import pytest
import torch

from mi.core.artifacts import Artifact
from mi.operators import builtin
from tests.expansion_helpers import dataset, toy_context


@pytest.fixture
def context(tmp_path):
    return toy_context(tmp_path)


def test_legacy_capture_probe_and_information_pipeline(context):
    inputs = {"data": context.datasets["records"]}
    activations = builtin.capture_activations(context, inputs, {"layers": [0]}, "capture")[
        "activations"
    ]
    assert [row["record_id"] for row in activations.payload["rows"]] == ["a", "b"]
    assert activations.model_fingerprint == context.model.fingerprint
    predictions = builtin.train_probe(context, {"activations": activations}, {}, "probe")[
        "predictions"
    ]
    assert predictions.payload["labels"] == ["negative", "positive"]
    for row in predictions.payload["rows"]:
        assert sum(row["probabilities"]) == pytest.approx(1.0)
        assert row["zero_probabilities"] == [0.5, 0.5]
    metrics = builtin.compute_v_information(
        context, {"predictions": predictions}, {}, "information"
    )["metrics"].payload
    assert metrics["count"] == 2
    assert metrics["zero_cross_entropy"] == pytest.approx(-math.log(0.51))
    assert metrics["v_information"] > 0


def test_legacy_direction_plan_generation_and_scoring(context):
    pair = dataset(context, [{"id": "pair", "input": {"positive": "abc", "negative": "abc"}}])
    direction = builtin.build_direction(
        context,
        {"data": pair},
        {"layer": 0, "positive_member": "positive", "negative_member": "negative"},
        "direction",
    )["direction"]
    assert torch.count_nonzero(torch.tensor(direction.payload["direction"])) == 0
    plans = builtin.define_intervention(
        context, {"direction": direction}, {"strength": 0.5}, "plan"
    )["planlist"]
    assert plans.payload[0]["strength"] == 0.5
    data = context.datasets["records"]
    plain = builtin.generate_text(context, {"data": data}, {"max_new_tokens": 2}, "generate")
    intervened = builtin.generate_text(
        context, {"data": data, "planlist": plans}, {"max_new_tokens": 2}, "generate"
    )
    assert plain["generations"].to_dict() == intervened["generations"].to_dict()
    assert all(len(r["generated_ids"]) == 2 for r in plain["generations"].payload["rows"])
    scored = builtin.score_model(context, {"data": data}, {"return_token_scores": True}, "score")
    for row, token_row in zip(
        scored["scores"].payload["rows"], scored["token_scores"].payload["rows"], strict=True
    ):
        assert row["record_id"] == token_row["record_id"]
        assert row["mean_nll"] == pytest.approx(sum(token_row["nll"]) / len(token_row["nll"]))
        assert row["perplexity"] == pytest.approx(math.exp(row["mean_nll"]))
    choices = dataset(context, [{"id": "x", "input": "abc", "candidates": ["d", "d"]}])
    evaluation = builtin.score_continuations(context, {"data": choices}, {}, "choices")[
        "evaluation"
    ]
    row = evaluation.payload["rows"][0]
    assert row["success"] is True
    assert row["scores"][0] == row["scores"][1]


def test_legacy_generation_evaluation(context):
    data = dataset(context, [{"id": "x", "input": "abc", "reference": "YES yes"}])
    generations = Artifact(
        "GenerationTable", {"rows": [{"record_id": "x", "continuation": " yes yes "}]}
    )
    metrics = builtin.evaluate_generations(
        context, {"data": data, "generations": generations}, {}, "evaluate"
    )["metrics"].payload
    assert metrics == {"accuracy": 1.0, "count": 1}
    quality = builtin.evaluate_generation_quality(
        context, {"generations": generations}, {"ngram_orders": [1]}, "quality"
    )["metrics"].payload
    assert quality["count"] == 1
    assert quality["ngram_entropy"][1] == pytest.approx(-math.log(1 + 1e-12))


def test_legacy_moment_rome_and_weight_clone(context):
    data = dataset(context, [{"id": "x", "input": "a", "target": "d"}])
    inputs = {"data": data}
    moment = builtin.compute_activation_second_moment(context, inputs, {"layer": 0}, "moment")[
        "moment"
    ]
    matrix = torch.tensor(moment.payload["matrix"])
    assert torch.equal(matrix, matrix.T)
    assert torch.all(matrix.diag() >= 0)
    before = {
        name: value.detach().clone() for name, value in context.model.model.named_parameters()
    }
    updates = builtin.rome_compute_update(
        context, {**inputs, "moment": moment}, {"layer": 0}, "rome"
    )["updates"]
    item = updates.payload["updates"][0]
    assert item["rank"] == 1
    assert torch.count_nonzero(torch.tensor(item["delta"])) > 0
    edited = builtin.apply_weight_updates(context, {"updates": updates}, {}, "apply")["model"]
    assert edited.cacheable is False
    assert edited.payload.model is not context.model.model
    assert edited.payload.applied_update_fingerprint == updates.payload["fingerprint"]
    assert edited.payload.parent_fingerprint == context.model.fingerprint
    for name, value in context.model.model.named_parameters():
        assert torch.equal(value, before[name])
    changed = dict(edited.payload.model.named_parameters())[item["parameter"]]
    assert torch.equal(changed, before[item["parameter"]] + torch.tensor(item["delta"]))


@pytest.mark.parametrize("case", ["model", "paired", "labels", "direction", "moment", "updates"])
def test_legacy_rejects_invalid_inputs_without_mutating_weights(context, case):
    before = {
        name: value.detach().clone() for name, value in context.model.model.named_parameters()
    }
    data = context.datasets["records"]
    calls = {
        "model": (
            builtin.generate_text,
            {"data": data, "model": object()},
            {},
            TypeError,
            "ModelHandle",
        ),
        "paired": (builtin.build_direction, {"data": data}, {}, ValueError, "exactly one paired"),
        "labels": (
            builtin.train_probe,
            {"activations": Artifact("ActivationSet", {"rows": []})},
            {},
            ValueError,
            "two labels",
        ),
        "direction": (
            builtin.define_intervention,
            {"direction": Artifact("ActivationDirection", {"model_fingerprint": "wrong"})},
            {},
            ValueError,
            "fingerprint",
        ),
        "moment": (
            builtin.rome_compute_update,
            {
                "data": data,
                "moment": Artifact("ActivationSecondMoment", {"model_fingerprint": "wrong"}),
            },
            {},
            ValueError,
            "fingerprint",
        ),
        "updates": (
            builtin.apply_weight_updates,
            {"updates": Artifact("WeightUpdateSet", {"base_model_fingerprint": "wrong"})},
            {},
            ValueError,
            "fingerprint",
        ),
    }
    function, inputs, params, error, message = calls[case]
    with pytest.raises(error, match=message):
        function(context, inputs, params, "invalid")
    for name, value in context.model.model.named_parameters():
        assert torch.equal(value, before[name])
