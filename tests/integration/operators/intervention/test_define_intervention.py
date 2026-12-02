from __future__ import annotations

from pathlib import Path

import pytest

from mi.core.artifacts import Artifact
from mi.core.executor import build_context
from mi.operators.intervention.define_intervention.operator import (
    define_intervention,
)
from tests.expansion_helpers import toy_context
from tests.fixtures.common_operator_config import _config


def test_direction_tokenizer_fingerprint_mismatch_is_rejected(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        operator="score_model",
        params={"metrics": ["mean_nll"]},
        outputs=["$steps.method.scores"],
    )
    context = build_context(config, tmp_path / "direction-mismatch.yaml")
    direction = Artifact(
        "ActivationDirection",
        {
            "model_fingerprint": context.model.fingerprint,
            "tokenizer_fingerprint": "wrong-tokenizer",
            "source_component": "layer.input",
            "source_layer": 0,
            "values": [[0.0] * 16],
        },
    )
    with pytest.raises(ValueError, match="tokenizer fingerprint"):
        define_intervention(
            context,
            {"direction": direction},
            {
                "mode": "add",
                "strength": 1.0,
                "scope": "prompt_only",
                "position": "front",
            },
            "define",
        )


def test_grouped_unit_plan_keeps_requested_order_noop_and_stable_identity(tmp_path, monkeypatch):
    context = toy_context(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("defining an intervention must not execute the model")

    monkeypatch.setattr(context.model_runtime, "forward", forbidden)
    selection = Artifact(
        "GroupedNeuronSelection",
        {
            "component": "mlp.post_activation",
            "group_dimension": "language",
            "groups": {"empty": {"0": []}, "active": {"0": [1, 3]}},
        },
    )
    params = {"action": "zero", "tokens": "last", "group_values": ["active", "empty"]}
    first = define_intervention(context, {"selection": selection}, params, "first")["planlist"]
    second = define_intervention(context, {"selection": selection}, params, "second")["planlist"]
    assert first.payload == second.payload
    assert first.payload["group_dimension"] == "language"
    assert [item["group_value"] for item in first.payload["items"]] == ["active", "empty"]
    assert [item["plan"]["is_noop"] for item in first.payload["items"]] == [False, True]
    assert first.payload["items"][0]["plan"]["target"]["layers"] == {"0": [1, 3]}
    assert first.payload["items"][0]["plan"]["schedule"] == "forward"


@pytest.mark.parametrize("both", [False, True])
def test_intervention_requires_exactly_one_source(tmp_path, both):
    inputs = {"selection": {}, "direction": {}} if both else {}
    with pytest.raises(ValueError, match="exactly one"):
        define_intervention(toy_context(tmp_path), inputs, {"action": "zero"}, "define")
