from pathlib import Path

import pytest
import torch

from mi.core.executor import build_context
from mi.operators.selection.select_activation_change_units import operator
from tests.fixtures.cross_model import _config


def _two_token_context(tmp_path):
    config = _config(tmp_path)
    Path(config.environment.data["prompts"].source).write_text(
        '{"id":"one","input":"<5><6>"}\n', encoding="utf-8"
    )
    return build_context(config, tmp_path / "two-token.yaml")


@pytest.mark.parametrize(
    "selection", [{"mode": "top_k", "k": 2}, {"mode": "top_fraction", "fraction": 0.5}]
)
def test_activation_change_rms_global_ranking_and_fraction_rounding(
    tmp_path, monkeypatch, selection
):
    context = _two_token_context(tmp_path)
    reference, target = context.model_runtime, context.model_runtimes["dpo"]

    def capture(runtime, ids, mask, coordinates):
        assert ids.shape == (1, 2)
        value = (
            torch.tensor([[[3.0, 0.0, 4.0], [3.0, 4.0, 0.0]]])
            if runtime is reference
            else torch.zeros(1, 2, 3)
        )
        return {coordinate: value for coordinate in coordinates}

    monkeypatch.setattr(operator, "_capture_many", capture)
    outputs = operator.select_activation_change_units(
        context,
        {
            "data": context.datasets["prompts"],
            "reference_model": reference.handle,
            "model": target.handle,
        },
        {"layers": [0], "token_scope": "prompt_all", "selection": selection},
        "rms",
    )
    scores = outputs["scores"].payload
    assert scores["token_occurrence_count"] == 2
    assert [row["rms_change"] for row in scores["rows"]] == pytest.approx([3.0, 8**0.5, 8**0.5])
    assert [row["rank"] for row in scores["rows"]] == [1, 2, 3]
    assert outputs["selection"].payload["layers"] == {"0": [0, 1]}


def test_activation_change_completion_is_shared_by_both_models(tmp_path, monkeypatch):
    context = _two_token_context(tmp_path)
    reference, target = context.model_runtime, context.model_runtimes["dpo"]
    calls = []
    original = operator._capture_many

    def capture(runtime, ids, mask, coordinates):
        calls.append((runtime, ids.clone(), mask.clone()))
        return original(runtime, ids, mask, coordinates)

    monkeypatch.setattr(operator, "_capture_many", capture)
    outputs = operator.select_activation_change_units(
        context,
        {
            "data": context.datasets["prompts"],
            "reference_model": reference.handle,
            "model": target.handle,
        },
        {
            "layers": [0],
            "token_scope": "completion",
            "max_new_tokens": 3,
            "stop_on_eos": False,
            "selection": {"mode": "top_k", "k": 2},
        },
        "completion",
    )
    assert len(calls) == 2 and calls[0][0] is target and calls[1][0] is reference
    assert torch.equal(calls[0][1], calls[1][1]) and torch.equal(calls[0][2], calls[1][2])
    assert calls[0][1].shape == (1, 5)
    assert outputs["scores"].payload["token_occurrence_count"] == 3
    assert outputs["scores"].payload["generation"] is not None
