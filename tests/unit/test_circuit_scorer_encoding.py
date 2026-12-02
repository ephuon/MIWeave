from pathlib import Path

import pytest

from mi.runtime.assets import _validate_typed_asset


def test_differentiable_scorer_accepts_explicit_single_token_text() -> None:
    payload = {
        "kind": "target_logit",
        "objective": "target_logit",
        "target_field": "target_token",
        "target_encoding": "single_token_text",
    }
    assert (
        _validate_typed_asset("DifferentiableCircuitScorer", payload, Path("scorer.json"))
        is payload
    )


@pytest.mark.parametrize("encoding", ["tokenizer_default", "multi_token_text", ""])
def test_differentiable_scorer_rejects_unknown_target_encoding(encoding: str) -> None:
    with pytest.raises(ValueError, match="target_encoding"):
        _validate_typed_asset(
            "DifferentiableCircuitScorer",
            {
                "kind": "target_logit",
                "objective": "target_logit",
                "target_field": "target_token",
                "target_encoding": encoding,
            },
            Path("scorer.json"),
        )


def test_differentiable_scorer_encoding_requires_target_field() -> None:
    with pytest.raises(ValueError, match="requires target_field"):
        _validate_typed_asset(
            "DifferentiableCircuitScorer",
            {
                "kind": "target_logit",
                "objective": "target_logit",
                "target_encoding": "single_token_text",
            },
            Path("scorer.json"),
        )
