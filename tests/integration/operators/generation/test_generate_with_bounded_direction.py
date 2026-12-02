from __future__ import annotations

import pytest

from mi.operators.generation.generate_text import operator as generation_operator
from mi.operators.generation.generate_with_bounded_direction.operator import (
    generate_with_bounded_direction,
)
from mi.operators.shared import runtime as shared_runtime
from tests.expansion_helpers import (
    assert_model_unchanged,
    snapshot_model,
)
from tests.fixtures.direction_interventions import _direction_set
from tests.fixtures.generation import _generation_params
from tests.fixtures.generation import context as _context

context = _context


@pytest.mark.parametrize(
    "maximum, expected",
    [
        (1, [True, False, False, False]),
        (3, [True, True, True, False]),
        ("all", [True, True, True, True]),
    ],
)
def test_bounded_direction_applies_exact_forward_budget(context, maximum, expected) -> None:
    before = snapshot_model(context.model.model)
    result = generate_with_bounded_direction(
        context,
        {"data": context.datasets["records"], "directions": _direction_set(context)},
        {
            **_generation_params(),
            "source_layer": 0,
            "target_layers": [1],
            "target_component": "layer.input",
            "strength": 2.0,
            "prefill_tokens": {"mode": "all_valid"},
            "max_generation_forwards": maximum,
        },
        f"bounded-{maximum}",
    )
    rows = result["trace"].payload["rows"]
    sequence_keys = {(row["record_id"], row["return_index"]) for row in rows}
    for sequence_key in sequence_keys:
        sequence_rows = [
            row for row in rows if (row["record_id"], row["return_index"]) == sequence_key
        ]
        assert [row["applied"] for row in sequence_rows] == expected
    assert_model_unchanged(context.model.model, before)


@pytest.mark.parametrize("maximum", [None, 0, -1, True])
def test_bounded_direction_rejects_missing_or_invalid_forward_budget(maximum) -> None:
    plan = {
        "schedule": "bounded_generation_forwards",
        "max_generation_forwards": maximum,
    }
    with pytest.raises(ValueError, match="max_generation_forwards"):
        generation_operator._generation_forward_plans(
            [plan],
            phase="prompt",
            forward_index=0,
            record_id="a",
            return_index=0,
        )


def test_bounded_direction_rejects_wrong_model(context) -> None:
    directions = _direction_set(context)
    directions.payload["model_fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="model fingerprint"):
        generate_with_bounded_direction(
            context,
            {"data": context.datasets["records"], "directions": directions},
            {
                **_generation_params(),
                "source_layer": 0,
                "target_layers": [1],
                "target_component": "layer.input",
                "strength": 1.0,
                "prefill_tokens": {"mode": "all_valid"},
                "max_generation_forwards": 1,
            },
            "bad-model",
        )


def test_bounded_direction_rejects_duplicate_target_layers(context) -> None:
    with pytest.raises(ValueError, match="unique"):
        generate_with_bounded_direction(
            context,
            {"data": context.datasets["records"], "directions": _direction_set(context)},
            {
                **_generation_params(),
                "source_layer": 0,
                "target_layers": [1, 1],
                "target_component": "layer.input",
                "strength": 1.0,
                "prefill_tokens": {"mode": "all_valid"},
                "max_generation_forwards": 1,
            },
            "bounded-duplicate",
        )


def test_bounded_direction_decode_failure_restores_model(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    runtime = shared_runtime._runtime(context, {})
    original = runtime.forward
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected bounded decode failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        generate_with_bounded_direction(
            context,
            {"data": context.datasets["records"], "directions": _direction_set(context)},
            {
                **_generation_params(),
                "source_layer": 0,
                "target_layers": [1],
                "target_component": "layer.input",
                "strength": 1.0,
                "prefill_tokens": {"mode": "all_valid"},
                "max_generation_forwards": 3,
            },
            "bounded-fail",
        )
    assert_model_unchanged(context.model.model, before)
