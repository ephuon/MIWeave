from __future__ import annotations

import pytest

from mi.operators.generation.generate_with_conditional_direction.operator import (
    generate_with_conditional_direction,
)
from mi.operators.shared import runtime as shared_runtime
from tests.expansion_helpers import (
    assert_model_unchanged,
    snapshot_model,
)
from tests.fixtures.direction_interventions import _conditional_params, _direction
from tests.fixtures.generation import context as _context

context = _context


def test_conditional_direction_records_dynamic_prefill_and_decode_latch(context) -> None:
    before = snapshot_model(context.model.model)
    result = generate_with_conditional_direction(
        context,
        {
            "data": context.datasets["records"],
            "model": context.model,
            "condition": _direction(context),
            "behavior": _direction(context),
        },
        _conditional_params(),
        "conditional",
    )
    rows = result["decisions"].payload["rows"]
    assert rows[0]["forward_index"] == 0 and rows[0]["active"] is True
    sequence_keys = {(row["record_id"], row["return_index"]) for row in rows}
    for sequence_key in sequence_keys:
        sequence_rows = [
            row for row in rows if (row["record_id"], row["return_index"]) == sequence_key
        ]
        assert [row["forward_index"] for row in sequence_rows] == list(range(len(sequence_rows)))
        assert len({row["raw_score"] for row in sequence_rows}) == 1
        assert len({row["active"] for row in sequence_rows}) == 1
    assert result["decisions"].payload["dynamic_latch"] is True
    assert_model_unchanged(context.model.model, before)


def test_conditional_direction_can_remain_inactive(context) -> None:
    result = generate_with_conditional_direction(
        context,
        {
            "data": context.datasets["records"],
            "condition": _direction(context),
            "behavior": _direction(context),
        },
        _conditional_params(threshold=1.0),
        "inactive",
    )
    assert result["decisions"].payload["rows"] and not any(
        row["active"] for row in result["decisions"].payload["rows"]
    )


def test_conditional_direction_rejects_behavior_before_condition(context) -> None:
    with pytest.raises(ValueError, match="after"):
        generate_with_conditional_direction(
            context,
            {
                "data": context.datasets["records"],
                "condition": _direction(context),
                "behavior": _direction(context),
            },
            _conditional_params(behavior_layer=0),
            "bad-order",
        )


def test_conditional_direction_rejects_wrong_provenance(context) -> None:
    condition = _direction(context)
    condition.payload["model_fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="fingerprint"):
        generate_with_conditional_direction(
            context,
            {
                "data": context.datasets["records"],
                "condition": condition,
                "behavior": _direction(context),
            },
            _conditional_params(),
            "bad-provenance",
        )


def test_conditional_direction_failure_cleans_dynamic_latch_and_model(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    runtime = shared_runtime._runtime(context, {})
    original = runtime.forward
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected conditional decode failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        generate_with_conditional_direction(
            context,
            {
                "data": context.datasets["records"],
                "condition": _direction(context),
                "behavior": _direction(context),
            },
            _conditional_params(),
            "conditional-fail",
        )
    assert_model_unchanged(context.model.model, before)
