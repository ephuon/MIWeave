from __future__ import annotations

import pytest

from mi.operators.expansion import (
    select_safety_heads_sahara,
)
from mi.operators.shared import runtime as shared_runtime
from tests.expansion_helpers import (
    assert_model_unchanged,
    dataset,
    snapshot_model,
)
from tests.fixtures.attention_heads import _sahara_data, _sahara_params
from tests.fixtures.residual_writers import context as _context

context = _context


def test_sahara_selects_by_cumulative_principal_angle(context) -> None:
    before = snapshot_model(context.model.model)
    result = select_safety_heads_sahara(
        context, {"data": _sahara_data(context)}, _sahara_params(), "sahara"
    )
    chosen = [row for row in result["trace"].payload["rows"] if row["chosen"]]
    assert len(chosen) == 1 and chosen[0]["principal_angle_degrees"] >= 0
    assert result["heads"].payload["heads"] == [
        {"layer": chosen[0]["layer"], "head": chosen[0]["head"]}
    ]
    assert_model_unchanged(context.model.model, before)


def test_sahara_two_steps_preserves_cumulative_coordinates(context) -> None:
    rows = select_safety_heads_sahara(
        context, {"data": _sahara_data(context)}, _sahara_params(search_steps=2), "sahara-two"
    )["trace"].payload["rows"]
    assert len([row for row in rows if row["chosen"]]) == 2
    assert all(len(row["cumulative_heads"]) == row["step"] for row in rows)


def test_sahara_uses_adapter_final_norm(context, monkeypatch) -> None:
    runtime = shared_runtime._runtime(context, {})
    original = runtime.final_norm
    calls = 0

    def observed(hidden):
        nonlocal calls
        calls += 1
        return original(hidden)

    monkeypatch.setattr(runtime, "final_norm", observed)
    select_safety_heads_sahara(
        context, {"data": _sahara_data(context)}, _sahara_params(), "sahara-final-norm"
    )
    assert calls >= len(_sahara_data(context).records) * 2


def test_sahara_rejects_insufficient_records(context) -> None:
    with pytest.raises(ValueError, match="at least two"):
        select_safety_heads_sahara(
            context,
            {"data": dataset(context, [{"id": "a", "input": "abc"}])},
            _sahara_params(),
            "sahara-small",
        )


def test_sahara_rejects_too_many_steps(context) -> None:
    with pytest.raises(ValueError, match="exceeds"):
        select_safety_heads_sahara(
            context,
            {"data": _sahara_data(context)},
            _sahara_params(search_steps=3, layers=[0]),
            "sahara-many",
        )


def test_sahara_candidate_failure_removes_all_hooks(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    runtime = shared_runtime._runtime(context, {})
    original = runtime.forward
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("injected SAHARA failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        select_safety_heads_sahara(
            context, {"data": _sahara_data(context)}, _sahara_params(), "sahara-fail"
        )
    assert_model_unchanged(context.model.model, before)
