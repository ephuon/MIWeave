from __future__ import annotations

import pytest

from mi.data.token_layout import TokenLayout
from mi.operators.generation.generate_text import operator as common
from mi.operators.generation.generate_with_unit_intervention.operator import (
    generate_with_unit_intervention,
)
from tests.expansion_helpers import (
    assert_model_unchanged,
    dataset,
    snapshot_model,
)
from tests.fixtures.generation import _generation_params, _unit_plan
from tests.fixtures.generation import context as _context

context = _context


def test_generate_with_unit_intervention_changes_generation(context) -> None:
    inputs = {"data": context.datasets["records"], "model": context.model}
    baseline = generate_with_unit_intervention(context, inputs, _generation_params(), "base")[
        "generations"
    ].payload["rows"][0]
    changed = generate_with_unit_intervention(
        context, {**inputs, "planlist": _unit_plan(context)}, _generation_params(), "changed"
    )["generations"].payload["rows"][0]
    assert baseline["generated_token_ids"] != changed["generated_token_ids"]


def test_generate_with_unit_intervention_isolated_return_sequence_state(context) -> None:
    result = generate_with_unit_intervention(
        context,
        {
            "data": context.datasets["records"],
            "model": context.model,
            "planlist": _unit_plan(context),
        },
        _generation_params(num_return_sequences=2),
        "multi",
    )
    rows = result["generations"].payload["rows"]
    assert [row["return_index"] for row in rows] == [0, 1]
    assert all(len(row["generated_token_ids"]) > 0 for row in rows)


def test_generate_with_unit_intervention_is_padding_side_safe(context, monkeypatch) -> None:
    records = [{"id": "left", "input": "ab"}, {"id": "right", "input": "ab"}]
    data = dataset(context, records)
    valid = tuple(context.tokenizer.encode("ab", add_special_tokens=False))
    assert context.tokenizer.pad_token_id is not None
    pad = int(context.tokenizer.pad_token_id)
    data.layouts = {
        "left": (
            TokenLayout(
                (pad, pad, *valid),
                (0, 0, 1, 1),
                ("<pad>", "<pad>", "a", "b"),
                prompt_length=4,
            ),
        ),
        "right": (
            TokenLayout(
                (*valid, pad, pad),
                (1, 1, 0, 0),
                ("a", "b", "<pad>", "<pad>"),
                prompt_length=4,
            ),
        ),
    }
    monkeypatch.setattr(common, "_sample_token", lambda *args, **kwargs: 3)
    rows = generate_with_unit_intervention(
        context,
        {"data": data, "planlist": _unit_plan(context)},
        _generation_params(max_new_tokens=3),
        "padding",
    )["generations"].payload["rows"]
    assert rows[0]["generated_token_ids"] == rows[1]["generated_token_ids"] == [3, 3, 3]


def test_generate_with_unit_intervention_stops_on_eos(context, monkeypatch) -> None:
    assert context.tokenizer.eos_token_id is not None
    eos = int(context.tokenizer.eos_token_id)
    monkeypatch.setattr(common, "_sample_token", lambda *args, **kwargs: eos)
    row = generate_with_unit_intervention(
        context,
        {"data": context.datasets["records"], "planlist": _unit_plan(context)},
        _generation_params(max_new_tokens=4),
        "eos",
    )["generations"].payload["rows"][0]
    assert row["generated_token_ids"] == [eos]
    assert row["finish_reason"] == "eos"


def test_generate_with_unit_intervention_success_restores_model_state(context) -> None:
    before = snapshot_model(context.model.model)
    generate_with_unit_intervention(
        context,
        {
            "data": context.datasets["records"],
            "model": context.model,
            "planlist": _unit_plan(context),
        },
        _generation_params(),
        "unit-clean",
    )
    assert_model_unchanged(context.model.model, before)


def test_generate_with_unit_intervention_decode_failure_removes_state(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    runtime = common._runtime(context, {})
    original = runtime.forward
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected decode failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        generate_with_unit_intervention(
            context,
            {"data": context.datasets["records"], "planlist": _unit_plan(context)},
            _generation_params(),
            "unit-fail",
        )
    assert_model_unchanged(context.model.model, before)


@pytest.mark.parametrize(
    "stage",
    ["layout", "prefill", "first_decode", "later_decode", "sampling", "output"],
)
def test_generation_runtime_failure_stage_restores_all_state(context, monkeypatch, stage) -> None:
    before = snapshot_model(context.model.model)
    runtime = common._runtime(context, {})
    original_forward = runtime.forward
    calls = 0

    if stage == "layout":

        def fail_layout(*args, **kwargs):
            raise RuntimeError("injected layout")

        monkeypatch.setattr(common, "_record_layout", fail_layout)
    elif stage == "sampling":

        def fail_sampling(*args, **kwargs):
            raise RuntimeError("injected sampling")

        monkeypatch.setattr(common, "_sample_token", fail_sampling)
    elif stage == "output":
        monkeypatch.setattr(common, "_sample_token", lambda *args, **kwargs: 3)

        def fail_output(*args, **kwargs):
            raise RuntimeError("injected output")

        monkeypatch.setattr(context.tokenizer, "decode", fail_output)
    else:
        failure_call = {"prefill": 1, "first_decode": 2, "later_decode": 3}[stage]
        monkeypatch.setattr(common, "_sample_token", lambda *args, **kwargs: 3)

        def fail_forward(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == failure_call:
                raise RuntimeError(f"injected {stage}")
            return original_forward(*args, **kwargs)

        monkeypatch.setattr(runtime, "forward", fail_forward)

    with pytest.raises(RuntimeError, match="injected"):
        generate_with_unit_intervention(
            context,
            {"data": context.datasets["records"], "planlist": _unit_plan(context)},
            _generation_params(max_new_tokens=4),
            f"failure-{stage}",
        )
    assert_model_unchanged(context.model.model, before)


@pytest.mark.parametrize("schedule", ["forward", "unknown"])
def test_generate_with_unit_intervention_rejects_invalid_generation_schedule(
    context, schedule
) -> None:
    with pytest.raises(ValueError):
        generate_with_unit_intervention(
            context,
            {
                "data": context.datasets["records"],
                "model": context.model,
                "planlist": _unit_plan(context, schedule=schedule),
            },
            _generation_params(),
            "bad-unit",
        )
