from __future__ import annotations

import pytest

from mi.operators.expansion import (
    eap_discover_circuit,
)
from mi.operators.shared import runtime as shared_runtime
from tests.expansion_helpers import (
    artifact,
    assert_model_unchanged,
    snapshot_model,
)
from tests.fixtures.circuits import (
    _eap_data,
    _eap_params,
    _eap_scorer,
    _run_eap_on_tiny_transformer_lens,
)
from tests.fixtures.residual_writers import context as _context

context = _context


def test_eap_uses_corrupted_minus_clean_and_one_dataset_reduction(context) -> None:
    before = snapshot_model(context.model.model)
    output = eap_discover_circuit(
        context, {"data": _eap_data(context), "scorer": _eap_scorer(context)}, _eap_params(), "eap"
    )
    row = output["attributions"].payload["rows"][0]
    assert len(row["per_record_contributions"]) == 2
    assert row["score"] == pytest.approx(
        sum(abs(value) for value in row["per_record_contributions"]) / 2
    )
    assert output["circuit"].payload["dataset_reduction"] == "mean_absolute"
    assert_model_unchanged(context.model.model, before)


def test_eap_identical_pairs_have_zero_contribution(context) -> None:
    row = eap_discover_circuit(
        context,
        {"data": _eap_data(context, same=True), "scorer": _eap_scorer(context)},
        _eap_params(),
        "eap-zero",
    )["attributions"].payload["rows"][0]
    assert row["score"] == pytest.approx(0.0, abs=1e-12)


def test_eap_logit_difference_resolves_explicit_per_record_token_text(context) -> None:
    data = _eap_data(context)
    for record in data.records:
        record["positive"] = "a"
        record["negative"] = "b"
    scorer = artifact(
        "DifferentiableCircuitScorer",
        {
            "kind": "logit_difference",
            "objective": "logit_difference",
            "positive_field": "positive",
            "negative_field": "negative",
        },
    )

    output = eap_discover_circuit(
        context,
        {"data": data, "scorer": scorer},
        _eap_params(),
        "eap-record-token-text",
    )

    assert output["attributions"].payload["rows"]


def test_eap_rejects_mismatched_pair_lengths(context) -> None:
    with pytest.raises(ValueError, match="lengths"):
        eap_discover_circuit(
            context,
            {"data": _eap_data(context, unequal=True), "scorer": _eap_scorer(context)},
            _eap_params(),
            "eap-bad",
        )


def test_eap_failure_restores_mode_hooks_and_gradients(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    runtime = shared_runtime._runtime(context, {})
    original = runtime.forward
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected EAP failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        eap_discover_circuit(
            context,
            {"data": _eap_data(context), "scorer": _eap_scorer(context)},
            _eap_params(),
            "eap-fail",
        )
    assert_model_unchanged(context.model.model, before)


def test_eap_runs_on_tiny_transformer_lens_backend(context) -> None:
    _run_eap_on_tiny_transformer_lens(context)


def test_eap_builds_full_acdc_candidate_graph_and_restores_flags(context) -> None:
    _run_eap_on_tiny_transformer_lens(context, full_graph=True)


def test_eap_full_graph_failure_restores_transformer_lens_flags(context) -> None:
    _run_eap_on_tiny_transformer_lens(context, full_graph=True, injected_failure=True)
