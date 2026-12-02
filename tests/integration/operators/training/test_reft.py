from __future__ import annotations

import pytest
import torch

from mi.operators.expansion import (
    reft_train_intervention,
)
from mi.runtime.model_runtime import ModelRuntime
from tests.expansion_helpers import (
    assert_model_unchanged,
    snapshot_model,
)
from tests.fixtures.residual_writers import context as _context
from tests.fixtures.training import _reft_params, _training_data

context = _context


def test_reft_reports_finite_loss_and_frozen_base(context) -> None:
    before = snapshot_model(context.model.model)
    output = reft_train_intervention(
        context, {"data": _training_data(context, span_name="prompt_span")}, _reft_params(), "reft"
    )
    assert torch.isfinite(torch.tensor(output["intervention"].payload["epoch_losses"])).all()
    assert output["model"].payload.parent_fingerprint == context.model.fingerprint
    for overlay in output["model"].payload.model.reft_overlays.values():
        rotation = overlay.rotation.detach().float()
        assert torch.allclose(
            rotation @ rotation.T,
            torch.eye(rotation.shape[0], device=rotation.device, dtype=rotation.dtype),
            atol=1e-5,
            rtol=1e-5,
        )
    assert_model_unchanged(context.model.model, before)


def test_reft_is_deterministic_for_same_step_and_inputs(context) -> None:
    data = _training_data(context, span_name="prompt_span")
    left = reft_train_intervention(context, {"data": data}, _reft_params(), "reft-deterministic")
    right = reft_train_intervention(context, {"data": data}, _reft_params(), "reft-deterministic")
    assert (
        left["intervention"].payload["fingerprint"] == right["intervention"].payload["fingerprint"]
    )


def test_reft_rejects_rank_larger_than_hidden_size(context) -> None:
    with pytest.raises(ValueError, match="rank"):
        reft_train_intervention(
            context,
            {"data": _training_data(context, span_name="prompt_span")},
            _reft_params(rank=17),
            "reft-rank",
        )


def test_reft_failure_does_not_mutate_base(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    original = ModelRuntime.forward

    def fail(self, *args, **kwargs):
        if self.handle.fingerprint != context.model.fingerprint:
            raise RuntimeError("injected ReFT failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ModelRuntime, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        reft_train_intervention(
            context,
            {"data": _training_data(context, span_name="prompt_span")},
            _reft_params(),
            "reft-fail",
        )
    assert_model_unchanged(context.model.model, before)
