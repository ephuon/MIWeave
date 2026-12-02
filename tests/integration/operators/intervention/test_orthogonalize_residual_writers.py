from __future__ import annotations

import pytest
import torch

from mi.operators.intervention.orthogonalize_residual_writers.operator import (
    orthogonalize_residual_writers,
)
from mi.operators.shared import runtime as shared_runtime
from tests.expansion_helpers import (
    assert_model_unchanged,
    snapshot_model,
)
from tests.fixtures.residual_writers import _direction as _direction
from tests.fixtures.residual_writers import context as _context
from tests.fixtures.transformers_context import _tiny_gpt2_context as _tiny_gpt2_context
from tests.fixtures.transformers_context import _tiny_llama_context as _tiny_llama_context
from tests.fixtures.transformers_context import _with_transformers_model as _with_transformers_model

context = _context


def test_orthogonalize_uses_adapter_writer_inventory_and_preserves_base(context) -> None:
    before = snapshot_model(context.model.model)
    output = orthogonalize_residual_writers(
        context, {"direction": _direction(context)}, {}, "orthogonalize"
    )["model"]
    unit = torch.ones(16) / 4
    assert output.payload.applied_update_fingerprint
    derived = output.payload.model
    for entry in shared_runtime._runtime(context, {}).residual_writer_inventory():
        parameter = (
            dict(derived.named_parameters())[entry["name"]]
            .detach()
            .float()
            .movedim(entry["axis"], -1)
        )
        assert torch.allclose(
            torch.einsum("...d,d->...", parameter, unit.to(parameter)),
            parameter.new_zeros(parameter.shape[:-1]),
            atol=1e-5,
        )
    assert_model_unchanged(context.model.model, before)


def test_orthogonalize_projects_residual_writers_on_cpu_float64(context, monkeypatch) -> None:
    original_einsum = torch.einsum
    observed = []

    def checked_einsum(equation, value, unit):
        observed.append((value.device.type, value.dtype, unit.device.type, unit.dtype))
        return original_einsum(equation, value, unit)

    monkeypatch.setattr(torch, "einsum", checked_einsum)
    orthogonalize_residual_writers(
        context, {"direction": _direction(context)}, {}, "orthogonalize-cpu"
    )

    assert observed
    assert set(observed) == {("cpu", torch.float64, "cpu", torch.float64)}


def test_orthogonalize_is_scale_invariant(context) -> None:
    left = orthogonalize_residual_writers(
        context, {"direction": _direction(context, [1.0] * 16)}, {}, "orthogonalize-1"
    )["model"].payload.model
    right = orthogonalize_residual_writers(
        context, {"direction": _direction(context, [5.0] * 16)}, {}, "orthogonalize-5"
    )["model"].payload.model
    assert all(
        torch.allclose(left.state_dict()[name], right.state_dict()[name])
        for name in left.state_dict()
    )


def test_orthogonalize_inventory_failure_keeps_base_atomic(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    runtime = shared_runtime._runtime(context, {})
    monkeypatch.setattr(
        runtime,
        "residual_writer_inventory",
        lambda: [{"name": "embedding.weight", "axis": 1}, {"name": "missing.weight", "axis": 0}],
    )
    with pytest.raises(ValueError, match="missing"):
        orthogonalize_residual_writers(
            context, {"direction": _direction(context)}, {}, "orthogonalize-fail"
        )
    assert_model_unchanged(context.model.model, before)


@pytest.mark.parametrize(
    "values, message", [([0.0] * 16, "nonzero"), ([float("nan")] * 16, "finite")]
)
def test_orthogonalize_rejects_invalid_direction(context, values, message) -> None:
    with pytest.raises(ValueError, match=message):
        orthogonalize_residual_writers(
            context, {"direction": _direction(context, values)}, {}, "orthogonalize-bad"
        )


@pytest.mark.parametrize("training", [False, True])
def test_writer_publication_failure_preserves_base_state_and_prior_bundle(
    context, monkeypatch, training
):
    from mi.operators.shared import derived_models

    model = context.model.model
    model.train(training)
    for index, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [parameter.requires_grad for parameter in model.parameters()]
    before = snapshot_model(model)
    first = orthogonalize_residual_writers(
        context, {"direction": _direction(context)}, {}, "first"
    )["model"]
    assert first.payload.model is not model
    assert first.storage_location is not None
    bundle_files = {
        path: path.read_bytes() for path in context.output_dir.rglob("*") if path.is_file()
    }
    assert bundle_files

    def fail(directory, handle, **kwargs):
        assert handle.model is not model
        raise OSError("injected bundle publication failure")

    monkeypatch.setattr(derived_models, "save_derived_model_bundle", fail)
    with pytest.raises(OSError, match="injected bundle publication failure"):
        orthogonalize_residual_writers(context, {"direction": _direction(context)}, {}, "failed")
    assert {
        path: path.read_bytes() for path in context.output_dir.rglob("*") if path.is_file()
    } == bundle_files
    assert_model_unchanged(model, before)
    assert [parameter.requires_grad for parameter in model.parameters()] == flags
