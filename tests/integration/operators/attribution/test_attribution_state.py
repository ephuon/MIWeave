from dataclasses import replace

import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import assert_model_unchanged, snapshot_model
from tests.fixtures.masked_layout import _context, _dataset, _runtime


@pytest.mark.parametrize("name", ["attribute_units", "attribute_select_units"])
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("stage", ["success", "capture", "integration", "gradient"])
def test_registered_attribution_restores_state(tmp_path, monkeypatch, name, training, stage):
    runtime = _runtime()
    data, _, _ = _dataset(runtime)
    context = _context(tmp_path, runtime, data)
    runtime.model.train(training)
    for index, parameter in enumerate(runtime.model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
    before = snapshot_model(runtime.model)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get(name)
    raw = {"layers": [0], "steps": 3, "integration_batch_size": 2}
    if name == "attribute_select_units":
        raw["threshold_ratio"] = 0.2
    params = definition.params_model.model_validate(raw).model_dump(exclude_none=True)
    original = runtime.forward
    calls = 0

    def forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        assert not runtime.model.training
        assert snapshot_model(runtime.model).hook_count > before.hook_count
        if (stage == "capture" and calls == 1) or (stage == "integration" and calls == 2):
            raise RuntimeError("injected attribution failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "forward", forward)
    if stage == "gradient":

        def fail_gradient(*args, **kwargs):
            assert calls == 2
            raise RuntimeError("injected attribution failure")

        monkeypatch.setattr(torch.autograd, "grad", fail_gradient)
    if stage == "success":
        outputs = definition.implementation(context, {"data": data}, params, name)
        assert calls == 3  # Baseline plus two integration chunks, including a partial chunk.
        assert all(value.payload["records"] for value in outputs.values())
    else:
        with pytest.raises(RuntimeError, match="injected attribution failure"):
            definition.implementation(context, {"data": data}, params, name)
    expected = replace(before, gradients={key: None for key in before.gradients})
    assert_model_unchanged(runtime.model, expected)
    assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags
