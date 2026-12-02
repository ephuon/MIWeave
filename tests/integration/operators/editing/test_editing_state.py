import importlib
from dataclasses import replace

import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import (
    artifact,
    assert_model_unchanged,
    dataset,
    snapshot_model,
    toy_context,
)
from tests.fixtures.transformers_context import _tiny_gpt2_context


def _case(tmp_path, name):
    context = _tiny_gpt2_context(toy_context(tmp_path), layers=2)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get(name)
    records = [{"id": "a", "input": "A is", "subject": "A", "target": " B", "edit_key": "one"}]
    inputs = {"data": dataset(context, records)}
    moments = [
        artifact(
            "ActivationSecondMoment",
            {
                "model_fingerprint": context.model.fingerprint,
                "component": "mlp.post_activation",
                "layer": layer,
                "matrix": torch.eye(64).tolist(),
            },
        )
        for layer in range(2)
    ]
    raw = {"optimization_steps": 2, "early_stop_loss": None, "emit_diagnostics": True}
    if name == "rome.compute_update":
        inputs["moment"] = moments[0]
        raw["layer"] = 0
    else:
        inputs["moments"] = moments
        raw.update(layers=[0, 1], moment_weight=10.0)
    return context, definition, inputs, definition.params_model.model_validate(raw).model_dump()


@pytest.mark.parametrize("name", ["rome.compute_update", "memit.compute_updates"])
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("stage", ["success", "forward", "sidecar"])
def test_editing_restores_state_after_success_failure_and_retry(
    tmp_path, monkeypatch, name, training, stage
):
    context, definition, inputs, params = _case(tmp_path, name)
    runtime = context.model_runtime
    module = importlib.import_module(definition.implementation.__module__)
    runtime.model.train(training)
    for index, parameter in enumerate(runtime.model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    before = snapshot_model(runtime.model)
    requires_grad = [parameter.requires_grad for parameter in runtime.model.parameters()]
    expected = replace(before, gradients={name: None for name in before.gradients})
    with monkeypatch.context() as patch:
        if stage == "forward":
            original = runtime.forward
            calls = 0

            def fail(*args, **kwargs):
                nonlocal calls
                calls += 1
                output = original(*args, **kwargs)
                if calls == 2:
                    raise RuntimeError("injected editing forward failure")
                return output

            patch.setattr(runtime, "forward", fail)
        elif stage == "sidecar":

            def fail(*args, **kwargs):
                raise RuntimeError("injected editing sidecar failure")

            patch.setattr(module, "save_tensor_sidecar", fail)
        if stage == "success":
            result = definition.implementation(context, inputs, params, "edit")
            assert result["updates"].payload["updates"]
            assert "diagnostics" in result
        else:
            with pytest.raises(RuntimeError, match="injected editing"):
                definition.implementation(context, inputs, params, "edit")
    assert_model_unchanged(runtime.model, expected)
    assert [parameter.requires_grad for parameter in runtime.model.parameters()] == requires_grad
    result = definition.implementation(context, inputs, params, "retry")
    assert result["updates"].payload["base_model_fingerprint"] == context.model.fingerprint
    assert_model_unchanged(runtime.model, expected)
    assert [parameter.requires_grad for parameter in runtime.model.parameters()] == requires_grad


@pytest.mark.parametrize("invalid", ["fingerprint", "parameter", "shape", "nonfinite"])
def test_apply_weight_updates_rejects_invalid_batch_atomically(tmp_path, invalid):
    context = _tiny_gpt2_context(toy_context(tmp_path))
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get("apply_weight_updates")
    name, parameter = next(iter(context.model.model.named_parameters()))
    valid = {"parameter": name, "delta": torch.ones_like(parameter).tolist()}
    bad = {**valid}
    fingerprint = context.model.fingerprint
    if invalid == "fingerprint":
        fingerprint = "wrong-model"
    elif invalid == "parameter":
        bad["parameter"] = "missing.parameter"
    elif invalid == "shape":
        bad["shape"] = [1]
    else:
        bad["delta"] = torch.full_like(parameter, float("nan")).tolist()
    before = snapshot_model(context.model.model)
    with pytest.raises(ValueError):
        definition.implementation(
            context,
            {
                "updates": artifact(
                    "WeightUpdateSet",
                    {
                        "base_model": fingerprint,
                        "items": [valid, bad],
                    },
                )
            },
            {},
            "apply",
        )
    assert_model_unchanged(context.model.model, before)
