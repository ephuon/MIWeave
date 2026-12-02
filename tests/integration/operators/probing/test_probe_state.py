import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_context
from tests.fixtures.probe import _activations
from tests.fixtures.transformers_context import _tiny_gpt2_context


@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("failure", [False, True], ids=["success", "invalid-features"])
def test_registered_probe_does_not_touch_explained_model(tmp_path, monkeypatch, training, failure):
    context = _tiny_gpt2_context(toy_context(tmp_path))
    model = context.model_runtime.model
    model.train(training)
    for index, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    before = snapshot_model(model)
    flags = [parameter.requires_grad for parameter in model.parameters()]

    def forbidden_forward(*args, **kwargs):
        pytest.fail("probe must not run the explained model")

    monkeypatch.setattr(context.model_runtime, "forward", forbidden_forward)
    monkeypatch.setattr(model, "forward", forbidden_forward)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get("train_probe")
    params = definition.params_model(epochs=1, train_fraction=0.5).model_dump(exclude_none=True)
    activations = _activations()
    if failure:
        for row in activations.payload["rows"]:
            row["values"][0] = float("nan")
        with pytest.raises(ValueError, match="non-finite loss"):
            definition.implementation(context, {"activations": activations}, params, "probe")
    else:
        result = definition.implementation(context, {"activations": activations}, params, "probe")
        assert {row["variant"] for row in result["predictions"].payload["rows"]} == {
            "conditional",
            "zero_input",
        }
    assert_model_unchanged(model, before)
    assert [parameter.requires_grad for parameter in model.parameters()] == flags
