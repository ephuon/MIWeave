import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_context
from tests.fixtures.transformers_context import _tiny_gpt2_context


@pytest.mark.parametrize("name", ["score_activation_outliers", "score_weight_outliers"])
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("failure", [False, True], ids=["success", "runtime-error"])
def test_registered_outlier_scoring_preserves_model_state(
    tmp_path, monkeypatch, name, training, failure
) -> None:
    context = _tiny_gpt2_context(toy_context(tmp_path))
    runtime = context.model_runtime
    runtime.model.train(training)
    for index, parameter in enumerate(runtime.model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    before = snapshot_model(runtime.model)
    flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
    if name == "score_activation_outliers":
        raw = {
            "component": "layer.output",
            "layers": [0],
            "relative_multiplier": 0.01,
            "absolute_threshold": 0.0,
            "top_k": 2,
            "max_outliers_per_record_layer": 2,
        }
        failing_method = "forward"
    else:
        raw = {
            "parameter": "mlp.output_projection",
            "layers": [0],
            "statistic": "column_max_absolute",
            "axis": "input",
            "threshold_multiplier": 0.01,
            "top_k_per_layer": 2,
        }
        failing_method = "public_weight"

        def forbidden_forward(*args, **kwargs):
            raise AssertionError("weight-only scoring must not run a forward pass")

        monkeypatch.setattr(runtime, "forward", forbidden_forward)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get(name)
    params = definition.params_model.model_validate(raw).model_dump(exclude_none=True)
    if failure:

        def fail(*args, **kwargs):
            expected = False if name == "score_activation_outliers" else training
            assert runtime.model.training is expected
            raise RuntimeError("injected outlier failure")

        monkeypatch.setattr(runtime, failing_method, fail)
        with pytest.raises(RuntimeError, match="injected outlier failure"):
            definition.implementation(context, {"data": context.datasets["records"]}, params, name)
    else:
        outputs = definition.implementation(
            context, {"data": context.datasets["records"]}, params, name
        )
        assert outputs["outliers"].payload["rows"]
    assert_model_unchanged(runtime.model, before)
    assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags
