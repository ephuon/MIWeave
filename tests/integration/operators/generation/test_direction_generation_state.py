import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.generation.generate_text import operator as generation
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_context
from tests.fixtures.direction_interventions import _conditional_params, _direction, _direction_set
from tests.fixtures.transformers_context import _tiny_transformers_context


@pytest.mark.parametrize(
    "name", ["generate_with_conditional_direction", "generate_with_bounded_direction"]
)
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("stage", ["success", "prefill", "decode"])
def test_direction_generation_cleanup_and_retry_isolation(
    tmp_path, monkeypatch, name, training, stage
):
    context = _tiny_transformers_context(toy_context(tmp_path))
    runtime = context.model_runtime
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get(name)
    inputs = {"data": context.datasets["records"]}
    if name == "generate_with_conditional_direction":
        inputs.update(condition=_direction(context), behavior=_direction(context))
        raw = _conditional_params(max_new_tokens=3)
    else:
        inputs["directions"] = _direction_set(context)
        raw = {
            "source_layer": 0,
            "target_layers": [1],
            "target_component": "layer.input",
            "strength": 2.0,
            "prefill_tokens": {"mode": "all_valid"},
            "max_generation_forwards": 2,
            "strategy": "greedy",
            "max_new_tokens": 3,
        }
    params = definition.params_model.model_validate(raw).model_dump(exclude_none=True)
    runtime.model.train(training)
    for index, parameter in enumerate(runtime.model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
    before = snapshot_model(runtime.model)
    monkeypatch.setattr(generation, "_sample_token", lambda *args, **kwargs: 2)
    original = runtime.forward
    calls = 0

    def forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == (1 if stage == "prefill" else 2):
            assert not runtime.model.training
            assert snapshot_model(runtime.model).hook_count > before.hook_count
            raise RuntimeError("injected direction generation failure")
        return original(*args, **kwargs)

    if stage != "success":
        monkeypatch.setattr(runtime, "forward", forward)
        with pytest.raises(RuntimeError, match="injected direction generation failure"):
            definition.implementation(context, inputs, params, "direction")
        assert_model_unchanged(runtime.model, before)
        monkeypatch.setattr(runtime, "forward", original)
    first = definition.implementation(context, inputs, params, "direction")
    second = definition.implementation(context, inputs, params, "direction")
    assert {key: value.payload for key, value in first.items()} == {
        key: value.payload for key, value in second.items()
    }
    assert len(first["generations"].payload["rows"]) == 2
    if name == "generate_with_bounded_direction":
        rows = first["trace"].payload["rows"]
        for record in context.datasets["records"].records:
            selected = [row for row in rows if row["record_id"] == record["id"]]
            assert [row["forward_index"] for row in selected] == [0, 1, 2]
            assert [row["applied"] for row in selected] == [True, True, False]
    else:
        assert first["decisions"].payload["rows"]
    assert_model_unchanged(runtime.model, before)
    assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags
