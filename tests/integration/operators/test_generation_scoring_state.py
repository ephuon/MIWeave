from dataclasses import replace

import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import assert_model_unchanged, dataset, snapshot_model, toy_context
from tests.fixtures.generation import _unit_plan
from tests.fixtures.masked_layout import _context, _dataset, _runtime
from tests.fixtures.transformers_context import _tiny_gpt2_context


@pytest.mark.parametrize(
    "name",
    [
        "generate_text",
        "generate_with_unit_intervention",
        "score_model",
        "score_continuations",
        "score_targets",
    ],
)
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("failure", [False, True], ids=["success", "forward-error"])
def test_registered_generation_and_scoring_cleanup(tmp_path, monkeypatch, name, training, failure):
    if name == "score_targets":
        runtime = _runtime()
        data, _, _ = _dataset(runtime)
        context = _context(tmp_path, runtime, data)
        raw = {"metrics": ["probability", "log_probability"]}
    else:
        context = _tiny_gpt2_context(toy_context(tmp_path))
        runtime = context.model_runtime
        data = dataset(context, [{"id": "a", "input": "abc", "candidates": ["d", "e"]}])
        raw = {"strategy": "greedy", "max_new_tokens": 2} if name.startswith("generate") else {}
    inputs = {"data": data}
    if name != "score_continuations":
        planlist = _unit_plan(
            context, schedule="forward" if name.startswith("score") else "all_generation_steps"
        )
        if name == "score_targets":
            plan = planlist.payload["items"][0]["plan"]
            plan["target"] = {"component": "mlp.post_activation", "layers": {"0": [0]}}
            plan["tokens"] = "prediction"
        inputs["planlist"] = planlist
    model = runtime.model
    model.train(training)
    for index, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [parameter.requires_grad for parameter in model.parameters()]
    before = snapshot_model(model)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get(name)
    params = definition.params_model.model_validate(raw).model_dump(exclude_none=True)
    if failure:

        def fail(*args, **kwargs):
            assert not model.training
            if name != "score_continuations":
                assert snapshot_model(model).hook_count > before.hook_count
            raise RuntimeError("injected generation/scoring failure")

        monkeypatch.setattr(runtime, "forward", fail)
        with pytest.raises(RuntimeError, match="injected generation/scoring failure"):
            definition.implementation(context, inputs, params, name)
    else:
        outputs = definition.implementation(context, inputs, params, name)
        assert outputs
        assert all(value.payload["rows"] for value in outputs.values())
    expected = before
    if name == "score_targets":
        # The existing paper scope deliberately clears even preexisting gradients.
        expected = replace(before, gradients={key: None for key in before.gradients})
    assert_model_unchanged(model, expected)
    assert [parameter.requires_grad for parameter in model.parameters()] == flags
