from dataclasses import replace

import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_context
from tests.fixtures.transformers_context import _tiny_gpt2_context, _tiny_llama_context

CASES = [
    ("capture_activations", {"components": ["layer.output"], "layers": [0]}),
    ("capture_attention_maps", {"layers": [0], "quantity": "probabilities"}),
    ("capture_attention_maps", {"layers": [0], "quantity": "logits"}),
    (
        "compute_activation_frequency",
        {"component": "mlp.post_activation", "layers": [0], "group_by": "label"},
    ),
    ("compute_activation_second_moment", {"component": "mlp.post_activation", "layer": 0}),
    (
        "compute_cett_contributions",
        {"component": "mlp.post_activation", "layers": [0], "regions": []},
    ),
    ("project_vocabulary", {"layers": [0]}),
]


@pytest.mark.parametrize(
    "name,raw", CASES, ids=[f"{name}-{i}" for i, (name, _) in enumerate(CASES)]
)
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("failure", [False, True], ids=["success", "forward-error"])
def test_registered_capture_restores_hooks_weights_modes_and_gradient_contract(
    tmp_path, monkeypatch, name, raw, training, failure
) -> None:
    context = toy_context(tmp_path)
    factory = _tiny_llama_context if name == "capture_attention_maps" else _tiny_gpt2_context
    context = factory(context)
    runtime = context.model_runtime
    runtime.model.train(training)
    for index, parameter in enumerate(runtime.model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = {key: value.requires_grad for key, value in runtime.model.named_parameters()}
    before = snapshot_model(runtime.model)
    attention_mode = runtime.model.config._attn_implementation
    if name == "compute_activation_frequency":
        # The paper scope has always cleared gradients, including pre-existing ones.
        before = replace(before, gradients=dict.fromkeys(before.gradients))
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get(name)
    params = definition.params_model.model_validate(raw).model_dump(exclude_none=True)
    if failure:

        def fail(*args, **kwargs):
            assert runtime.model.training is False
            raise RuntimeError("injected capture failure")

        monkeypatch.setattr(runtime, "forward", fail)
        with pytest.raises(RuntimeError, match="injected capture failure"):
            definition.implementation(context, {"data": context.datasets["records"]}, params, name)
    else:
        result = definition.implementation(
            context, {"data": context.datasets["records"]}, params, name
        )
        assert result
    assert_model_unchanged(runtime.model, before)
    assert flags == {key: value.requires_grad for key, value in runtime.model.named_parameters()}
    assert runtime.model.config._attn_implementation == attention_mode
