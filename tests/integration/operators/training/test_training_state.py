import importlib

import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_context
from tests.fixtures.residual_writers import _direction
from tests.fixtures.training import _finetune_params, _reft_params, _training_data
from tests.fixtures.transformers_context import _tiny_gpt2_context


@pytest.mark.parametrize(
    "name", ["reft.train_intervention", "finetune_with_direction_intervention"]
)
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("stage", ["success", "backward", "optimizer", "publication"])
def test_training_preserves_base_state_after_success_failure_and_retry(
    tmp_path, monkeypatch, name, training, stage
):
    context = toy_context(tmp_path)
    is_reft = name == "reft.train_intervention"
    if not is_reft:
        context = _tiny_gpt2_context(context)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get(name)
    module = importlib.import_module(definition.implementation.__module__)
    inputs = {
        "data": _training_data(context, span_name="prompt_span" if is_reft else "target_span")
    }
    params = _reft_params() if is_reft else _finetune_params()
    if not is_reft:
        inputs["direction"] = _direction(context)
        inputs["validation_data"] = inputs["data"]
    model = context.model.model
    model.train(training)
    for index, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    before = snapshot_model(model)
    requires_grad = [parameter.requires_grad for parameter in model.parameters()]
    clones = []
    original_clone = module.clone_model

    def remember_clone(*args, **kwargs):
        clone = original_clone(*args, **kwargs)
        clones.append(clone)
        return clone

    with monkeypatch.context() as patch:
        patch.setattr(module, "clone_model", remember_clone)

        def fail(*args, **kwargs):
            raise RuntimeError("injected training failure")

        if stage == "backward":
            patch.setattr(torch.Tensor, "backward", fail)
        elif stage == "optimizer":
            patch.setattr(torch.optim.AdamW, "step", fail)
        elif stage == "publication":
            patch.setattr(module, "_derived_model_artifact", fail)
        if stage == "success":
            result = definition.implementation(context, inputs, params, "training")
            assert result["model"].payload.parent_fingerprint == context.model.fingerprint
        else:
            with pytest.raises(RuntimeError, match="injected training failure"):
                definition.implementation(context, inputs, params, "training")
    assert_model_unchanged(model, before)
    assert [parameter.requires_grad for parameter in model.parameters()] == requires_grad
    assert clones
    for clone in clones:
        assert getattr(clone, "reft_active_positions", None) is None
        assert all(
            not part._forward_hooks and not part._forward_pre_hooks for part in clone.modules()
        )
    result = definition.implementation(context, inputs, params, "retry")
    assert result["model"].payload.parent_fingerprint == context.model.fingerprint
    assert_model_unchanged(model, before)
    assert [parameter.requires_grad for parameter in model.parameters()] == requires_grad


@pytest.mark.parametrize("fails", [False, True])
def test_lora_module_seed_restores_cpu_rng_on_success_and_failure(fails):
    from mi.operators.training.finetune_with_direction_intervention.operator import (
        _isolated_module_seed,
    )

    before = torch.random.get_rng_state().clone()

    def run():
        with _isolated_module_seed(173):
            first = torch.rand(5)
            if fails:
                raise RuntimeError("injected seed failure")
            return first

    if fails:
        with pytest.raises(RuntimeError, match="injected seed failure"):
            run()
    else:
        assert torch.equal(run(), run())
    assert torch.equal(torch.random.get_rng_state(), before)
