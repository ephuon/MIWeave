import pytest
import torch

from mi.core.executor import build_context
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import assert_model_unchanged, snapshot_model
from tests.fixtures.cross_model import _config


@pytest.mark.parametrize("name", ["select_activation_change_units", "generate_with_unit_patch"])
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize(
    "failure", [None, "target", "guide"], ids=["success", "target-error", "guide-error"]
)
def test_registered_cross_model_operations_restore_both_models(
    tmp_path, monkeypatch, name, training, failure
):
    config = _config(tmp_path)
    config.environment.model.backend = "transformers"
    config.environment.model.source = "builtin://tiny-llama"
    config.environment.models["dpo"].backend = "transformers"
    config.environment.models["dpo"].source = "builtin://tiny-llama"
    config.environment.tokenizer.source = "builtin://tiny-llama"
    config.environment.tokenizer.revision = "builtin-v1"
    context = build_context(config, tmp_path / "cleanup.yaml")
    target, guide = context.model_runtime, context.model_runtimes["dpo"]
    registry = build_default_registry()
    install_builtin_implementations(registry)
    selector = registry.get("select_activation_change_units")
    select_inputs = {
        "data": context.datasets["prompts"],
        "reference_model": target.handle,
        "model": guide.handle,
    }
    select_params = selector.params_model.model_validate(
        {"token_scope": "prompt_last", "selection": {"mode": "top_k", "k": 2}}
    ).model_dump(exclude_none=True)
    selection = selector.implementation(context, select_inputs, select_params, "select")[
        "selection"
    ]
    definition = registry.get(name)
    inputs, params = select_inputs, select_params
    if name == "generate_with_unit_patch":
        inputs = {
            "data": context.datasets["prompts"],
            "selection": selection,
            "guide_model": guide.handle,
        }
        params = definition.params_model.model_validate(
            {"max_new_tokens": 2, "stop_on_eos": False}
        ).model_dump()
    snapshots, flags = [], []
    for runtime in [target, guide]:
        runtime.model.train(training)
        for index, parameter in enumerate(runtime.model.parameters()):
            parameter.requires_grad_(index % 2 == 0)
            parameter.grad = torch.ones_like(parameter)
        snapshots.append(snapshot_model(runtime.model))
        flags.append([parameter.requires_grad for parameter in runtime.model.parameters()])
    if failure:
        failed = target if failure == "target" else guide

        def fail(*args, **kwargs):
            assert not target.model.training and not guide.model.training
            assert (
                snapshot_model(failed.model).hook_count
                > snapshots[0 if failure == "target" else 1].hook_count
            )
            raise RuntimeError("injected cross-model failure")

        monkeypatch.setattr(failed, "forward", fail)
        with pytest.raises(RuntimeError, match="injected cross-model failure"):
            definition.implementation(context, inputs, params, name)
    else:
        outputs = definition.implementation(context, inputs, params, name)
        assert outputs
    for index, runtime in enumerate([target, guide]):
        assert_model_unchanged(runtime.model, snapshots[index])
        assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags[index]
