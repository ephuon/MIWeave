from __future__ import annotations

from pathlib import Path

import pytest

from mi.core.errors import MIError
from mi.core.executor import build_context, execute
from mi.operators.generation.generate_with_unit_patch.operator import generate_with_unit_patch
from mi.operators.selection.select_activation_change_units.operator import (
    select_activation_change_units,
)
from tests.fixtures.cross_model import _config as _config


def _hook_count(runtime) -> int:
    return sum(
        len(module._forward_hooks) + len(module._forward_pre_hooks)
        for module in runtime.model.modules()
    )


def test_live_patch_rejects_reversed_model_roles(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.steps[1].inputs["guide_model"] = "$env.model"
    config.steps[1].inputs["model"] = "$env.models.dpo"
    with pytest.raises(MIError, match="guide model must be the comparison model"):
        execute(config, config_path=tmp_path / "bad-roles.yaml")


def test_live_patch_failure_restores_states_and_removes_hooks(tmp_path: Path, monkeypatch) -> None:
    config = _config(tmp_path)
    context = build_context(config, tmp_path / "cleanup.yaml")
    target = context.model_runtime
    assert target is not None
    guide = context.model_runtimes["dpo"]
    data = context.datasets["prompts"]
    selection = select_activation_change_units(
        context,
        {
            "data": data,
            "reference_model": target.handle,
            "model": guide.handle,
        },
        {
            "component": "mlp.post_activation",
            "layers": "all",
            "token_scope": "prompt_last",
            "selection": {"mode": "top_k", "k": 2},
        },
        "select",
    )["selection"]
    target.model.train()
    guide.model.train()
    before = (_hook_count(target), _hook_count(guide))

    def fail_forward(*_args, **_kwargs):
        raise RuntimeError("injected target failure")

    monkeypatch.setattr(target, "forward", fail_forward)
    with pytest.raises(RuntimeError, match="injected target failure"):
        generate_with_unit_patch(
            context,
            {
                "data": data,
                "selection": selection,
                "guide_model": guide.handle,
                "model": target.handle,
            },
            {
                "component": "mlp.post_activation",
                "source": "live_guide_model",
                "schedule": "prefill_and_decode",
                "strategy": "greedy",
                "max_new_tokens": 1,
                "stop_on_eos": False,
            },
            "patch",
        )
    assert (_hook_count(target), _hook_count(guide)) == before
    assert target.model.training is True
    assert guide.model.training is True
