import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from mi.operators import builtin, params
from mi.operators.registry import build_default_registry

BATCH = (
    (
        "finetune_with_direction_intervention",
        "training",
        "expansion",
        "FinetuneWithDirectionInterventionParams",
    ),
    ("reft.train_intervention", "training", "expansion", "ReFTTrainInterventionParams"),
)


@pytest.mark.parametrize("name,category,legacy,class_name", BATCH)
def test_batch14_registry_uses_unique_migrated_implementation_and_parameters(
    name,
    category,
    legacy,
    class_name,
) -> None:
    function_name = name.replace(".", "_")
    package = f"mi.operators.{category}.{name.split('.')[0] if '.' in name else function_name}"
    spec = importlib.import_module(f"{package}.spec")
    implementation = getattr(importlib.import_module(f"{package}.operator"), function_name)
    parameter_module = (
        "mi.operators.shared.params" if class_name == "EmptyParams" else f"{package}.params"
    )
    parameter_class = getattr(importlib.import_module(parameter_module), class_name)
    registry = build_default_registry()
    definition = registry.get(name)
    assert definition is not None
    assert definition == spec.build_definition()
    assert definition.implementation is None
    assert not definition.implementation_available
    assert definition.implementation_version == "schema-v1"
    builtin.install_builtin_implementations(registry)
    assert definition.implementation is implementation
    assert builtin.IMPLEMENTATIONS[name] is spec.IMPLEMENTATION is implementation
    assert (
        getattr(importlib.import_module(f"mi.operators.{legacy}"), function_name) is implementation
    )
    assert implementation.__module__ == f"{package}.operator"
    assert definition.params_model is params.PARAM_MODELS[name] is parameter_class
    assert getattr(params, class_name) is parameter_class
    assert parameter_class.__module__ == parameter_module
    assert definition.implementation_version == spec.IMPLEMENTATION_VERSION


@pytest.mark.parametrize(
    "first",
    [
        "mi.operators.training.reft.spec",
        "mi.operators.training.finetune_with_direction_intervention.spec",
        "mi.operators.training.finetune_with_direction_intervention.operator",
    ],
)
def test_batch14_fresh_import_orders(first: str) -> None:
    root = Path(__file__).resolve().parents[2]
    code = (
        f"import sys; sys.path.insert(0, {str(root / 'src')!r}); import importlib; "
        f"importlib.import_module({first!r}); "
        "from mi.operators.registry import build_default_registry; "
        "from mi.operators.builtin import install_builtin_implementations; "
        "registry = build_default_registry(); install_builtin_implementations(registry); "
        "assert len(registry.names()) == 64; "
        "assert all(registry.get(name).implementation_available for name in registry.names())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_batch14_nested_parameters_and_existing_shared_model_helpers_are_unique():
    from mi.operators import expansion
    from mi.operators.shared import derived_models
    from mi.operators.training.finetune_with_direction_intervention import operator as finetune
    from mi.operators.training.finetune_with_direction_intervention import params as fp
    from mi.operators.training.reft import operator as reft
    from mi.operators.training.reft import params as rp

    assert params.ReFTPositionsParams is rp.ReFTPositionsParams
    assert params.DirectionAdapterParams is fp.DirectionAdapterParams
    assert reft._model is finetune._model is derived_models._model
    assert (
        reft._derived_model_artifact
        is finetune._derived_model_artifact
        is derived_models._derived_model_artifact
    )
    assert not hasattr(expansion, "_isolated_module_seed")
