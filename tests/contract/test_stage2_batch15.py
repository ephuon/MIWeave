import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from mi.operators import builtin, params
from mi.operators.registry import build_default_registry

BATCH = (
    (
        "grokking.measure_checkpoint_series",
        "evaluation",
        "expansion",
        "MeasureCheckpointSeriesParams",
    ),
)


@pytest.mark.parametrize("name,category,legacy,class_name", BATCH)
def test_batch15_registry_uses_unique_migrated_implementation_and_parameters(
    name,
    category,
    legacy,
    class_name,
) -> None:
    function_name = "measure_checkpoint_series"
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
        "mi.operators.evaluation.grokking.spec",
        "mi.operators.evaluation.grokking.params",
        "mi.operators.evaluation.grokking.operator",
    ],
)
def test_batch15_fresh_import_orders(first: str) -> None:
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


def test_batch15_all_registered_operators_and_parameters_have_unique_category_owners():
    import ast

    from mi.operators import expansion
    from mi.operators import registry as registry_module

    registry = build_default_registry()
    builtin.install_builtin_implementations(registry)
    assert len(registry.names()) == 64
    for name in registry.names():
        definition = registry.get(name)
        owner = definition.implementation.__module__
        assert owner.startswith("mi.operators.") and owner.endswith(".operator")
        assert len(owner.split(".")) == 5
        spec = importlib.import_module(owner.removesuffix("operator") + "spec")
        assert definition.implementation is spec.IMPLEMENTATION
        assert definition.implementation_version == spec.IMPLEMENTATION_VERSION
        assert (
            definition.params_model
            is spec.build_definition().params_model
            is params.PARAM_MODELS[name]
        )
        assert (
            definition.params_model.__module__ == owner.removesuffix("operator") + "params"
            or definition.params_model is params.EmptyParams
        )
    assert not hasattr(registry_module, "_expansion_definitions")
    assert not hasattr(registry_module, "_PARALLEL_STRATEGIES")
    for module in [expansion, params]:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        assert not any(isinstance(node, ast.FunctionDef | ast.ClassDef) for node in tree.body)
    assert not hasattr(expansion, "_single_record_data")
