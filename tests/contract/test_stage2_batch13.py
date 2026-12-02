import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from mi.operators import builtin, params
from mi.operators.registry import build_default_registry

BATCH = (
    ("acdc.discover_circuit", "circuits", "paper", "ACDCDiscoverCircuitParams"),
    ("eap.discover_circuit", "circuits", "expansion", "EAPDiscoverCircuitParams"),
)


@pytest.mark.parametrize("name,category,legacy,class_name", BATCH)
def test_batch13_registry_uses_unique_migrated_implementation_and_parameters(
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
        "mi.operators.circuits.acdc.spec",
        "mi.operators.circuits.eap.spec",
        "mi.operators.circuits.acdc.toy",
    ],
)
def test_batch13_fresh_import_orders(first: str) -> None:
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


def test_batch13_acdc_toy_and_registered_implementations_are_distinct():
    from mi.operators import paper
    from mi.operators.circuits.acdc import operator, toy
    from mi.operators.circuits.acdc import params as ap
    from mi.operators.shared import legacy_toy

    assert builtin.acdc_discover_circuit is toy.acdc_discover_circuit
    assert paper.acdc_discover_circuit is operator.acdc_discover_circuit
    assert builtin.IMPLEMENTATIONS["acdc.discover_circuit"] is operator.acdc_discover_circuit
    assert operator.acdc_discover_circuit is not toy.acdc_discover_circuit
    assert params.ACDCGraphParams is ap.ACDCGraphParams
    assert params.ACDCParentOrderParams is ap.ACDCParentOrderParams
    for name in ["_model", "_dataset", "_artifact"]:
        assert (
            builtin.acdc_discover_circuit.__globals__[name]
            is getattr(toy, name)
            is getattr(legacy_toy, name)
        )
