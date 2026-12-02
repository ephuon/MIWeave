import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from mi.operators import builtin, params
from mi.operators.registry import build_default_registry

BATCH = (
    ("activation_sharpness_decode", "generation", "expansion", "ActivationSharpnessDecodeParams"),
    ("dola.decode", "generation", "paper", "DolaDecodeParams"),
    ("style_neurons.steer_decode", "generation", "paper", "StyleNeuronDecodeParams"),
)


@pytest.mark.parametrize("name,category,legacy,class_name", BATCH)
def test_batch11_registry_uses_unique_migrated_implementation_and_parameters(
    name,
    category,
    legacy,
    class_name,
) -> None:
    function_name = name.replace(".", "_")
    package = f"mi.operators.{category}.{'dola' if name == 'dola.decode' else function_name}"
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
        "mi.operators.generation.activation_sharpness_decode.spec",
        "mi.operators.generation.dola.spec",
        "mi.operators.generation.style_neurons_steer_decode.spec",
    ],
)
def test_batch11_fresh_import_orders(first: str) -> None:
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


def test_batch11_shared_helpers_and_nested_parameters_are_unique():
    from mi.operators import paper
    from mi.operators.generation.activation_sharpness_decode import params as ap
    from mi.operators.generation.dola import operator as dola
    from mi.operators.generation.dola import params as dp
    from mi.operators.generation.style_neurons_steer_decode import operator as style
    from mi.operators.shared import generation

    for name in ["_early_forward", "_dola_score_details", "_sample_contrast"]:
        assert getattr(dola, name) is getattr(style, name) is getattr(generation, name)
        assert not hasattr(paper, name)
    assert ap.DolaGenerationParams is dp.DolaGenerationParams is params.DolaGenerationParams
    assert ap.DolaScoringParams is dp.DolaScoringParams is params.DolaScoringParams
