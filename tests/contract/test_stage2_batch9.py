import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from mi.operators import builtin, params
from mi.operators.registry import build_default_registry

BATCH = (
    ("select_contrastive_direction", "directions", "expansion", "SelectContrastiveDirectionParams"),
    (
        "generate_with_bounded_direction",
        "generation",
        "expansion",
        "GenerateWithBoundedDirectionParams",
    ),
    (
        "generate_with_conditional_direction",
        "generation",
        "expansion",
        "GenerateWithConditionalDirectionParams",
    ),
    ("direction_project_out", "intervention", "expansion", "DirectionProjectOutParams"),
    ("orthogonalize_residual_writers", "intervention", "expansion", "EmptyParams"),
)


@pytest.mark.parametrize("name,category,legacy,class_name", BATCH)
def test_batch9_registry_uses_unique_migrated_implementation_and_parameters(
    name,
    category,
    legacy,
    class_name,
) -> None:
    function_name = name.replace(".", "_")
    package = f"mi.operators.{category}.{function_name}"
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
        "mi.operators.directions.select_contrastive_direction.spec",
        "mi.operators.generation.generate_with_bounded_direction.spec",
        "mi.operators.generation.generate_with_conditional_direction.spec",
    ],
)
def test_batch9_fresh_import_orders(first: str) -> None:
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


def test_batch9_shared_bases_and_model_publication_are_unique():
    from mi.operators.generation.generate_with_bounded_direction.params import (
        GenerateWithBoundedDirectionParams,
    )
    from mi.operators.generation.generate_with_unit_intervention.params import (
        UnitInterventionGenerationParams,
    )
    from mi.operators.intervention.ablate_attention_projection_heads import operator as peer
    from mi.operators.intervention.orthogonalize_residual_writers import operator, spec
    from mi.operators.shared import derived_models
    from mi.operators.shared.params import EmptyParams

    assert GenerateWithBoundedDirectionParams.__bases__ == (UnitInterventionGenerationParams,)
    assert spec.build_definition().params_model is EmptyParams
    assert not Path(operator.__file__).with_name("params.py").exists()
    assert (
        operator._derived_model_artifact
        is peer._derived_model_artifact
        is derived_models._derived_model_artifact
    )
    assert operator._model is peer._model is derived_models._model
