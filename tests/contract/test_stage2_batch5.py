import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from mi.operators import builtin, params
from mi.operators.registry import build_default_registry

BATCH = (
    (
        "build_contrastive_mean_direction",
        "directions",
        "expansion",
        "BuildContrastiveMeanDirectionParams",
    ),
    ("build_direction", "directions", "common", "BuildDirectionParams"),
    (
        "fit_contrastive_centroid_directions",
        "directions",
        "expansion",
        "FitContrastiveCentroidDirectionsParams",
    ),
    (
        "fit_contrastive_pca_direction",
        "directions",
        "expansion",
        "FitContrastivePCADirectionParams",
    ),
    ("fit_persona_directions", "directions", "expansion", "FitPersonaDirectionsParams"),
    ("score_centroid_contrast", "evaluation", "expansion", "ScoreCentroidContrastParams"),
    ("score_direction_projection", "evaluation", "expansion", "ScoreDirectionProjectionParams"),
)


@pytest.mark.parametrize("name,category,legacy,class_name", BATCH)
def test_batch5_registry_uses_unique_migrated_implementation_and_parameters(
    name,
    category,
    legacy,
    class_name,
) -> None:
    function_name = name.replace(".", "_")
    package = f"mi.operators.{category}.{function_name}"
    spec = importlib.import_module(f"{package}.spec")
    implementation = getattr(importlib.import_module(f"{package}.operator"), function_name)
    parameter_class = getattr(importlib.import_module(f"{package}.params"), class_name)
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
    assert parameter_class.__module__ == f"{package}.params"
    assert definition.implementation_version == spec.IMPLEMENTATION_VERSION


@pytest.mark.parametrize(
    "first",
    [
        "mi.operators.directions.build_direction.spec",
        "mi.operators.directions.fit_contrastive_pca_direction.params",
        "mi.operators.evaluation.score_centroid_contrast.operator",
    ],
)
def test_batch5_fresh_import_orders(first: str) -> None:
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
