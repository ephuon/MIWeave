import ast
import importlib
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from mi import cli
from mi.core import validation
from mi.core.errors import ValidationIssue, ValidationPhase
from mi.core.execution import context, runner
from mi.core.validation import lifecycle


@pytest.mark.parametrize(
    "name,owner",
    [
        ("load_config", "parsing"),
        ("static_validate", "static"),
        ("capability_validate", "capability"),
        ("dataset_validate", "dataset"),
        ("runtime_validate", "runtime"),
        ("output_validate", "output"),
        ("PreflightResult", "types"),
        ("preflight", "lifecycle"),
        ("validate_through", "lifecycle"),
    ],
)
def test_c3_public_exports_and_consumers_bind_to_the_same_definitions(name, owner):
    module = importlib.import_module(f"mi.core.validation.{owner}")
    value = getattr(validation, name)
    assert value is getattr(module, name)
    assert value.__module__ == module.__name__
    assert name in validation.__all__
    for consumer in [cli, context, runner, lifecycle]:
        if hasattr(consumer, name):
            assert getattr(consumer, name) is value
    assert not Path(validation.__file__).parent.with_suffix(".py").exists()
    assert not any(
        isinstance(node, ast.FunctionDef | ast.ClassDef)
        for node in ast.parse(Path(validation.__file__).read_text(encoding="utf-8")).body
    )


@pytest.mark.parametrize(
    "first",
    [
        "parsing",
        "static",
        "capability",
        "dataset",
        "runtime",
        "output",
        "types",
        "lifecycle",
    ],
)
def test_c3_fresh_import_orders(first):
    root = Path(__file__).resolve().parents[2]
    code = (
        f"import sys; sys.path.insert(0, {str(root / 'src')!r}); import importlib; "
        f"importlib.import_module('mi.core.validation.{first}'); "
        "from mi.core import validation; from mi.core.execution import context, runner; "
        "from mi import cli; "
        "from mi.core.validation import lifecycle, parsing, static, types; "
        "assert runner.preflight is validation.preflight is lifecycle.preflight; "
        "assert context.PreflightResult is validation.PreflightResult is types.PreflightResult; "
        "assert cli.load_config is validation.load_config is parsing.load_config; "
        "assert cli.static_validate is validation.static_validate is static.static_validate; "
        "from mi.core.paths import resolve_config_paths; "
        "assert lifecycle.resolve_config_paths is resolve_config_paths; "
        "from mi.operators.registry import build_default_registry; "
        "from mi.operators.builtin import install_builtin_implementations; "
        "registry = build_default_registry(); install_builtin_implementations(registry); "
        "assert len(registry.names()) == 64"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_c3_old_preflight_result_pickle_resolves_public_entry_point():
    # GLOBAL from an existing pickle uses the old module path.
    assert pickle.loads(b"cmi.core.validation\nPreflightResult\n.") is validation.PreflightResult
    issue = ValidationIssue("MI-TEST-001", ValidationPhase.DATASET, "sentinel")
    result = validation.PreflightResult([issue], resolved={"sentinel": 1}, datasets={"data": []})
    restored = pickle.loads(pickle.dumps(result))
    assert restored == result
    assert type(restored) is validation.PreflightResult
