"""Final compatibility facade ownership and import boundaries."""

import ast
import importlib
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from mi.operators import builtin
from mi.operators.shared import legacy_toy

ROOT = Path(__file__).resolve().parents[2]
LEGACY_NAMES = (
    "capture_activations",
    "train_probe",
    "compute_v_information",
    "build_direction",
    "define_intervention",
    "generate_text",
    "score_model",
    "evaluate_generations",
    "compute_activation_second_moment",
    "rome_compute_update",
    "evaluate_generation_quality",
    "apply_weight_updates",
    "score_continuations",
)
FACADES = ("common", "paper", "expansion", "safety", "params", "builtin")


@pytest.mark.parametrize("name", LEGACY_NAMES)
def test_legacy_public_entry_and_old_pickle_resolve_same_unregistered_function(name):
    function = getattr(legacy_toy, name)
    assert getattr(builtin, name) is function
    assert function not in builtin.IMPLEMENTATIONS.values()
    assert function.__module__ == "mi.operators.shared.legacy_toy"
    assert pickle.loads(f"cmi.operators.builtin\n{name}\n.".encode()) is function


@pytest.mark.parametrize("name", FACADES)
def test_compatibility_facades_have_no_private_forwarders_or_duplicate_definitions(name):
    module = importlib.import_module(f"mi.operators.{name}")
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    definitions = [n.name for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)]
    assert definitions == (["install_builtin_implementations"] if name == "builtin" else [])
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            assert all(not (alias.asname or alias.name).startswith("_") for alias in node.names)


def test_implementation_modules_do_not_import_compatibility_facades():
    operators = ROOT / "src/mi/operators"
    for path in operators.rglob("*.py"):
        if path.parent == operators:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in {f"mi.operators.{name}" for name in FACADES}, path
                if node.module == "mi.operators":
                    assert not {a.name for a in node.names}.intersection(FACADES), path
            elif isinstance(node, ast.Import):
                assert not {a.name for a in node.names}.intersection(
                    f"mi.operators.{name}" for name in FACADES
                ), path


@pytest.mark.parametrize(
    "first",
    [
        "mi.operators.shared.legacy_toy",
        "mi.operators.circuits.acdc.toy",
        "mi.operators.builtin",
        "mi.operators.common",
        "mi.operators.paper",
        "mi.operators.expansion",
    ],
)
def test_compatibility_cleanup_fresh_import_orders(first):
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); import importlib; "
        f"importlib.import_module({first!r}); "
        "from mi.operators import builtin; "
        "from mi.operators.registry import build_default_registry; "
        "from mi.operators.shared import legacy_toy; "
        "from mi.operators.circuits.acdc import operator, toy; "
        "r = build_default_registry(); builtin.install_builtin_implementations(r); "
        "assert len(r.names()) == 64; "
        "assert all(r.get(n).implementation_available for n in r.names()); "
        "assert builtin.acdc_discover_circuit is toy.acdc_discover_circuit; "
        "assert builtin.IMPLEMENTATIONS['acdc.discover_circuit'] "
        "is operator.acdc_discover_circuit; "
        "assert builtin.train_probe is legacy_toy.train_probe; "
        "assert builtin.IMPLEMENTATIONS['train_probe'] is not legacy_toy.train_probe"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
