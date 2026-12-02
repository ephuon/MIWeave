import ast
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from mi import cli
from mi.core import executor
from mi.core.execution import context, runner


@pytest.mark.parametrize(
    "name,owner", [("execute", runner), ("RunResult", runner), ("build_context", context)]
)
def test_c4_public_exports_are_unique_and_cli_uses_runner(name, owner):
    assert getattr(executor, name) is getattr(owner, name)
    assert getattr(executor, name).__module__ == owner.__name__
    assert executor.__all__ == ["RunResult", "build_context", "execute"]
    assert cli.execute is runner.execute
    tree = ast.parse(Path(executor.__file__).read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.FunctionDef | ast.ClassDef) for n in tree.body)


@pytest.mark.parametrize(
    "first",
    [
        "runner",
        "context",
        "references",
        "step",
        "persistence",
        "parallel.launch",
        "parallel.dispatch",
        "parallel.strategies",
        "parallel.merge",
    ],
)
def test_c4_fresh_import_orders_and_picklable_spawn_target(first):
    root = Path(__file__).resolve().parents[2]
    code = (
        f"import sys; sys.path.insert(0,{str(root / 'src')!r}); import importlib, pickle; "
        f"importlib.import_module('mi.core.execution.{first}'); "
        "from mi.core import executor; from mi.core.execution import runner, context; "
        "from mi.core.execution.parallel import launch, dispatch, strategies; "
        "assert executor.execute is runner.execute; "
        "assert executor.build_context is context.build_context; "
        "worker = launch._internal_parallel_worker; "
        "assert pickle.loads(pickle.dumps(worker)) is worker; "
        "assert dispatch._record_map is strategies._record_map; "
        "from mi.operators.registry import build_default_registry; "
        "from mi.operators.builtin import install_builtin_implementations; "
        "registry=build_default_registry(); install_builtin_implementations(registry); "
        "assert len(registry.names()) == 64"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_c4_legacy_result_pickle_resolves_to_canonical_result():
    assert pickle.loads(b"cmi.core.executor\nRunResult\n.") is runner.RunResult
    result = executor.RunResult("run", {}, Path("manifest.json"), 2)
    assert pickle.loads(pickle.dumps(result)) == result
