import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from mi.core.execution import context as execution_context
from mi.core.validation import capability, runtime
from mi.runtime import loading


@pytest.mark.parametrize(
    "name,owner",
    [
        ("load_model_runtime", "api"),
        ("environment_for_model", "api"),
        ("load_environment_model_runtimes", "api"),
        ("resolve_device", "devices"),
        ("resolve_dtype", "devices"),
        ("is_torch_npu_available", "devices"),
        ("RuntimeModelMetadata", "metadata"),
        ("inspect_model_environment", "metadata"),
    ],
)
def test_c2_public_exports_and_consumers_bind_to_the_same_definitions(name, owner):
    module = importlib.import_module(f"mi.runtime.loading.{owner}")
    value = getattr(loading, name)
    assert value is getattr(module, name)
    if name != "is_torch_npu_available":
        assert value.__module__ == module.__name__
    for consumer in [execution_context, capability, runtime]:
        if hasattr(consumer, name):
            assert getattr(consumer, name) is value
    assert not Path(loading.__file__).parent.with_suffix(".py").exists()
    assert not any(
        isinstance(node, ast.FunctionDef | ast.ClassDef)
        for node in ast.parse(Path(loading.__file__).read_text(encoding="utf-8")).body
    )


@pytest.mark.parametrize(
    "first",
    [
        "api",
        "devices",
        "metadata",
        "tiny",
        "transformers",
        "transformer_lens",
        "tokenizers",
        "numeric_compatibility",
    ],
)
def test_c2_fresh_import_orders(first):
    root = Path(__file__).resolve().parents[2]
    code = (
        f"import sys; sys.path.insert(0, {str(root / 'src')!r}); import importlib; "
        f"importlib.import_module('mi.runtime.loading.{first}'); "
        "from mi.runtime.loading import api, devices, metadata, load_model_runtime; "
        "from mi.core.execution import context as execution_context; "
        "from mi.core.validation import capability, runtime; "
        "assert load_model_runtime is api.load_model_runtime "
        "is execution_context.load_model_runtime; "
        "assert capability.inspect_model_environment is metadata.inspect_model_environment; "
        "assert runtime.load_model_runtime is load_model_runtime; "
        "assert api.resolve_device is devices.resolve_device; "
        "from mi.operators.registry import build_default_registry; "
        "from mi.operators.builtin import install_builtin_implementations; "
        "registry = build_default_registry(); install_builtin_implementations(registry); "
        "assert len(registry.names()) == 64"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("available", [None, False, True])
def test_c2_legacy_transformers_npu_detection_fallback(available):
    root = Path(__file__).resolve().parents[2]
    code = f"""
import sys, builtins
sys.path.insert(0, {str(root / "src")!r})
from types import SimpleNamespace
import torch
import transformers.utils
if hasattr(transformers.utils, "is_torch_npu_available"):
    del transformers.utils.is_torch_npu_available
original = builtins.__import__
def controlled_import(name, *args, **kwargs):
    if name == "torch_npu":
        if {available!r} is None:
            raise ImportError("test unavailable")
        return SimpleNamespace()
    return original(name, *args, **kwargs)
builtins.__import__ = controlled_import
torch.npu = SimpleNamespace(is_available=lambda: {available!r})
from mi.runtime.loading.devices import is_torch_npu_available
assert is_torch_npu_available() is {bool(available)!r}
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
