import importlib
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from mi.core import artifacts
from mi.core.artifacts import provenance, store, types
from mi.core.execution import context as execution_context
from mi.core.execution import runner, step
from mi.runtime import context


@pytest.mark.parametrize(
    "name,owner",
    [
        ("Artifact", types),
        ("ArtifactProvenance", types),
        ("stable_digest", types),
        ("merge_provenance", provenance),
        ("LocalArtifactStore", store),
    ],
)
def test_c1_public_exports_use_unique_definitions(name, owner):
    exported = getattr(artifacts, name)
    assert exported is getattr(owner, name)
    assert exported.__module__ == owner.__name__
    consumers = {
        "Artifact": [runner, step],
        "ArtifactProvenance": [step],
        "stable_digest": [runner],
        "merge_provenance": [step],
        "LocalArtifactStore": [execution_context],
    }
    for consumer in consumers[name]:
        assert getattr(consumer, name) is exported
    if name == "LocalArtifactStore":
        assert context.LocalArtifactStore is exported
    assert not Path(artifacts.__file__).parent.with_suffix(".py").is_file()


@pytest.mark.parametrize(
    "first",
    [
        "mi.core.artifacts.types",
        "mi.core.artifacts.provenance",
        "mi.core.artifacts.store",
        "mi.core.artifacts",
        "mi.core.executor",
    ],
)
def test_c1_fresh_import_orders(first):
    root = Path(__file__).resolve().parents[2]
    code = (
        f"import sys; sys.path.insert(0, {str(root / 'src')!r}); import importlib; "
        f"importlib.import_module({first!r}); "
        "from mi.core import artifacts; from mi.core.execution import runner; "
        "from mi.core.artifacts import types, store, provenance; "
        "assert artifacts.Artifact is types.Artifact is runner.Artifact; "
        "assert artifacts.LocalArtifactStore is store.LocalArtifactStore; "
        "assert artifacts.merge_provenance is provenance.merge_provenance; "
        "from mi.operators.registry import build_default_registry; "
        "from mi.operators.builtin import install_builtin_implementations; "
        "registry = build_default_registry(); install_builtin_implementations(registry); "
        "assert len(registry.names()) == 64"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_c1_legacy_pickle_global_names_still_resolve():
    # Protocol zero GLOBAL instructions resolve the pre-migration public names.
    for name in ("Artifact", "ArtifactProvenance", "LocalArtifactStore"):
        assert pickle.loads(f"cmi.core.artifacts\n{name}\n.".encode()) is getattr(artifacts, name)
    assert importlib.import_module("mi.core.artifacts.store").Artifact is artifacts.Artifact
