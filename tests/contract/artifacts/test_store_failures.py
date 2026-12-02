import importlib
import json
from pathlib import Path

import pytest

from mi.core.artifacts import Artifact, LocalArtifactStore


def _save(root):
    store = LocalArtifactStore(root)
    artifacts = {
        "first": Artifact("Report", {"text": "中文"}),
        "second": Artifact("Selection", {"units": [1, 2]}),
    }
    store.save_step("key", artifacts, implementation_version="v1")
    return store, artifacts


def test_store_roundtrip_manifest_versions_and_existing_entry_are_preserved(tmp_path):
    store, artifacts = _save(tmp_path)
    assert store.load_step("key", implementation_version="v1") == artifacts
    assert store.load_step("key", implementation_version="v2") is None
    assert store.load_step("absent", implementation_version="v1") is None
    before = {p.name: p.read_bytes() for p in (tmp_path / "key").iterdir()}
    manifest = json.loads(before["step-manifest.json"])
    assert manifest == {
        "schema_version": "mi.step-cache/v1",
        "step_key": "key",
        "implementation_version": "v1",
        "artifacts": {
            port: {"artifact_type": a.artifact_type, "fingerprint": a.fingerprint}
            for port, a in artifacts.items()
        },
    }
    assert "中文" in before["first.json"].decode("utf-8")
    store.save_step("key", {"other": Artifact("Report", {})}, implementation_version="v2")
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "key").iterdir()}
    assert not list(tmp_path.glob(".tmp-*"))


@pytest.mark.parametrize(
    "damage",
    [
        "schema",
        "key",
        "version",
        "empty",
        "non_mapping",
        "identity_type",
        "identity_fingerprint",
        "identity_artifact_type",
        "manifest_json",
        "artifact_json",
        "missing_artifact",
        "extra_artifact",
        "artifact_field",
        "artifact_schema",
        "read_error",
    ],
)
def test_invalid_cache_is_a_miss(tmp_path, monkeypatch, damage):
    store, _ = _save(tmp_path)
    directory = tmp_path / "key"
    marker = directory / "step-manifest.json"
    manifest = json.loads(marker.read_text(encoding="utf-8"))
    if damage in {"schema", "key", "version"}:
        field = {"schema": "schema_version", "key": "step_key", "version": "implementation_version"}
        manifest[field[damage]] = "different"
    elif damage == "empty":
        manifest["artifacts"] = {}
    elif damage == "non_mapping":
        manifest["artifacts"] = []
    elif damage == "identity_type":
        manifest["artifacts"]["first"] = "invalid"
    elif damage.startswith("identity_"):
        manifest["artifacts"]["first"][damage.removeprefix("identity_")] = "invalid"
    marker.write_text(json.dumps(manifest), encoding="utf-8")
    artifact_path = directory / "first.json"
    if damage == "manifest_json":
        marker.write_text("{", encoding="utf-8")
    elif damage == "artifact_json":
        artifact_path.write_text("{", encoding="utf-8")
    elif damage == "missing_artifact":
        artifact_path.unlink()
    elif damage == "extra_artifact":
        (directory / "extra.json").write_text("{}", encoding="utf-8")
    elif damage in {"artifact_field", "artifact_schema"}:
        value = json.loads(artifact_path.read_text(encoding="utf-8"))
        value["unknown" if damage == "artifact_field" else "schema_version"] = "invalid"
        artifact_path.write_text(json.dumps(value), encoding="utf-8")
    elif damage == "read_error":

        def fail(*args, **kwargs):
            raise OSError("read failure")

        monkeypatch.setattr(Path, "read_text", fail)
    assert store.load_step("key", implementation_version="v1") is None


@pytest.mark.parametrize("kind", ["empty", "runtime_only", "mixed"])
def test_noncacheable_step_never_creates_cache_directory(tmp_path, kind):
    root = tmp_path / "cache"
    artifacts = {} if kind == "empty" else {"runtime": Artifact("Model", {}, cacheable=False)}
    if kind == "mixed":
        artifacts["report"] = Artifact("Report", {})
    LocalArtifactStore(root).save_step("key", artifacts, implementation_version="v1")
    assert not root.exists()


@pytest.mark.parametrize(
    "failure", ["integrity", "serialization", "artifact_write", "manifest_write"]
)
def test_failed_save_cleans_temporary_directory_and_allows_retry(tmp_path, monkeypatch, failure):
    store = LocalArtifactStore(tmp_path)
    artifacts = {"first": Artifact("Report", {}), "second": Artifact("Report", {})}
    if failure == "integrity":
        artifacts["second"].payload["changed"] = True
    elif failure == "serialization":
        artifacts["second"] = Artifact("Report", {"path": Path("not-json")})
    original = Path.write_text
    with monkeypatch.context() as patch:
        if failure.endswith("write"):

            def fail(path, *args, **kwargs):
                target = "second.json" if failure == "artifact_write" else "step-manifest.json"
                if path.name == target:
                    raise OSError("write failure")
                return original(path, *args, **kwargs)

            patch.setattr(Path, "write_text", fail)
        with pytest.raises((ValueError, TypeError, OSError)):
            store.save_step("key", artifacts, implementation_version="v1")
    assert list(tmp_path.iterdir()) == []
    store, artifacts = _save(tmp_path)
    assert store.load_step("key", implementation_version="v1") == artifacts


@pytest.mark.parametrize("outcome", ["success", "retry", "exhausted", "winner", "exists", "error"])
def test_atomic_publication_retries_races_and_cleanup(tmp_path, monkeypatch, outcome):
    module = importlib.import_module(LocalArtifactStore.__module__)
    rename = module.os.rename
    calls, sleeps = [], []
    store = LocalArtifactStore(tmp_path)
    artifact = Artifact("Report", {"ok": True})

    def publish(source, destination):
        calls.append((source, destination))
        assert source.parent == destination.parent == tmp_path
        assert source.name.startswith(".tmp-")
        assert {p.name for p in source.iterdir()} == {"value.json", "step-manifest.json"}
        assert not destination.exists()
        assert store.load_step("key", implementation_version="v1") is None
        if outcome == "winner":
            # A concurrent publisher wins after this writer's initial existence check.
            rename(source, destination)
            raise PermissionError("concurrent winner")
        if outcome == "exists":
            rename(source, destination)
            raise FileExistsError("concurrent winner")
        if outcome == "exhausted" or (outcome == "retry" and len(calls) < 3):
            raise PermissionError("sharing violation")
        if outcome == "error":
            raise OSError("rename failure")
        rename(source, destination)

    monkeypatch.setattr(module.os, "rename", publish)
    monkeypatch.setattr(module.time, "sleep", sleeps.append)
    if outcome in {"exhausted", "error"}:
        with pytest.raises(OSError):
            store.save_step("key", {"value": artifact}, implementation_version="v1")
        assert not (tmp_path / "key").exists()
    else:
        store.save_step("key", {"value": artifact}, implementation_version="v1")
        assert store.load_step("key", implementation_version="v1") == {"value": artifact}
    assert len(calls) == {"retry": 3, "exhausted": 5}.get(outcome, 1)
    assert sleeps == {"retry": [0.02, 0.04], "exhausted": [0.02, 0.04, 0.06, 0.08]}.get(outcome, [])
    assert not list(tmp_path.glob(".tmp-*"))
