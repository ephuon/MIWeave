import hashlib
import io
import json
import sys
import types

import pytest

from scripts.resources import download


def _mock_hub(monkeypatch, files=None, *, fallback=False):
    files = files or {"config.json": b"{}", "model.safetensors": b"test weights"}
    observed = {}
    siblings = []
    for name, content in files.items():
        lfs = (
            types.SimpleNamespace(sha256=hashlib.sha256(content).hexdigest())
            if name.endswith("safetensors")
            else None
        )
        siblings.append(
            types.SimpleNamespace(
                rfilename=name,
                size=len(content),
                lfs=lfs,
                blob_id=hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest(),
            )
        )

    def model_info(repo_id, **kwargs):
        assert kwargs["files_metadata"] is True
        observed["metadata_repo"] = repo_id
        return types.SimpleNamespace(sha=kwargs["revision"], siblings=siblings)

    def snapshot_download(**kwargs):
        from pathlib import Path

        observed.update(kwargs)
        destination = Path(kwargs["local_dir"])
        destination.mkdir(parents=True, exist_ok=True)
        if not fallback:
            for name, content in files.items():
                path = destination / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        return str(destination)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda: types.SimpleNamespace(model_info=model_info)
    )
    return observed


def test_gpt2_snapshot_downloads_only_runtime_files(tmp_path, monkeypatch):
    observed = _mock_hub(monkeypatch)
    assert download.download_model("openai-community/gpt2", "a" * 40, tmp_path) == tmp_path
    assert observed["revision"] == "a" * 40
    assert observed["allow_patterns"] == list(download.RUNTIME_FILES)
    assert observed["max_workers"] == 2
    assert "model*.safetensors" in observed["allow_patterns"]
    assert "model.safetensors.index.json" in observed["allow_patterns"]
    assert "tf_model.h5" not in observed["allow_patterns"]
    assert observed["local_files_only"] is False


def test_verified_model_replays_offline_without_hub(tmp_path, monkeypatch):
    _mock_hub(monkeypatch)
    download.download_model("test/model", "a" * 40, tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert download.download_model("test/model", "a" * 40, tmp_path, offline=True) == tmp_path


def test_explicit_file_selection_replays_offline(tmp_path, monkeypatch):
    _mock_hub(monkeypatch, {"config.json": b"{}"})
    download.download_model("test/model", "a" * 40, tmp_path, allow_patterns=["config.json"])
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert download.download_model(
        "test/model", "a" * 40, tmp_path, allow_patterns=["config.json"], offline=True
    ) == tmp_path


def test_offline_unrelated_directory_is_rejected_without_hub(tmp_path, monkeypatch):
    (tmp_path / "unrelated.txt").write_text("not a model")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ValueError, match="verified snapshot manifest"):
        download.download_model("test/model", "a" * 40, tmp_path, offline=True)


@pytest.mark.parametrize("mismatch", ["repo", "revision", "selection"])
def test_offline_model_rejects_wrong_identity(tmp_path, monkeypatch, mismatch):
    _mock_hub(monkeypatch)
    download.download_model("test/model", "a" * 40, tmp_path)
    with pytest.raises(ValueError, match="identity mismatch"):
        download.download_model(
            "wrong/model" if mismatch == "repo" else "test/model",
            "b" * 40 if mismatch == "revision" else "a" * 40,
            tmp_path,
            allow_patterns=["config.json"] if mismatch == "selection" else None,
            offline=True,
        )


@pytest.mark.parametrize("damage", ["missing", "modified", "extra"])
def test_offline_model_rejects_incomplete_or_changed_files(tmp_path, monkeypatch, damage):
    _mock_hub(monkeypatch)
    download.download_model("test/model", "a" * 40, tmp_path)
    if damage == "missing":
        (tmp_path / "model.safetensors").unlink()
    elif damage == "modified":
        (tmp_path / "model.safetensors").write_bytes(b"bad weights!")
    else:
        (tmp_path / "pytorch_model.bin").write_bytes(b"old weights")
    with pytest.raises(ValueError, match="missing snapshot|checksum mismatch|extra files"):
        download.download_model("test/model", "a" * 40, tmp_path, offline=True)


@pytest.mark.parametrize("name", ["config.json", "model.safetensors"])
def test_online_fallback_cannot_certify_wrong_cached_bytes(tmp_path, monkeypatch, name):
    files = {"config.json": b"{}", "model.safetensors": b"test weights"}
    _mock_hub(monkeypatch, files, fallback=True)
    for filename, content in files.items():
        (tmp_path / filename).write_bytes(b"X" * len(content) if filename == name else content)
    with pytest.raises(ValueError, match="Hub checksum mismatch"):
        download.download_model("test/model", "a" * 40, tmp_path)
    assert not (tmp_path / download.MODEL_MANIFEST).exists()


def test_online_fallback_rejects_missing_shard(tmp_path, monkeypatch):
    _mock_hub(
        monkeypatch,
        {
            "config.json": b"{}",
            "model-00001-of-00002.safetensors": b"first shard",
            "model-00002-of-00002.safetensors": b"second shard",
        },
        fallback=True,
    )
    (tmp_path / "config.json").write_bytes(b"{}")
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"first shard")
    with pytest.raises(ValueError, match="incomplete snapshot file"):
        download.download_model("test/model", "a" * 40, tmp_path)
    assert not (tmp_path / download.MODEL_MANIFEST).exists()


def test_online_metadata_failure_does_not_accept_local_directory(tmp_path, monkeypatch):
    import huggingface_hub

    (tmp_path / "config.json").write_bytes(b"{}")

    def unavailable(*args, **kwargs):
        raise OSError("Hub unavailable")

    def unexpected(**kwargs):
        pytest.fail("download must not start without remote metadata")

    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda: types.SimpleNamespace(model_info=unavailable)
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", unexpected)
    with pytest.raises(OSError, match="Hub unavailable"):
        download.download_model("test/model", "a" * 40, tmp_path)
    assert not (tmp_path / download.MODEL_MANIFEST).exists()


@pytest.mark.parametrize("allow", [[], [""], ["absent-pattern"]])
def test_invalid_or_empty_model_selection_is_rejected(tmp_path, monkeypatch, allow):
    _mock_hub(monkeypatch)
    with pytest.raises(ValueError, match="selection"):
        download.download_model("test/model", "a" * 40, tmp_path, allow_patterns=allow)
    assert not (tmp_path / download.MODEL_MANIFEST).exists()


@pytest.mark.parametrize("name", ["../outside", "/outside", "C:/outside", ".", ".cache/file"])
def test_offline_manifest_rejects_unsafe_file_paths(tmp_path, monkeypatch, name):
    _mock_hub(monkeypatch)
    download.download_model("test/model", "a" * 40, tmp_path)
    path = tmp_path / download.MODEL_MANIFEST
    manifest = json.loads(path.read_text())
    manifest["files"] = {name: "0" * 64}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="invalid snapshot filename"):
        download.download_model("test/model", "a" * 40, tmp_path, offline=True)


def test_url_file_can_be_prepared_from_a_verified_offline_copy(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"fixed upstream bytes")
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "copy"
    download.download_file(
        "https://example.invalid/file", destination, checksum, offline_copy=source, offline=True
    )
    assert destination.read_bytes() == source.read_bytes()
    download.verify_checksum(destination, checksum)


def test_resource_verification_rejects_modified_file(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"fixed")
    checksum = download.sha256_file(path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        download.download_file("https://example.invalid/file", path, checksum)
    assert path.read_bytes() == b"changed"


def test_bad_download_is_not_published(tmp_path, monkeypatch):
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda url: io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        download.download_file("https://example.invalid/file", tmp_path / "result", "0" * 64)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("revision", ["main", "v1.0", "", "<replace-with-commit>"])
def test_model_requires_immutable_revision(tmp_path, revision):
    with pytest.raises(ValueError, match="immutable"):
        download.download_model("test/model", revision, tmp_path)


def test_offline_missing_file_does_not_download(tmp_path, monkeypatch):
    def unexpected(url):
        pytest.fail("offline mode accessed the network")

    monkeypatch.setattr(download.urllib.request, "urlopen", unexpected)
    with pytest.raises(ValueError, match="offline mode"):
        download.download_file(
            "https://example.invalid/file", tmp_path / "missing", "0" * 64, offline=True
        )
