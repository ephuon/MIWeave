"""Download an explicit URL or immutable Hugging Face model snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

RUNTIME_FILES = (
    "config.json",
    "generation_config.json",
    "model*.safetensors",
    "model.safetensors.index.json",
    "pytorch_model*.bin",
    "pytorch_model.bin.index.json",
    "tokenizer*",
    "special_tokens_map.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
)
MODEL_MANIFEST = ".mi-model-snapshot.json"


def _snapshot_file(destination: Path, name: str) -> Path:
    path = PurePosixPath(name)
    if (
        not name
        or not path.parts
        or "\\" in name
        or ":" in name
        or path.is_absolute()
        or ".." in path.parts
        or path.parts[0] in {".cache", MODEL_MANIFEST}
    ):
        raise ValueError(f"invalid snapshot filename: {name}")
    result = destination / name
    if not result.resolve().is_relative_to(destination.resolve()):
        raise ValueError(f"snapshot file escapes destination: {name}")
    return result


def _verify_model_files(destination: Path, files: dict[str, str]) -> None:
    if not files:
        raise ValueError("model snapshot file manifest must not be empty")
    for name, checksum in files.items():
        path = _snapshot_file(destination, name)
        if not path.is_file():
            raise ValueError(f"missing snapshot file: {name}")
        verify_checksum(path, checksum)
    _check_model_inventory(destination, set(files))


def _check_model_inventory(destination: Path, files: set[str]) -> None:
    actual = {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_file()
        and path.relative_to(destination).parts[0] not in {".cache", MODEL_MANIFEST}
    }
    if actual != files:
        raise ValueError("snapshot contains unverified extra files; use a separate destination")


def _offline_model(destination: Path, identity: dict) -> Path:
    try:
        manifest = json.loads((destination / MODEL_MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("offline model requires a verified snapshot manifest") from error
    if not isinstance(manifest, dict) or set(manifest) != {*identity, "files"}:
        raise ValueError("invalid model snapshot manifest")
    if any(manifest[key] != value for key, value in identity.items()):
        raise ValueError("snapshot identity mismatch (repository, revision or file selection)")
    files = manifest["files"]
    if not isinstance(files, dict) or not all(
        isinstance(name, str) and isinstance(checksum, str) for name, checksum in files.items()
    ):
        raise ValueError("invalid model snapshot file manifest")
    _verify_model_files(destination, files)
    return destination


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksum(path: Path, checksum: str) -> None:
    expected = checksum.removeprefix("sha256:").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("checksum must be a SHA-256 hex digest")
    if sha256_file(path) != expected:
        raise ValueError(f"checksum mismatch: {path}")


def download_file(
    url: str,
    destination: Path,
    checksum: str,
    *,
    offline_copy: Path | None = None,
    offline: bool = False,
) -> Path:
    # Validate before creating output or opening the network.
    if not re.fullmatch(r"[0-9a-fA-F]{64}", checksum.removeprefix("sha256:")):
        raise ValueError("checksum must be a SHA-256 hex digest")
    if destination.exists():
        verify_checksum(destination, checksum)
        return destination
    if offline_copy is not None:
        verify_checksum(offline_copy, checksum)
    elif offline:
        raise ValueError("offline mode requires an existing verified file or offline copy")
    elif not url.startswith(("https://", "http://")):
        raise ValueError("download URL must use HTTP or HTTPS")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        if offline_copy is not None:
            shutil.copyfile(offline_copy, temporary)
        else:
            with urllib.request.urlopen(url) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
        verify_checksum(temporary, checksum)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def download_model(
    repo_id: str,
    revision: str,
    destination: Path,
    *,
    allow_patterns: list[str] | None = None,
    offline: bool = False,
) -> Path:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("model revision must be an immutable 40-character commit")
    patterns = list(RUNTIME_FILES) if allow_patterns is None else allow_patterns
    if not patterns or not all(isinstance(pattern, str) and pattern for pattern in patterns):
        raise ValueError("model file selection must contain nonempty patterns")
    revision = revision.lower()
    identity = {
        "version": 1,
        "repo_id": repo_id,
        "revision": revision,
        "allow_patterns": sorted(set(patterns)),
    }
    if offline:
        return _offline_model(destination, identity)

    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.utils import filter_repo_objects

    # Require remote commit/file metadata even if snapshot_download would fall back
    # to an unrelated local_dir on a network error.
    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise ValueError("Hub returned a different model revision")
    selected = list(
        filter_repo_objects(
            info.siblings or [], allow_patterns=patterns, key=lambda item: item.rfilename
        )
    )
    if not selected:
        raise ValueError("model file selection matched no files")
    for item in selected:
        _snapshot_file(destination, item.rfilename)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(destination),
        allow_patterns=patterns,
        local_files_only=False,
        max_workers=2,
    )
    files = {}
    for item in selected:
        path = _snapshot_file(destination, item.rfilename)
        if not path.is_file() or path.stat().st_size != item.size:
            raise ValueError(f"missing or incomplete snapshot file: {item.rfilename}")
        sha256 = hashlib.sha256()
        git_hash = hashlib.sha1(f"blob {item.size}\0".encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha256.update(block)
                git_hash.update(block)
        expected = item.lfs.sha256 if item.lfs else item.blob_id
        observed = sha256.hexdigest() if item.lfs else git_hash.hexdigest()
        if observed != expected:
            raise ValueError(f"Hub checksum mismatch: {item.rfilename}")
        files[item.rfilename] = sha256.hexdigest()
    _check_model_inventory(destination, set(files))
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination, delete=False
    ) as output:
        temporary = Path(output.name)
        json.dump({**identity, "files": files}, output, indent=2)
    try:
        temporary.replace(destination / MODEL_MANIFEST)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    file = commands.add_parser("file")
    file.add_argument("url")
    file.add_argument("destination", type=Path)
    file.add_argument("--checksum", required=True)
    file.add_argument("--offline-copy", type=Path)
    file.add_argument("--offline", action="store_true")
    model = commands.add_parser("model")
    model.add_argument("repo_id")
    model.add_argument("destination", type=Path)
    model.add_argument("--revision", required=True)
    model.add_argument("--allow", action="append")
    model.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.kind == "file":
        result = download_file(
            args.url,
            args.destination,
            args.checksum,
            offline_copy=args.offline_copy,
            offline=args.offline,
        )
    else:
        result = download_model(
            args.repo_id,
            args.revision,
            args.destination,
            allow_patterns=args.allow,
            offline=args.offline,
        )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
