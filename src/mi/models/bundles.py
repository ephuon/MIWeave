from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from mi.core.artifacts import stable_digest
from mi.models.handle import ModelHandle
from mi.models.interventions import TransformersLoReFTModel

BUNDLE_SCHEMA = "mi.derived-model-bundle/v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_derived_model_bundle(
    root: Path,
    handle: ModelHandle,
    *,
    kind: str,
    provenance: dict[str, Any],
) -> Path:
    if not handle.parent_fingerprint or not handle.applied_update_fingerprint:
        raise ValueError("derived model bundle requires parent and update fingerprints")
    identity = {
        "schema_version": BUNDLE_SCHEMA,
        "kind": kind,
        "model_fingerprint": handle.fingerprint,
        "parent_fingerprint": handle.parent_fingerprint,
        "update_fingerprint": handle.applied_update_fingerprint,
        "provenance": provenance,
    }
    bundle_id = stable_digest(identity)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / bundle_id
    if destination.exists():
        verify_derived_model_bundle(destination)
        return destination
    temporary = Path(tempfile.mkdtemp(prefix=".tmp-derived-", dir=root))
    try:
        weights = temporary / "state.pt"
        torch.save(handle.model.state_dict(), weights)
        manifest = {
            **identity,
            "bundle_id": bundle_id,
            "blobs": {"state.pt": f"sha256:{_sha256(weights)}"},
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        verify_derived_model_bundle(temporary)
        try:
            os.rename(temporary, destination)
        except FileExistsError:
            verify_derived_model_bundle(destination)
        return destination
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def verify_derived_model_bundle(path: Path) -> dict[str, Any]:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("derived model bundle has no manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != BUNDLE_SCHEMA:
        raise ValueError("unsupported derived model bundle schema")
    required = {
        "schema_version",
        "kind",
        "model_fingerprint",
        "parent_fingerprint",
        "update_fingerprint",
        "provenance",
        "bundle_id",
        "blobs",
    }
    if set(manifest) != required:
        raise ValueError("derived model bundle manifest has unexpected fields")
    identity = {key: manifest[key] for key in required - {"bundle_id", "blobs"}}
    if stable_digest(identity) != manifest["bundle_id"]:
        raise ValueError("derived model bundle id does not match manifest")
    for name, checksum in manifest["blobs"].items():
        blob = (path / name).resolve()
        try:
            blob.relative_to(path.resolve())
        except ValueError as error:
            raise ValueError("derived model blob escapes bundle directory") from error
        if not blob.is_file() or checksum != f"sha256:{_sha256(blob)}":
            raise ValueError(f"derived model blob checksum mismatch: {name}")
    return manifest


def load_derived_model_bundle(path: Path, base: ModelHandle) -> ModelHandle:
    manifest = verify_derived_model_bundle(path)
    if manifest["parent_fingerprint"] != base.fingerprint:
        raise ValueError("derived model bundle parent does not match base model")
    model = deepcopy(base.model)
    if manifest["kind"] == "loreft_overlay":
        provenance = manifest["provenance"]
        configure = getattr(model, "configure_loreft", None)
        if callable(configure):
            configure(
                list(provenance["layers"]),
                int(provenance["rank"]),
                dict(provenance["positions"]),
                seed=int(provenance["seed"]),
            )
        elif base.identity.backend == "transformers":
            model = TransformersLoReFTModel(
                model,
                list(provenance["layers"]),
                int(provenance["rank"]),
                dict(provenance["positions"]),
                seed=int(provenance["seed"]),
            )
        else:
            raise ValueError("base model cannot reconstruct the persisted LoReFT overlay")
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    handle = base.clone_with_model(model, manifest["update_fingerprint"])
    if handle.fingerprint != manifest["model_fingerprint"]:
        raise ValueError("reloaded derived model fingerprint does not match manifest")
    return handle
