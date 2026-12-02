from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from .types import Artifact


class LocalArtifactStore:
    CACHE_SCHEMA = "mi.step-cache/v1"

    def __init__(self, root: Path):
        self.root = root

    def _path(self, key: str, port: str) -> Path:
        return self.root / key / f"{port}.json"

    def load_step(
        self,
        key: str,
        *,
        implementation_version: str,
    ) -> dict[str, Artifact] | None:
        directory = self.root / key
        marker = directory / "step-manifest.json"
        if not marker.is_file():
            return None
        try:
            manifest = json.loads(marker.read_text(encoding="utf-8"))
            if (
                manifest.get("schema_version") != self.CACHE_SCHEMA
                or manifest.get("step_key") != key
                or manifest.get("implementation_version") != implementation_version
            ):
                return None
            declared = manifest.get("artifacts")
            if not isinstance(declared, dict) or not declared:
                return None
            result: dict[str, Artifact] = {}
            for port, identity in declared.items():
                if not isinstance(port, str) or not isinstance(identity, dict):
                    return None
                path = self._path(key, port)
                if not path.is_file():
                    return None
                artifact = Artifact.from_dict(json.loads(path.read_text(encoding="utf-8")))
                if artifact.fingerprint != identity.get(
                    "fingerprint"
                ) or artifact.artifact_type != identity.get("artifact_type"):
                    return None
                result[port] = artifact
            actual_json = {
                path.stem for path in directory.glob("*.json") if path.name != "step-manifest.json"
            }
            if actual_json != set(declared):
                return None
            return result
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def save_step(
        self,
        key: str,
        artifacts: dict[str, Artifact],
        *,
        implementation_version: str,
    ) -> None:
        if not artifacts or not all(artifact.cacheable for artifact in artifacts.values()):
            return
        self.root.mkdir(parents=True, exist_ok=True)
        directory = self.root / key
        if directory.exists():
            return
        temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=self.root))
        try:
            identities: dict[str, dict[str, str]] = {}
            for port, artifact in artifacts.items():
                artifact.verify_integrity()
                target = temporary / f"{port}.json"
                target.write_text(
                    json.dumps(
                        artifact.to_dict(),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                identities[port] = {
                    "artifact_type": artifact.artifact_type,
                    "fingerprint": artifact.fingerprint,
                }
            marker = temporary / "step-manifest.json"
            marker.write_text(
                json.dumps(
                    {
                        "schema_version": self.CACHE_SCHEMA,
                        "step_key": key,
                        "implementation_version": implementation_version,
                        "artifacts": identities,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            for attempt in range(5):
                try:
                    os.rename(temporary, directory)
                    break
                except FileExistsError:
                    return
                except PermissionError:
                    if directory.exists():
                        return
                    if attempt == 4:
                        raise
                    time.sleep(0.02 * (attempt + 1))
        except FileExistsError:
            return
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
