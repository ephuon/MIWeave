from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass, field
from typing import Any


def stable_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ArtifactProvenance:
    model_fingerprint: str | None = None
    tokenizer_fingerprint: str | None = None
    data_fingerprints: tuple[str, ...] = ()
    asset_fingerprints: tuple[str, ...] = ()
    coordinate_fingerprint: str | None = None


@dataclass
class Artifact:
    artifact_type: str
    payload: Any
    producer_step: str = ""
    producer_operator: str = ""
    schema_version: str = "mi.artifact/v1"
    fingerprint: str = ""
    model_fingerprint: str | None = None
    tokenizer_fingerprint: str | None = None
    data_fingerprints: list[str] = field(default_factory=list)
    asset_fingerprints: list[str] = field(default_factory=list)
    coordinate_fingerprint: str | None = None
    storage_location: str | None = None
    cacheable: bool = True

    def fingerprint_material(self) -> dict[str, Any]:
        return {
            "type": self.artifact_type,
            "schema_version": self.schema_version,
            "payload": self.payload,
            "model": self.model_fingerprint,
            "tokenizer": self.tokenizer_fingerprint,
            "data": sorted(self.data_fingerprints),
            "assets": sorted(self.asset_fingerprints),
            "coordinate": self.coordinate_fingerprint,
        }

    def computed_fingerprint(self) -> str:
        return stable_digest(self.fingerprint_material())

    def __post_init__(self) -> None:
        if not self.fingerprint:
            self.fingerprint = self.computed_fingerprint()

    def verify_integrity(self) -> None:
        if self.schema_version != "mi.artifact/v1":
            raise ValueError(f"unsupported artifact schema: {self.schema_version}")
        expected = self.computed_fingerprint()
        if not hmac.compare_digest(self.fingerprint, expected):
            raise ValueError("artifact fingerprint does not match its content")

    def apply_provenance(self, provenance: ArtifactProvenance) -> None:
        fields: tuple[tuple[str, Any], ...] = (
            ("model_fingerprint", provenance.model_fingerprint),
            ("tokenizer_fingerprint", provenance.tokenizer_fingerprint),
            ("coordinate_fingerprint", provenance.coordinate_fingerprint),
        )
        for name, inherited in fields:
            current = getattr(self, name)
            if current and inherited and current != inherited:
                raise ValueError(f"artifact {name} conflicts with input provenance")
            if not current and inherited:
                setattr(self, name, inherited)
        self.data_fingerprints = sorted({*self.data_fingerprints, *provenance.data_fingerprints})
        self.asset_fingerprints = sorted({*self.asset_fingerprints, *provenance.asset_fingerprints})
        self.fingerprint = self.computed_fingerprint()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if not self.cacheable:
            value["payload"] = {"runtime_only": True, "fingerprint": self.fingerprint}
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Artifact:
        artifact = cls(**value)
        artifact.verify_integrity()
        return artifact
