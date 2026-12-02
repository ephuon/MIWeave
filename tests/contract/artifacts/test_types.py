import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from mi.core.artifacts import Artifact, ArtifactProvenance, stable_digest


def test_digest_preserves_json_sorting_compact_encoding_and_string_fallback():
    value = {"z": [1, "中文"], "a": Path("asset.bin")}
    encoded = b'{"a":"asset.bin","z":[1,"\\u4e2d\\u6587"]}'
    assert stable_digest(value) == hashlib.sha256(encoded).hexdigest()
    assert stable_digest(dict(reversed(list(value.items())))) == stable_digest(value)
    assert stable_digest([1, 2]) != stable_digest([2, 1])


def test_artifact_schema_roundtrip_and_fingerprint_material():
    artifact = Artifact(
        "Report",
        {"ok": True},
        "step",
        "operator",
        model_fingerprint="model",
        tokenizer_fingerprint="tokenizer",
        data_fingerprints=["b", "a"],
        asset_fingerprints=["y", "x"],
        coordinate_fingerprint="coordinates",
    )
    expected = {
        "type": "Report",
        "schema_version": "mi.artifact/v1",
        "payload": {"ok": True},
        "model": "model",
        "tokenizer": "tokenizer",
        "data": ["a", "b"],
        "assets": ["x", "y"],
        "coordinate": "coordinates",
    }
    assert artifact.fingerprint_material() == expected
    assert artifact.fingerprint == stable_digest(expected)
    artifact.producer_step = "other"
    artifact.producer_operator = "other_operator"
    artifact.storage_location = "elsewhere"
    artifact.verify_integrity()
    serialized = json.loads(json.dumps(artifact.to_dict()))
    assert Artifact.from_dict(serialized) == artifact
    assert serialized["data_fingerprints"] == ["b", "a"]
    assert serialized["cacheable"] is True
    assert serialized["schema_version"] == "mi.artifact/v1"
    serialized["payload"]["ok"] = False
    assert artifact.payload == {"ok": True}


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", "mi.artifact/v2"),
        ("fingerprint", "bad"),
        ("payload", {"ok": False}),
        ("model_fingerprint", "other"),
        ("tokenizer_fingerprint", "other"),
        ("data_fingerprints", ["other"]),
        ("asset_fingerprints", ["other"]),
        ("coordinate_fingerprint", "other"),
    ],
)
def test_artifact_rejects_modified_serialized_identity(field, value):
    serialized = Artifact("Report", {"ok": True}).to_dict()
    serialized[field] = value
    with pytest.raises(ValueError, match="unsupported artifact schema|fingerprint"):
        Artifact.from_dict(serialized)


def test_artifact_defaults_runtime_only_serialization_and_unknown_fields():
    first, second = Artifact("Report", {}), Artifact("Report", {})
    first.data_fingerprints.append("data")
    assert second.data_fingerprints == []
    assert second.asset_fingerprints == []
    assert second.producer_step == second.producer_operator == ""
    assert second.model_fingerprint is second.tokenizer_fingerprint is None
    assert second.coordinate_fingerprint is second.storage_location is None
    second.cacheable = False
    value = second.to_dict()
    assert value["payload"] == {"runtime_only": True, "fingerprint": second.fingerprint}
    assert second.payload == {}
    with pytest.raises(TypeError):
        Artifact.from_dict({**first.to_dict(), "unknown": True})
    with pytest.raises(FrozenInstanceError):
        ArtifactProvenance().model_fingerprint = "other"


def test_apply_provenance_inherits_unions_and_recomputes_identity():
    artifact = Artifact("Report", {}, data_fingerprints=["b", "b"], asset_fingerprints=["y"])
    original = artifact.fingerprint
    artifact.apply_provenance(ArtifactProvenance("m", "t", ("a", "b"), ("x",), "c"))
    assert (
        artifact.model_fingerprint,
        artifact.tokenizer_fingerprint,
        artifact.coordinate_fingerprint,
    ) == ("m", "t", "c")
    assert artifact.data_fingerprints == ["a", "b"]
    assert artifact.asset_fingerprints == ["x", "y"]
    assert artifact.fingerprint != original
    artifact.verify_integrity()
    fingerprint = artifact.fingerprint
    artifact.apply_provenance(ArtifactProvenance())
    assert artifact.fingerprint == fingerprint


@pytest.mark.parametrize(
    "field",
    [
        "model_fingerprint",
        "tokenizer_fingerprint",
        "coordinate_fingerprint",
    ],
)
def test_apply_provenance_rejects_conflicting_identity(field):
    artifact = Artifact("Report", {}, **{field: "first"})
    with pytest.raises(ValueError, match=f"artifact {field} conflicts"):
        artifact.apply_provenance(ArtifactProvenance(**{field: "second"}))
