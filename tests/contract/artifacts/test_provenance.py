from types import SimpleNamespace

import pytest

from mi.core.artifacts import Artifact, ArtifactProvenance, merge_provenance


def test_merge_provenance_collects_nested_resources_and_sorts_unique_identities():
    resources = [
        type(name, (), {"fingerprint": fingerprint})()
        for name, fingerprint in [
            ("ModelHandle", "m"),
            ("TokenizerHandle", "t"),
            ("DatasetResource", "a"),
            ("AssetResource", "x"),
        ]
    ]
    artifact = Artifact(
        "Report",
        {},
        model_fingerprint="m",
        tokenizer_fingerprint="t",
        data_fingerprints=["b", "a"],
        asset_fingerprints=["y", "x"],
        coordinate_fingerprint="c",
    )
    ignored = [
        None,
        SimpleNamespace(fingerprint="ignored"),
        type("ModelHandle", (), {"fingerprint": 42})(),
        type("ModelHandle", (), {"fingerprint": ""})(),
        {"ignored": artifact},
    ]
    assert merge_provenance(iter([resources, (artifact,), *ignored])) == ArtifactProvenance(
        "m",
        "t",
        ("a", "b"),
        ("x", "y"),
        "c",
    )
    assert merge_provenance([]) == ArtifactProvenance()


@pytest.mark.parametrize(
    "field,label",
    [
        ("model_fingerprint", "model"),
        ("tokenizer_fingerprint", "tokenizer"),
        ("coordinate_fingerprint", "coordinate"),
    ],
)
def test_merge_provenance_rejects_conflicts_unless_multimodel_is_explicit(field, label):
    values = [
        Artifact("Report", {}, **{field: name}, data_fingerprints=[name]) for name in ["a", "b"]
    ]
    with pytest.raises(ValueError, match=f"incompatible {label} fingerprints"):
        merge_provenance(values)
    merged = merge_provenance(values, allow_multiple_models=True)
    assert getattr(merged, field) is None
    assert merged.data_fingerprints == ("a", "b")
