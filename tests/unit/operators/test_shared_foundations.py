from types import SimpleNamespace

import pytest

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _artifact, _expansion_artifact, _paper_artifact
from mi.operators.shared.inputs import _data, _dataset, _paper_unwrap, _payload, _unwrap


def test_unwrap_variants_keep_distinct_payload_acceptance() -> None:
    wrapped = SimpleNamespace(payload={"value": 3})
    artifact = Artifact("Selection", {"value": 4})
    assert _unwrap(wrapped) is wrapped
    assert _paper_unwrap(wrapped) is wrapped
    assert _payload(wrapped) is wrapped.payload
    for unwrap in (_unwrap, _paper_unwrap, _payload):
        assert unwrap(artifact) is artifact.payload


def test_artifact_variants_preserve_provenance_and_cache_flags() -> None:
    model = SimpleNamespace(fingerprint="model")
    context = SimpleNamespace(tokenizer=SimpleNamespace(fingerprint="tokenizer"))
    data = SimpleNamespace(fingerprint="data")
    for factory in (_artifact, _expansion_artifact):
        value = factory(
            "Selection",
            {},
            "step",
            "operator",
            ctx=context,
            model=model,
            data=data,
            cacheable=False,
        )
        assert value.model_fingerprint == "model"
        assert value.tokenizer_fingerprint == "tokenizer"
        assert value.data_fingerprints == ["data"]
        assert not value.cacheable
    value = _paper_artifact(
        "Selection",
        {},
        "step",
        "operator",
        runtime=SimpleNamespace(handle=model, tokenizer=context.tokenizer),
        data=data,
        tokenizer=False,
        coordinate_fingerprint="coordinates",
    )
    assert value.model_fingerprint == "model"
    assert value.tokenizer_fingerprint is None
    assert value.coordinate_fingerprint == "coordinates"
    assert value.data_fingerprints == ["data"]


@pytest.mark.parametrize(
    "factory,inputs,message",
    [
        (_dataset, {"data": []}, "data input is not a DatasetResource"),
        (_data, {"data": []}, "data input is not a DatasetResource"),
    ],
)
def test_dataset_helpers_still_reject_untyped_inputs(factory, inputs, message) -> None:
    with pytest.raises(TypeError, match=message):
        factory(inputs)
