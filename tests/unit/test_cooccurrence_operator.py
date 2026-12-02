from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pytest

from mi.operators.evaluation.cooccurrence import operator as cooccurrence
from mi.runtime.assets import AssetResource
from tests.expansion_helpers import dataset, toy_context


def _everygrams(tokens: list[str], min_len: int, max_len: int):
    for size in range(min_len, max_len + 1):
        for start in range(len(tokens) - size + 1):
            yield tuple(tokens[start : start + size])


def _inputs(context, *, duplicate_uid: bool = False):
    facts = [
        {
            "id": "fact-a",
            "uid": "u1",
            "source_index": 7,
            "subj": "alpha",
            "rel_id": "P1",
            "output": "<5>",
            "truncated_input": "alpha",
        },
        {
            "id": "fact-b",
            "uid": "u1" if duplicate_uid else "u2",
            "source_index": 8,
            "subj": "beta",
            "rel_id": "P2",
            "output": "<6>",
            "truncated_input": "beta",
        },
    ]
    all_facts = [
        *facts,
        {
            "id": "mask",
            "uid": "mask",
            "subj": "alpha",
            "rel_id": "P1",
            "output": "<7>",
        },
    ]
    corpus = [
        {"id": "doc-a", "text": "alpha <5> alpha"},
        {"id": "doc-b", "text": "beta <6>"},
    ]
    datasets = {
        "facts": dataset(context, facts),
        "all_facts": dataset(context, all_facts),
        "corpus": dataset(context, corpus),
    }
    checksums = {"facts": "f" * 64, "all_facts": "a" * 64, "corpus": "c" * 64}
    for name, resource in datasets.items():
        resource.config = resource.config.model_copy(
            update={"checksum": f"sha256:{checksums[name]}"}
        )
    identity = {
        "source": context.model.identity.source,
        "revision": context.model.identity.revision,
    }
    protocol = {
        "schema_version": "impact-of-cooccurrence-protocol/v1",
        "model": identity,
        "tokenizer": identity,
        "resources": {
            "facts_sha256": checksums["facts"],
            "all_facts_sha256": checksums["all_facts"],
            "corpus_sha256": checksums["corpus"],
        },
        "selection": {"uids": [record["uid"] for record in facts]},
    }
    assets = {
        "protocol": AssetResource(
            "protocol", "manifest", Path("protocol.json"), None, None, protocol, "p", "p"
        )
    }
    nltk_root = context.cache_dir / "nltk_data"
    paths = {
        "nltk_punkt": nltk_root / "tokenizers/punkt.zip",
        "nltk_punkt_tab": nltk_root / "tokenizers/punkt_tab.zip",
        "nltk_stopwords": nltk_root / "corpora/stopwords.zip",
    }
    for name, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(path, "w"):
            pass
        assets[name] = AssetResource(name, "opaque_file", path, None, None, {}, name, name)
    return {**datasets, **assets}


def _patch_toy_tokenizer(context, monkeypatch: pytest.MonkeyPatch) -> None:
    original = context.tokenizer.encode

    def encode(text: str, *, add_special_tokens: bool = False):
        if text.startswith(" <") and text.endswith(">"):
            text = text[1:]
        return original(text, add_special_tokens=add_special_tokens)

    monkeypatch.setattr(context.tokenizer, "encode", encode)


def _params(context):
    return {
        "model_source": context.model.identity.source,
        "model_revision": context.model.identity.revision,
        "tokenizer_revision": context.tokenizer.identity.revision,
        "expected_fact_count": 2,
        "expected_document_count": 2,
        "batch_size": 2,
        "max_length": 128,
        "chunk_tokens": 2048,
        "corpus_text_field": "text",
        "bins": [0, 10, 100, 1000, 10000, 100000],
    }


def test_cooccurrence_operator_computes_counts_predictions_and_empty_bins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = toy_context(tmp_path)
    _patch_toy_tokenizer(context, monkeypatch)
    monkeypatch.setattr(
        cooccurrence,
        "_normalizer",
        lambda: (lambda text: text.lower().split(), _everygrams),
    )
    monkeypatch.setattr(cooccurrence, "_stopword_ids", lambda tokenizer: set())

    report = cooccurrence.measure_factual_cooccurrence(
        context, _inputs(context), _params(context), "measure"
    )["report"]
    payload = report.payload

    assert payload["document_count"] == 2
    assert payload["chunk_count"] == 2
    assert [row["uid"] for row in payload["records"]] == ["u1", "u2"]
    assert [row["joint_count"] for row in payload["records"]] == [1, 1]
    assert [row["subject_count"] for row in payload["records"]] == [1, 1]
    assert all(row["joint_section"] == 1 for row in payload["records"])
    assert len(payload["aggregates"]["joint"]) == 6
    assert len(payload["aggregates"]["joint_subject"]) == 36
    assert payload["aggregates"]["joint"][0]["uids"] == ["u1", "u2"]
    assert payload["aggregates"]["joint"][1]["count"] == 0
    assert payload["aggregates"]["joint"][1]["hits@1_mean"] is None
    assert report.data_fingerprints == [
        _inputs(context)["facts"].fingerprint,
        _inputs(context)["all_facts"].fingerprint,
        _inputs(context)["corpus"].fingerprint,
    ]


def test_cooccurrence_operator_counts_each_entity_once_per_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = toy_context(tmp_path)
    _patch_toy_tokenizer(context, monkeypatch)
    monkeypatch.setattr(
        cooccurrence,
        "_normalizer",
        lambda: (lambda text: text.lower().split(), _everygrams),
    )
    monkeypatch.setattr(cooccurrence, "_stopword_ids", lambda tokenizer: set())
    inputs = _inputs(context)
    inputs["corpus"] = dataset(
        context,
        [{"id": "doc-a", "text": "alpha <5> alpha <5> beta <6>"}],
    )
    inputs["corpus"].config = inputs["corpus"].config.model_copy(
        update={"checksum": f"sha256:{'d' * 64}"}
    )
    inputs["protocol"].payload["resources"]["corpus_sha256"] = "d" * 64
    params = _params(context)
    params["expected_document_count"] = 1

    records = cooccurrence.measure_factual_cooccurrence(context, inputs, params, "measure")[
        "report"
    ].payload["records"]
    assert [(row["subject_count"], row["object_count"], row["joint_count"]) for row in records] == [
        (1, 1, 1),
        (1, 1, 1),
    ]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda context, inputs, params: params.update(model_revision="wrong"), "revision"),
        (
            lambda context, inputs, params: inputs.update(_inputs(context, duplicate_uid=True)),
            "unique",
        ),
    ],
)
def test_cooccurrence_operator_rejects_protocol_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation,
    message: str,
) -> None:
    context = toy_context(tmp_path)
    _patch_toy_tokenizer(context, monkeypatch)
    monkeypatch.setattr(
        cooccurrence,
        "_normalizer",
        lambda: (lambda text: text.lower().split(), _everygrams),
    )
    monkeypatch.setattr(cooccurrence, "_stopword_ids", lambda tokenizer: set())
    inputs = _inputs(context)
    params = _params(context)
    mutation(context, inputs, params)
    with pytest.raises(ValueError, match=message):
        cooccurrence.measure_factual_cooccurrence(context, inputs, params, "measure")


def test_cooccurrence_operator_invalid_missing_mask_rejects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = toy_context(tmp_path)
    _patch_toy_tokenizer(context, monkeypatch)
    monkeypatch.setattr(
        cooccurrence,
        "_normalizer",
        lambda: (lambda text: text.lower().split(), _everygrams),
    )
    monkeypatch.setattr(cooccurrence, "_stopword_ids", lambda tokenizer: set())
    inputs = _inputs(context)
    inputs["all_facts"] = dataset(context, inputs["all_facts"].records[1:])
    inputs["all_facts"].config = inputs["all_facts"].config.model_copy(
        update={"checksum": f"sha256:{'a' * 64}"}
    )
    with pytest.raises(ValueError, match="absent from all_facts"):
        cooccurrence.measure_factual_cooccurrence(context, inputs, _params(context), "measure")
