from __future__ import annotations

import math
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import torch

from mi.core.artifacts import Artifact
from mi.models.handle import ModelHandle
from mi.runtime.assets import AssetResource
from mi.runtime.context import ExecutionContext
from mi.runtime.toy import DatasetResource


def _require_dataset(inputs: dict[str, Any], name: str) -> DatasetResource:
    value = inputs.get(name)
    if not isinstance(value, DatasetResource):
        raise TypeError(f"{name} input is not a DatasetResource")
    return value


def _require_asset(inputs: dict[str, Any], name: str) -> AssetResource:
    value = inputs.get(name)
    if not isinstance(value, AssetResource):
        raise TypeError(f"{name} input is not an AssetResource")
    return value


def _record_value(record: dict[str, Any], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"record requires non-empty string field {field}")
    return value


def _model(ctx: ExecutionContext, inputs: dict[str, Any]) -> ModelHandle:
    value = inputs.get("model", ctx.model)
    if not isinstance(value, ModelHandle):
        raise TypeError("model input is not a ModelHandle")
    return value


@contextmanager
def _evaluation(model: torch.nn.Module):
    training = model.training
    try:
        model.eval()
        yield
    finally:
        model.train(training)


@contextmanager
def _nltk_resources(assets: list[AssetResource]):
    try:
        nltk = import_module("nltk")
    except ImportError as error:
        raise RuntimeError("cooccurrence probing requires nltk") from error
    root = assets[0].source.parents[1]
    expected = {
        "punkt.zip": root / "tokenizers/punkt.zip",
        "punkt_tab.zip": root / "tokenizers/punkt_tab.zip",
        "stopwords.zip": root / "corpora/stopwords.zip",
    }
    if any(asset.source != expected.get(asset.source.name) for asset in assets):
        raise ValueError("NLTK assets do not have the frozen directory layout")
    original = list(nltk.data.path)
    with tempfile.TemporaryDirectory(prefix="mi-impact-nltk-") as temporary:
        extracted = Path(temporary)
        for asset in assets:
            with ZipFile(asset.source) as archive:
                if any(
                    Path(member).is_absolute() or ".." in Path(member).parts
                    for member in archive.namelist()
                ):
                    raise ValueError(f"unsafe NLTK archive member: {asset.source.name}")
                archive.extractall(extracted / asset.source.parent.relative_to(root))
        try:
            nltk.data.path.insert(0, str(extracted))
            yield
        finally:
            nltk.data.path[:] = original


def _normalizer() -> tuple[Any, Any]:
    try:
        nltk = import_module("nltk")
        everygrams, word_tokenize = nltk.everygrams, nltk.word_tokenize
        stopwords = import_module("nltk.corpus").stopwords
    except ImportError as error:
        raise RuntimeError("cooccurrence probing requires nltk") from error

    ignored = set(stopwords.words("english")) | {"?", ":", "!", ".", ",", ";"}

    def normalize(text: str) -> list[str]:
        return [token.lower() for token in word_tokenize(text) if token.lower() not in ignored]

    return normalize, everygrams


def _stopword_ids(tokenizer: Any) -> set[int]:
    stopwords = import_module("nltk.corpus").stopwords

    words = stopwords.words("english")
    result: set[int] = set()
    for word in [*words, *(word.capitalize() for word in words)]:
        for text in (f" {word}", word):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                result.add(int(ids[0]))
    return result


def _gold_masks(tokenizer: Any, records: list[dict[str, Any]]) -> dict[str, set[int]]:
    result: dict[str, set[int]] = defaultdict(set)
    for record in records:
        subject = _record_value(record, "subj")
        relation = _record_value(record, "rel_id")
        output = _record_value(record, "output")
        ids = tokenizer.encode(f" {output}", add_special_tokens=False)
        if not ids:
            raise ValueError("all_facts contains an object with no token ID")
        result[f"{subject}_{relation}"].add(int(ids[0]))
    return result


def _count_entities(
    corpus: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    *,
    text_field: str,
    chunk_tokens: int,
) -> tuple[dict[str, int], dict[tuple[str, str], int], int, dict[str, tuple[str, str]]]:
    normalize, everygrams = _normalizer()
    normalized_pairs: list[tuple[str, str]] = []
    entities_by_uid: dict[str, tuple[str, str]] = {}
    subjects: set[str] = set()
    objects: set[str] = set()
    for record in facts:
        subject = " ".join(normalize(_record_value(record, "subj")))
        obj = " ".join(normalize(_record_value(record, "output")))
        if not subject or not obj:
            raise ValueError("subject/object normalization produced an empty entity")
        normalized_pairs.append((subject, obj))
        entities_by_uid[_record_value(record, "uid")] = (subject, obj)
        subjects.add(subject)
        objects.add(obj)
    entities = subjects | objects
    occurrences = {entity: 0 for entity in entities}
    cooccurrences = {(subject, obj): 0 for subject, obj in set(normalized_pairs)}
    chunk_count = 0
    for record in corpus:
        text = record.get(text_field)
        if not isinstance(text, str) or not text:
            raise ValueError(f"corpus record requires non-empty string field {text_field}")
        tokens = normalize(text)
        for start in range(0, len(tokens), chunk_tokens):
            chunk_count += 1
            present = {
                " ".join(gram)
                for gram in everygrams(tokens[start : start + chunk_tokens], min_len=1, max_len=3)
                if " ".join(gram) in entities
            }
            for entity in present:
                occurrences[entity] += 1
            present_subjects = present & subjects
            present_objects = present & objects
            for subject in present_subjects:
                for obj in present_objects:
                    if (subject, obj) in cooccurrences:
                        cooccurrences[(subject, obj)] += 1
    return occurrences, cooccurrences, chunk_count, entities_by_uid


def _moments(rows: list[dict[str, Any]], metric: str) -> tuple[float | None, float | None]:
    if not rows:
        return None, None
    values = np.asarray([row[metric] for row in rows], dtype=np.float64)
    mean = float(np.mean(values))
    std = float(np.std(values))
    if not math.isfinite(mean) or not math.isfinite(std):
        raise ValueError("aggregation produced non-finite moments")
    return mean, std


def _aggregate(records: list[dict[str, Any]], bins: list[int]) -> dict[str, list[dict[str, Any]]]:
    metrics = ("hits@1", "hits@10", "hits@100")

    def row_for(joint: int, subject: int | None) -> dict[str, Any]:
        selected = [
            row
            for row in records
            if row["joint_section"] == joint
            and (subject is None or row["subject_section"] == subject)
        ]
        result: dict[str, Any] = {
            "joint_section": joint,
            "subject_section": subject,
            "uids": [row["uid"] for row in selected],
            "count": len(selected),
        }
        for metric in metrics:
            mean, std = _moments(selected, metric)
            result[f"{metric}_mean"] = mean
            result[f"{metric}_std"] = std
        return result

    sections = range(1, len(bins) + 1)
    return {
        "joint": [row_for(joint, None) for joint in sections],
        "joint_subject": [row_for(joint, subject) for joint in sections for subject in sections],
    }


def measure_factual_cooccurrence(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    facts = _require_dataset(inputs, "facts")
    all_facts = _require_dataset(inputs, "all_facts")
    corpus = _require_dataset(inputs, "corpus")
    protocol = _require_asset(inputs, "protocol")
    nltk_assets = [
        _require_asset(inputs, "nltk_punkt"),
        _require_asset(inputs, "nltk_punkt_tab"),
        _require_asset(inputs, "nltk_stopwords"),
    ]
    model = _model(ctx, inputs)
    runtime = ctx.runtime_for_model(model)
    tokenizer = ctx.tokenizer

    if model.identity.revision != params["model_revision"]:
        raise ValueError("model revision differs from the frozen protocol")
    if tokenizer.identity.revision != params["tokenizer_revision"]:
        raise ValueError("tokenizer revision differs from the frozen protocol")
    if len(facts.records) != params["expected_fact_count"]:
        raise ValueError("fact count differs from the frozen protocol")
    if len(corpus.records) != params["expected_document_count"]:
        raise ValueError("document count differs from the frozen protocol")
    if len({record.get("uid") for record in facts.records}) != len(facts.records):
        raise ValueError("fact UIDs must be unique")
    manifest = protocol.payload
    if not isinstance(manifest, dict) or manifest.get("schema_version") != (
        "impact-of-cooccurrence-protocol/v1"
    ):
        raise ValueError("protocol asset has an unsupported schema")
    expected_model = {"source": params["model_source"], "revision": params["model_revision"]}
    expected_tokenizer = {
        "source": params["model_source"],
        "revision": params["tokenizer_revision"],
    }
    if manifest.get("model") != expected_model or manifest.get("tokenizer") != expected_tokenizer:
        raise ValueError("protocol model identity differs from operator parameters")
    resources = manifest.get("resources")
    dataset_checksums = [facts.config.checksum, all_facts.config.checksum, corpus.config.checksum]
    if any(checksum is None for checksum in dataset_checksums):
        raise ValueError("cooccurrence datasets require frozen checksums")
    expected_resources = {
        "facts_sha256": str(dataset_checksums[0]).removeprefix("sha256:"),
        "all_facts_sha256": str(dataset_checksums[1]).removeprefix("sha256:"),
        "corpus_sha256": str(dataset_checksums[2]).removeprefix("sha256:"),
    }
    if resources != expected_resources:
        raise ValueError("protocol resource checksums differ from loaded datasets")
    selection = manifest.get("selection")
    if not isinstance(selection, dict) or selection.get("uids") != [
        record.get("uid") for record in facts.records
    ]:
        raise ValueError("protocol UID order differs from selected facts")

    with _nltk_resources(nltk_assets):
        stopword_ids = _stopword_ids(tokenizer)
        occurrences, cooccurrences, chunk_count, entities_by_uid = _count_entities(
            corpus.records,
            facts.records,
            text_field=params["corpus_text_field"],
            chunk_tokens=params["chunk_tokens"],
        )
    competing = _gold_masks(tokenizer, all_facts.records)
    bins = [int(value) for value in params["bins"]]
    prepared: list[tuple[dict[str, Any], list[int], int, list[int]]] = []
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("causal tokenizer requires an EOS token")
    for record in facts.records:
        uid = _record_value(record, "uid")
        prompt_ids = tokenizer.encode(
            f" {_record_value(record, 'truncated_input')}", add_special_tokens=False
        )
        gold_ids = tokenizer.encode(f" {_record_value(record, 'output')}", add_special_tokens=False)
        if len(gold_ids) != 1:
            raise ValueError(f"selected fact {uid} does not have a single-token object")
        sequence = [*prompt_ids, gold_ids[0], eos_id]
        if not prompt_ids or len(sequence) > params["max_length"]:
            raise ValueError(f"selected fact {uid} violates the frozen prompt length")
        sequence.extend([tokenizer.pad_token_id] * (params["max_length"] - len(sequence)))
        prepared.append((record, prompt_ids, gold_ids[0], sequence))

    rows: list[dict[str, Any]] = []
    with _evaluation(runtime.model), torch.no_grad():
        for start in range(0, len(prepared), params["batch_size"]):
            batch = prepared[start : start + params["batch_size"]]
            input_ids = torch.tensor(
                [sequence for _, _, _, sequence in batch],
                dtype=torch.long,
                device=runtime.device,
            )
            attention_mask = input_ids.ne(tokenizer.pad_token_id)
            batch_logits = (
                runtime.forward(input_ids, attention_mask=attention_mask)
                .logits.detach()
                .float()
                .cpu()
            )
            for offset, (record, prompt_ids, gold_id, _) in enumerate(batch):
                uid = _record_value(record, "uid")
                subject = _record_value(record, "subj")
                relation = _record_value(record, "rel_id")
                logits_tensor = batch_logits[offset, len(prompt_ids) - 1]
                if logits_tensor.ndim != 1 or not torch.isfinite(logits_tensor).all():
                    raise ValueError("model produced invalid next-token logits")
                logits = logits_tensor.numpy()
                masked = logits.copy()
                if stopword_ids:
                    if max(stopword_ids) >= len(masked):
                        raise ValueError("tokenizer vocabulary exceeds model logits")
                    masked[np.fromiter(sorted(stopword_ids), dtype=np.int64)] = -10000.0
                prediction_order = np.argsort(masked)[::-1]
                other_gold = competing.get(f"{subject}_{relation}")
                if other_gold is None or gold_id not in other_gold:
                    raise ValueError(f"selected fact {uid} is absent from all_facts masks")
                alternatives = sorted(other_gold - {gold_id})
                if alternatives:
                    if alternatives[-1] >= len(masked):
                        raise ValueError("gold-object vocabulary exceeds model logits")
                    masked[np.asarray(alternatives, dtype=np.int64)] = -10000.0
                hits_order = np.argsort(masked)[::-1]
                rank = int(np.where(hits_order == gold_id)[0][0]) + 1
                shifted = logits - np.max(logits)
                probability = float(np.exp(shifted[gold_id]) / np.exp(shifted).sum())
                normalized_subject, normalized_object = entities_by_uid[uid]
                subject_count = occurrences[normalized_subject]
                object_count = occurrences[normalized_object]
                joint_count = cooccurrences[(normalized_subject, normalized_object)]
                row: dict[str, Any] = {
                    "uid": uid,
                    "source_index": int(record["source_index"]),
                    "rel_id": relation,
                    "prompt_token_ids": prompt_ids,
                    "prediction_position": len(prompt_ids) - 1,
                    "gold_token_id": gold_id,
                    "top_token_id": int(prediction_order[0]),
                    "gold_logit": float(logits[gold_id]),
                    "gold_probability": probability,
                    "hits@1": 1.0 if rank <= 1 else 0.0,
                    "hits@10": 1.0 if rank <= 10 else 0.0,
                    "hits@100": 1.0 if rank <= 100 else 0.0,
                    "normalized_subject": normalized_subject,
                    "normalized_object": normalized_object,
                    "subject_count": subject_count,
                    "object_count": object_count,
                    "joint_count": joint_count,
                    "counts_available": True,
                    "joint_section": int(np.digitize(joint_count, bins)),
                    "subject_section": int(np.digitize(subject_count, bins)),
                }
                if not math.isfinite(row["gold_logit"]) or not math.isfinite(probability):
                    raise ValueError("prediction output contains non-finite values")
                rows.append(row)

    payload = {
        "schema_version": "impact-of-cooccurrence-genuine-reduced-v1",
        "model_source": params["model_source"],
        "model_revision": params["model_revision"],
        "tokenizer_revision": tokenizer.identity.revision,
        "device": str(runtime.device),
        "bins": bins,
        "document_count": len(corpus.records),
        "chunk_count": chunk_count,
        "records": rows,
        "aggregates": _aggregate(rows, bins),
    }
    artifact = Artifact(
        "FactualCooccurrenceReport",
        payload,
        producer_step=step_id,
        producer_operator="cooccurrence.measure_factual_cooccurrence",
        model_fingerprint=model.fingerprint,
        tokenizer_fingerprint=tokenizer.fingerprint,
        data_fingerprints=[facts.fingerprint, all_facts.fingerprint, corpus.fingerprint],
        asset_fingerprints=[protocol.fingerprint, *(asset.fingerprint for asset in nltk_assets)],
    )
    return {"report": artifact}
