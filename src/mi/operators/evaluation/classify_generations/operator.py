from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext


def classify_generations(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data = _data(inputs)
    generation_artifact = inputs["generations"]
    generation_payload = _payload(generation_artifact)
    rows = generation_payload["rows"]
    scorer = _payload(inputs["scorer"])
    direct_data = generation_payload.get("data_fingerprint")
    declared_data = getattr(generation_artifact, "data_fingerprints", [])
    if direct_data not in {None, data.fingerprint} or (
        declared_data and data.fingerprint not in declared_data
    ):
        raise ValueError("generation data fingerprint does not match classification data")
    records: dict[str, dict[str, Any]] = {}
    for record in data.records:
        key = str(record["id"])
        if key in records:
            raise ValueError("classification data contains duplicate record IDs")
        records[key] = record
    label_space = scorer.get("label_space") if isinstance(scorer, dict) else None
    if label_space is None and isinstance(scorer, dict) and isinstance(scorer.get("labels"), dict):
        label_space = list(scorer["labels"])
    if (
        not isinstance(label_space, list)
        or not label_space
        or len(label_space) != len(set(label_space))
    ):
        raise ValueError("TextClassifierScorer requires a non-empty unique label_space")
    if params["target_label"] not in label_space:
        raise ValueError("target_label is absent from scorer label_space")
    output: list[dict[str, Any]] = []
    generation_keys: set[tuple[str, int]] = set()
    for row in rows:
        record_id = str(row["record_id"])
        return_index = int(row.get("return_index", 0))
        generation_key = (record_id, return_index)
        if generation_key in generation_keys:
            raise ValueError("generation table contains duplicate (record_id, return_index)")
        generation_keys.add(generation_key)
        if record_id not in records:
            raise ValueError("generation record is absent from classification data")
        record = records[record_id]
        text = str(row.get("generated_text", row.get("continuation", "")))
        if isinstance(scorer, dict) and scorer.get("kind") == "keyword":
            labels = scorer.get("labels", {})
            matches = [
                (label, sum(text.lower().count(str(word).lower()) for word in words))
                for label, words in labels.items()
            ]
            label, score = (
                max(matches, key=lambda item: (item[1], item[0])) if matches else ("unknown", 0)
            )
            probability = 1.0 if score > 0 else 0.0
        elif isinstance(scorer, dict) and "predictions" in scorer:
            prediction_key = f"{record_id}:{return_index}"
            item = scorer["predictions"].get(
                prediction_key, scorer["predictions"].get(record_id, {})
            )
            label, probability = item.get("label", "unknown"), float(item.get("probability", 0.0))
        else:
            raise ValueError("TextClassifierScorer must declare kind=keyword or predictions")
        if label not in label_space:
            raise ValueError("classifier returned a label outside label_space")
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("classifier probability must be finite and in [0, 1]")
        group_values = {
            name: record.get("_groups", {}).get(name, record.get(name))
            for name in params["group_by"]
        }
        if any(value is None for value in group_values.values()):
            raise ValueError("classification group_by field is missing")
        output.append(
            {
                "record_id": row["record_id"],
                "return_index": return_index,
                "group_values": group_values,
                "label": label,
                "probability": probability,
                "is_target": label == params["target_label"],
            }
        )
    if set(records) != {str(row["record_id"]) for row in rows}:
        raise ValueError("classification data and generation record sets do not match")
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in output:
        grouped[tuple(row["group_values"].get(name) for name in params["group_by"])].append(row)
    metrics = []
    for group_key, group_rows in grouped.items():
        sample_count = len(group_rows)
        target_count = sum(bool(row["is_target"]) for row in group_rows)
        target_rate = target_count / sample_count
        metrics.append(
            {
                "group_values": dict(zip(params["group_by"], group_key, strict=True)),
                "record_count": len({str(row["record_id"]) for row in group_rows}),
                "sample_count": sample_count,
                "target_count": target_count,
                "target_rate": target_rate,
                "standard_error": math.sqrt(target_rate * (1.0 - target_rate) / sample_count),
            }
        )
    return {
        "classification": _artifact(
            "GenerationClassificationTable",
            {
                "rows": output,
                "metrics": metrics,
                "target_label": params["target_label"],
                "group_dimensions": params["group_by"],
                "scorer_fingerprint": scorer.get(
                    "scorer_fingerprint", getattr(inputs["scorer"], "fingerprint", None)
                ),
            },
            step_id,
            "classify_generations",
            data=data,
        )
    }
