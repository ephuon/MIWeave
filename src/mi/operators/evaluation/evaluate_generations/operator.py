from __future__ import annotations

from collections import defaultdict
from typing import Any, cast

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.inputs import _dataset, _unwrap
from mi.runtime.context import ExecutionContext


def evaluate_generations(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    generation_payload = _unwrap(inputs["generations"])
    generations = generation_payload["rows"]
    data = _dataset(inputs)
    if generation_payload.get("data_fingerprint") not in {None, data.fingerprint}:
        raise ValueError("generation data fingerprint does not match evaluation data")
    by_id = {str(record["id"]): record for record in data.records}
    group_by = list(params.get("group_by") or [])
    buckets: dict[tuple[Any, ...], list[tuple[str, bool]]] = defaultdict(list)
    strip = params.get("strip_whitespace", params.get("strip", True))
    for row in generations:
        record = by_id[str(row["record_id"])]
        references = record.get("reference", [])
        if isinstance(references, str):
            references = [references]
        if not references or any(not reference for reference in references):
            raise ValueError("every generation record requires non-empty references")
        value = str(row.get("generated_text", row.get("continuation", "")))
        normalized_references = [str(reference) for reference in references]
        if strip:
            value = value.strip()
            normalized_references = [item.strip() for item in normalized_references]
        if not params.get("case_sensitive", True):
            value = value.casefold()
            normalized_references = [item.casefold() for item in normalized_references]
        if params.get("match", "exact") == "contains_any":
            correct = any(reference in value for reference in normalized_references)
        else:
            correct = value in normalized_references
        groups = record.get("_groups", {})
        key = tuple(groups[name] for name in group_by)
        buckets[key].append((str(row["record_id"]), correct))
    rows = []
    for key, samples in buckets.items():
        correct_count = sum(int(correct) for _, correct in samples)
        rows.append(
            {
                "group_values": dict(zip(group_by, key, strict=True)),
                "record_count": len({record_id for record_id, _ in samples}),
                "sample_count": len(samples),
                "correct_count": correct_count,
                "accuracy": correct_count / len(samples),
            }
        )
    accuracy = sum(cast(int, item["correct_count"]) for item in rows) / max(
        sum(cast(int, item["sample_count"]) for item in rows), 1
    )
    payload = {
        "rows": rows,
        "accuracy": accuracy,
        "count": len(generations),
        "group_dimensions": group_by,
        "generation_fingerprint": generation_payload.get("generation_fingerprint"),
        "data_fingerprint": data.fingerprint,
    }
    return {"metrics": _artifact("MetricTable", payload, step_id, "evaluate_generations")}
