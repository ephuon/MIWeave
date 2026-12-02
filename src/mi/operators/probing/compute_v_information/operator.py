from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.inputs import _unwrap
from mi.runtime.context import ExecutionContext


def compute_v_information(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    del ctx
    source = _unwrap(inputs["predictions"])
    offset = float(params.get("probability_offset", params.get("epsilon", 0.0)) or 0.0)
    log_base = float(params.get("log_base", 2.0))
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in source["rows"]:
        key = (
            row.get("task_group_value"),
            row["component"],
            row["layer"],
            row["token_slot"],
        )
        grouped[key].append(row)
    metric_rows = []
    for key, rows in grouped.items():
        variants: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in rows:
            variants[row["variant"]][str(row["record_id"])] = row
        if set(variants) != {"conditional", "zero_input"}:
            raise ValueError("V-information requires conditional and zero_input predictions")
        if set(variants["conditional"]) != set(variants["zero_input"]):
            raise ValueError("probe variants must cover the same test records")
        conditional_losses = []
        null_losses = []
        conditional_correct = 0
        null_correct = 0
        for record_id in sorted(variants["conditional"]):
            conditional = variants["conditional"][record_id]
            null = variants["zero_input"][record_id]
            if conditional["true_label"] != null["true_label"]:
                raise ValueError("probe variants disagree on true label")
            label_key = str(conditional["true_label"])
            if offset == 0:
                conditional_loss = -float(conditional["true_label_log_probability"]) / math.log(
                    log_base
                )
                null_loss = -float(null["true_label_log_probability"]) / math.log(log_base)
            else:
                conditional_loss = -math.log(
                    float(conditional["probabilities"][label_key]) + offset,
                    log_base,
                )
                null_loss = -math.log(
                    float(null["probabilities"][label_key]) + offset,
                    log_base,
                )
            conditional_losses.append(conditional_loss)
            null_losses.append(null_loss)
            conditional_correct += int(conditional["predicted_label"] == conditional["true_label"])
            null_correct += int(null["predicted_label"] == null["true_label"])
        count = len(conditional_losses)
        conditional_entropy = sum(conditional_losses) / count
        null_entropy = sum(null_losses) / count
        sample = variants["conditional"][sorted(variants["conditional"])[0]]
        metric_rows.append(
            {
                "task_group_value": key[0],
                "group_values": {
                    dimension: sample["group_values"][dimension]
                    for dimension in source.get("task_group_dimensions", [])
                },
                "annotations": sample.get("annotations", {}),
                "component": key[1],
                "layer": key[2],
                "token_slot": key[3],
                "token_id": sample.get("token_id"),
                "token_text": sample.get("token_text"),
                "sample_count": count,
                "null_entropy": null_entropy,
                "conditional_entropy": conditional_entropy,
                "v_information": null_entropy - conditional_entropy,
                "null_accuracy": null_correct / count,
                "conditional_accuracy": conditional_correct / count,
            }
        )
    total = sum(row["sample_count"] for row in metric_rows)
    aggregate_v = sum(row["v_information"] * row["sample_count"] for row in metric_rows) / max(
        total, 1
    )
    payload = {
        "activation_fingerprint": source.get("activation_fingerprint"),
        "task_group_dimension": source.get("task_group_dimension"),
        "group_dimensions": source.get("task_group_dimensions", []),
        "annotation_dimensions": source.get("annotation_dimensions", []),
        "log_base": log_base,
        "probability_offset": offset,
        "rows": metric_rows,
        # Compatibility aggregate used by the original Golden test.
        "v_information": aggregate_v,
        "count": total,
    }
    return {"metrics": _artifact("MetricTable", payload, step_id, "compute_v_information")}
