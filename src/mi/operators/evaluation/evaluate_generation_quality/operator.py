from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.inputs import _dataset, _unwrap
from mi.runtime.context import ExecutionContext


def evaluate_generation_quality(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    generation_payload = _unwrap(inputs["generations"])
    data = _dataset(inputs)
    by_id = {str(record["id"]): record for record in data.records}
    metrics = list(params.get("metrics", ["ngram_entropy", "reference_similarity"]))
    orders = [int(value) for value in params.get("ngram_orders", [2, 3])]
    weights = [float(value) for value in params.get("ngram_weights", [2 / 3, 4 / 3])]
    base = float(params.get("entropy_base", 2.0))
    group_by = params.get("group_by")
    buckets: dict[Any, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for generation_row in generation_payload["rows"]:
        record = by_id[str(generation_row["record_id"])]
        text = str(generation_row.get("generated_text", generation_row.get("continuation", "")))
        if params.get("text_scope", "continuation") == "input_and_continuation":
            text = str(record["input"]) + text
        normalization = params.get(
            "normalization", params.get("generated_text_normalization", "none")
        )
        if normalization == "nfkd_cleanup":
            text = unicodedata.normalize("NFKD", text).replace("\n\n", " ")
            text = text.replace("<|endoftext|>", "")
        key = record.get("_groups", {}).get(group_by) if group_by else None
        buckets[key].append((text, record))
    group_rows = []
    for group_value, samples in buckets.items():
        quality_row: dict[str, Any] = {
            "group_value": group_value,
            "sample_count": len(samples),
        }
        if "ngram_entropy" in metrics:
            text_entropies = []
            for text, _ in samples:
                tokens = text.split()
                order_values = []
                for order, weight in zip(orders, weights, strict=True):
                    ngrams = [
                        tuple(tokens[index : index + order])
                        for index in range(len(tokens) - order + 1)
                    ]
                    if not ngrams:
                        raise ValueError(f"generated text has no observed {order}-gram")
                    counts = Counter(ngrams)
                    total = len(ngrams)
                    entropy = -sum(
                        (count / total) * math.log(count / total, base) for count in counts.values()
                    )
                    order_values.append(weight * entropy)
                text_entropies.append(sum(order_values) / len(order_values))
            quality_row["ngram_entropy"] = sum(text_entropies) / len(text_entropies)
        if "reference_similarity" in metrics:
            generated_tokens = " ".join(text for text, _ in samples).split()
            references = samples[0][1].get("reference", [])
            if isinstance(references, str):
                references = [references]
            reference_tokens = " ".join(references).split()
            vocabulary = set(generated_tokens) | set(reference_tokens)
            left = torch.tensor(
                [generated_tokens.count(token) for token in vocabulary],
                dtype=torch.float32,
            )
            right = torch.tensor(
                [reference_tokens.count(token) for token in vocabulary],
                dtype=torch.float32,
            )
            if not float(left.norm()) or not float(right.norm()):
                raise ValueError("reference similarity requires non-zero text vectors")
            quality_row["reference_similarity"] = float(
                torch.dot(left, right) / (left.norm() * right.norm())
            )
        group_rows.append(quality_row)
    overall: dict[str, int | float] = {"group_count": len(group_rows)}
    for metric in metrics:
        overall[metric] = sum(float(row[metric]) for row in group_rows) / len(group_rows)
    payload = {
        "group_dimension": group_by,
        "group_rows": group_rows,
        "overall": overall,
        "ngram_entropy": {order: overall.get("ngram_entropy") for order in orders},
        "count": len(generation_payload["rows"]),
    }
    return {"metrics": _artifact("MetricTable", payload, step_id, "evaluate_generation_quality")}
