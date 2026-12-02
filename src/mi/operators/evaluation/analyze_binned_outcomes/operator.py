from __future__ import annotations

import bisect
import math
from collections import defaultdict
from typing import Any

import numpy as np

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def analyze_binned_outcomes(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data = _data(inputs)
    x_edges = [float(value) for value in params["x_edges"]]
    y_edges = [float(value) for value in params.get("y_edges") or []]
    if any(not math.isfinite(value) for value in [*x_edges, *y_edges]):
        raise ValueError("bin edges must be finite")
    if len(x_edges) < 2 or any(a >= b for a, b in zip(x_edges, x_edges[1:], strict=False)):
        raise ValueError("x_edges must be finite and strictly increasing")
    if y_edges and (
        len(y_edges) < 2 or any(a >= b for a, b in zip(y_edges, y_edges[1:], strict=False))
    ):
        raise ValueError("y_edges must be finite and strictly increasing")
    buckets: dict[tuple[Any, ...], list[float]] = defaultdict(list)

    def locate(value: float, edges: list[float]) -> int | None:
        if not math.isfinite(value):
            raise ValueError("binned values must be finite")
        if params["interval"] == "left_closed_right_open":
            index = bisect.bisect_right(edges, value) - 1
            underflow = value < edges[0]
            overflow = value >= edges[-1]
        else:
            index = bisect.bisect_left(edges, value) - 1
            underflow = value <= edges[0]
            overflow = value > edges[-1]
        if underflow:
            if params["underflow"] == "error":
                raise ValueError("binned value is below the first edge")
            return -1 if params["underflow"] == "separate" else None
        if overflow:
            if params["overflow"] == "error":
                raise ValueError("binned value is above the last edge")
            return len(edges) - 1 if params["overflow"] in {"separate", "separate_bin"} else None
        return index

    for record in data.records:
        if params.get("eligibility_field") and not bool(record.get(params["eligibility_field"])):
            continue
        x_bin = locate(float(record[params["x_field"]]), x_edges)
        if x_bin is None:
            continue
        y_bin = None
        if params.get("y_field"):
            y_bin = locate(float(record[params["y_field"]]), y_edges)
            if y_bin is None:
                continue
        groups = tuple(
            record.get("_groups", {}).get(field, record.get(field))
            for field in params.get("group_by", [])
        )
        outcome = float(record[params["outcome_field"]])
        if not math.isfinite(outcome):
            raise ValueError("binned outcomes must be finite")
        buckets[(*groups, x_bin, y_bin)].append(outcome)
    rows = []
    for key, values in sorted(buckets.items(), key=lambda item: repr(item[0])):
        group_count = len(params.get("group_by", []))
        row = {field: key[index] for index, field in enumerate(params.get("group_by", []))}
        row.update({"x_bin": key[group_count], "y_bin": key[group_count + 1]})
        mean = float(np.mean(values))
        requested = set(params["metrics"])
        if "count" in requested:
            row["count"] = len(values)
        if "mean" in requested:
            row["mean"] = mean
        if "rate" in requested:
            row["rate"] = mean
        if "standard_error" in requested:
            if not all(value in {0.0, 1.0} for value in values):
                raise ValueError("standard_error requires Bernoulli outcomes")
            row["standard_error"] = math.sqrt(mean * (1.0 - mean) / len(values))
        rows.append(row)
    return {
        "bins": _artifact(
            "BinnedOutcomeTable",
            {"rows": rows, "x_edges": x_edges, "y_edges": y_edges or None},
            step_id,
            "analyze_binned_outcomes",
            data=data,
        )
    }
