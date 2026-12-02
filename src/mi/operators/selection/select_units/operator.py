from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.inputs import _paper_unwrap as _unwrap
from mi.runtime.context import ExecutionContext


def select_units(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    del ctx
    source = _unwrap(inputs["scores"])
    records = []
    for record in source["records"]:
        flattened = [
            (float(score), int(layer), neuron)
            for layer, scores in record["layers"].items()
            for neuron, score in enumerate(scores)
        ]
        if not flattened or any(not math.isfinite(item[0]) for item in flattened):
            raise ValueError("unit score table contains invalid scores")
        if params.get("top_k") is not None:
            selected = sorted(
                flattened,
                key=lambda item: (-item[0], item[1], item[2]),
            )[: int(params["top_k"])]
        else:
            maximum = max(item[0] for item in flattened)
            threshold = (
                float(params["threshold"])
                if params.get("threshold") is not None
                else float(params.get("threshold_ratio", 0.2)) * maximum
            )
            selected = [item for item in flattened if item[0] >= threshold]
        layers: dict[str, list[int]] = defaultdict(list)
        for _, layer, neuron in selected:
            layers[str(layer)].append(neuron)
        records.append(
            {
                "record_id": record["record_id"],
                "group_values": dict(record.get("group_values", {})),
                "layers": {layer: sorted(set(values)) for layer, values in layers.items()},
            }
        )
    payload = {
        "component": source["component"],
        "source_method": source.get("method"),
        "group_dimensions": source.get("group_dimensions", []),
        "records": records,
    }
    return {"selection": _artifact("Selection", payload, step_id, "select_units")}
