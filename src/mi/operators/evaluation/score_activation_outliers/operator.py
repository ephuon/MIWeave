from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.operators.shared import runtime as common
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors, _layers
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def score_activation_outliers(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), common._runtime(ctx, inputs)
    layers = _layers(runtime, params["layers"])
    rows = _capture_vectors(ctx, inputs, data, params["component"], layers, selector="all_valid")
    multiplier = float(
        params.get("relative_multiplier") or params.get("median_multiplier") or 1000.0
    )
    result: list[dict[str, Any]] = []
    for row in rows:
        if not torch.isfinite(row["vectors"]).all():
            raise ValueError("activation outlier inputs must be finite")
        values = row["vectors"].abs()
        baseline = values.median() if params["relative_baseline"] == "median" else values.mean()
        threshold = max(float(params["absolute_threshold"]), multiplier * float(baseline))
        flat = values.flatten()
        indices = torch.nonzero(flat >= threshold, as_tuple=False).flatten().tolist()
        indices.sort(key=lambda index: (-float(flat[index]), index))
        cap = min(int(params["top_k"]), int(params["max_outliers_per_record_layer"]))
        width = values.shape[-1]
        for index in indices[:cap]:
            result.append(
                {
                    "record_id": row["record_id"],
                    "layer": row["layer"],
                    "token_offset": index // width,
                    "feature": index % width,
                    "magnitude": float(flat[index]),
                    "baseline": float(baseline),
                    "threshold": threshold,
                    "groups": row["groups"],
                }
            )
    return {
        "outliers": _artifact(
            "ActivationOutlierTable",
            {"rows": result, "component": params["component"]},
            step_id,
            "score_activation_outliers",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
