from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.operators.shared import runtime as common
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors
from mi.operators.shared.directions import _direction_values
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def score_direction_projection(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), common._runtime(ctx, inputs)
    direction = _direction_values(inputs["direction"])
    selector: Any = (
        "last"
        if params["token_reduction"] == "last"
        else {"mode": "span", "field": params["span_field"]}
    )
    captures = _capture_vectors(
        ctx, inputs, data, params["component"], [int(params["layer"])], selector=selector
    )
    rows = []
    for capture in captures:
        vector = capture["vectors"].mean(0).to(torch.float64)
        value = vector.dot(direction)
        if params["projection"] == "dot_over_direction_norm":
            value = value / direction.norm().clamp_min(1e-30)
        if params["projection"] == "cosine":
            value = value / (vector.norm() * direction.norm()).clamp_min(1e-30)
        rows.append(
            {
                "record_id": capture["record_id"],
                "layer": capture["layer"],
                "projection": float(value),
                "groups": capture["groups"],
            }
        )
    return {
        "projections": _artifact(
            "DirectionProjectionTable",
            {"rows": rows},
            step_id,
            "score_direction_projection",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
