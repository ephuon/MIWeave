from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.operators.shared import runtime as common
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors, _layers
from mi.operators.shared.directions import _direction_payload
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def fit_persona_directions(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), common._runtime(ctx, inputs)
    layers = _layers(runtime, params["layers"])
    positive = _capture_vectors(
        ctx,
        inputs,
        data,
        params["component"],
        layers,
        member=params["positive_member"],
        selector={"mode": "span", "field": params["positive_response_span_field"]},
    )
    negative = _capture_vectors(
        ctx,
        inputs,
        data,
        params["component"],
        layers,
        member=params["negative_member"],
        selector={"mode": "span", "field": params["negative_response_span_field"]},
    )
    directions = []
    for layer in layers:
        pos = torch.stack(
            [row["vectors"].mean(0) for row in positive if row["layer"] == layer]
        ).mean(0)
        neg = torch.stack(
            [row["vectors"].mean(0) for row in negative if row["layer"] == layer]
        ).mean(0)
        vector = pos - neg
        if params["normalization"] == "l2":
            vector = vector / vector.norm()
        directions.append(
            _direction_payload(
                vector,
                ctx=ctx,
                model=runtime.handle,
                component=params["component"],
                layer=layer,
                provenance={"kind": "persona_mean", "data_fingerprint": data.fingerprint},
            )
        )
    return {
        "directions": _artifact(
            "ResidualDirectionSet",
            {"directions": directions, "model_fingerprint": runtime.handle.fingerprint},
            step_id,
            "fit_persona_directions",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
