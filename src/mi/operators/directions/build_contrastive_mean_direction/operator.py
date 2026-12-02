from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.operators.shared import runtime as common
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors
from mi.operators.shared.directions import _direction_payload
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def build_contrastive_mean_direction(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), common._runtime(ctx, inputs)
    positive = _capture_vectors(
        ctx,
        inputs,
        data,
        params["component"],
        [int(params["layer"])],
        member=params["positive_member"],
        selector=params["tokens"],
    )
    negative = _capture_vectors(
        ctx,
        inputs,
        data,
        params["component"],
        [int(params["layer"])],
        member=params["negative_member"],
        selector=params["tokens"],
    )
    positive_vectors = torch.stack([row["vectors"].mean(0) for row in positive])
    negative_vectors = torch.stack([row["vectors"].mean(0) for row in negative])
    vector = positive_vectors.mean(0) - negative_vectors.mean(0)
    if params["normalization"] == "l2":
        vector = vector / vector.norm()
    payload = _direction_payload(
        vector,
        ctx=ctx,
        model=runtime.handle,
        component=params["component"],
        layer=int(params["layer"]),
        provenance={"kind": "paired_mean", "data_fingerprint": data.fingerprint},
    )
    if ctx.parallel_partial:
        payload["_parallel_positive_sum"] = positive_vectors.double().sum(0).tolist()
        payload["_parallel_negative_sum"] = negative_vectors.double().sum(0).tolist()
        payload["_parallel_count"] = len(positive_vectors)
    return {
        "direction": _artifact(
            "ResidualDirection",
            payload,
            step_id,
            "build_contrastive_mean_direction",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
