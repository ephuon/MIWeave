from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.models.coordinates import (
    ModelParameterComponent,
    ParameterCoordinate,
)
from mi.operators.shared import capture as common
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors, _layers
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def compute_cett_contributions(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), common._runtime(ctx, inputs)
    layers = _layers(runtime, params["layers"])
    captures = _capture_vectors(
        ctx, inputs, data, params["component"], layers, selector="all_valid"
    )
    rows = []
    for capture in captures:
        coordinate = ParameterCoordinate(
            ModelParameterComponent.MLP_OUTPUT_PROJECTION, int(capture["layer"])
        )
        weight = runtime.public_weight(coordinate).detach().float().cpu()
        magnitudes = weight.norm(dim=0)
        activations = (
            capture["vectors"].abs() if params["use_absolute_activation"] else capture["vectors"]
        )
        if not torch.isfinite(activations).all():
            raise ValueError("CETT activation features must be finite")
        contributions = activations * magnitudes
        denominator = (
            contributions.abs().sum(dim=-1, keepdim=True).clamp_min(float(params["epsilon"]))
        )
        normalized = contributions / denominator
        for position, vector in zip(capture["positions"], normalized, strict=True):
            rows.append(
                {
                    "record_id": capture["record_id"],
                    "layer": capture["layer"],
                    "token": position,
                    "values": vector.tolist(),
                    "groups": capture["groups"],
                }
            )
    return {
        "features": _artifact(
            "CETTFeatureTable",
            {"rows": rows, "component": params["component"], "regions": params["regions"]},
            step_id,
            "compute_cett_contributions",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
