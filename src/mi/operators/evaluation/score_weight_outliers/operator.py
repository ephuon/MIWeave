from __future__ import annotations

from typing import Any

import numpy as np

from mi.core.artifacts import Artifact
from mi.models.coordinates import ModelParameterComponent, ParameterCoordinate
from mi.operators.shared import runtime as common
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _layers
from mi.runtime.context import ExecutionContext


def score_weight_outliers(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    runtime = common._runtime(ctx, inputs)
    layers = _layers(runtime, params["layers"])
    rows = []
    for layer in layers:
        coordinate = ParameterCoordinate(ModelParameterComponent.MLP_OUTPUT_PROJECTION, layer)
        weight = runtime.public_weight(coordinate).detach().float().cpu().abs()
        if params["statistic"] in {"entry_absolute", "entry_relative"}:
            statistic = weight
        else:
            dimension = 0 if params["axis"] in {"input", "column"} else 1
            statistic = weight.max(dim=dimension).values
        baseline = float(statistic.mean()) + float(params["denominator_epsilon"])
        threshold = float(params["threshold_multiplier"]) * baseline
        flat = statistic.flatten()
        indices = sorted(range(flat.numel()), key=lambda index: (-float(flat[index]), index))
        cap = int(params["top_k_per_layer"])
        if params.get("max_outliers_per_layer") is not None:
            cap = min(cap, int(params["max_outliers_per_layer"]))
        for index in [index for index in indices if float(flat[index]) >= threshold][:cap]:
            coordinate_values = [int(value) for value in np.unravel_index(index, statistic.shape)]
            rows.append(
                {
                    "layer": layer,
                    "coordinate": coordinate_values,
                    "magnitude": float(flat[index]),
                    "baseline": baseline,
                    "threshold": threshold,
                }
            )
    return {
        "outliers": _artifact(
            "WeightOutlierTable",
            {"rows": rows, "parameter": params["parameter"]},
            step_id,
            "score_weight_outliers",
            ctx=ctx,
            model=runtime.handle,
        )
    }
