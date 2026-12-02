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


def fit_contrastive_centroid_directions(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), common._runtime(ctx, inputs)
    layers = _layers(runtime, params["layers"])
    selector = params.get("token_selector") or {"mode": "span", "field": params["span_field"]}
    if selector == "span_end":
        selector = {"mode": "span_end", "field": params["span_field"]}
    captures = _capture_vectors(
        ctx,
        inputs,
        data,
        params["component"],
        layers,
        selector=selector,
        native_token_mean=bool(params.get("native_token_mean", False)),
    )
    directions = []
    for layer in layers:
        positives = [
            row["vectors"].mean(0)
            for row in captures
            if row["layer"] == layer
            and row["record"].get(params["class_field"], row["groups"].get(params["class_field"]))
            == params["positive_value"]
        ]
        negatives = [
            row["vectors"].mean(0)
            for row in captures
            if row["layer"] == layer
            and row["record"].get(params["class_field"], row["groups"].get(params["class_field"]))
            == params["negative_value"]
        ]
        if not positives or not negatives:
            raise ValueError("centroid classes are missing")
        positive = torch.stack(positives).mean(0)
        negative = torch.stack(negatives).mean(0)
        vector = (
            positive - negative
            if params["direction"] == "positive_minus_negative"
            else negative - positive
        )
        item = _direction_payload(
            vector,
            ctx=ctx,
            model=runtime.handle,
            component=params["component"],
            layer=layer,
            provenance={"kind": "contrastive_centroids", "data_fingerprint": data.fingerprint},
        )
        item.update(
            {"positive_centroid": positive.tolist(), "negative_centroid": negative.tolist()}
        )
        directions.append(item)
    payload = {
        "directions": directions,
        "model_fingerprint": runtime.handle.fingerprint,
        "positive_value": params["positive_value"],
        "negative_value": params["negative_value"],
    }
    return {
        "centroids": _artifact(
            "ContrastiveCentroidDirectionSet",
            payload,
            step_id,
            "fit_contrastive_centroid_directions",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
