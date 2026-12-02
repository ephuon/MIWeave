from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact
from mi.operators.shared import runtime as common
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext


def score_centroid_contrast(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), common._runtime(ctx, inputs)
    centroids = _payload(inputs["centroids"])
    if centroids.get("model_fingerprint") != runtime.handle.fingerprint:
        raise ValueError("centroid set model fingerprint does not match")
    item = next(
        (value for value in centroids["directions"] if int(value["layer"]) == int(params["layer"])),
        None,
    )
    if item is None:
        raise ValueError("centroid set does not contain requested layer")
    positive = torch.tensor(item["positive_centroid"], dtype=torch.float64)
    negative = torch.tensor(item["negative_centroid"], dtype=torch.float64)
    if (
        positive.ndim != 1
        or negative.shape != positive.shape
        or not torch.isfinite(positive).all()
        or not torch.isfinite(negative).all()
        or float(positive.norm()) == 0
        or float(negative.norm()) == 0
    ):
        raise ValueError("centroids must be compatible finite nonzero vectors")
    selector = params.get("token_selector") or {"mode": "span", "field": params["span_field"]}
    if selector == "span_end":
        selector = {"mode": "span_end", "field": params["span_field"]}
    captures = _capture_vectors(
        ctx,
        inputs,
        data,
        params["component"],
        [int(params["layer"])],
        selector=selector,
        native_token_mean=bool(params.get("native_token_mean", False)),
    )
    rows = []
    for capture in captures:
        vector = capture["vectors"].mean(0).to(torch.float64)
        if vector.shape != positive.shape or not torch.isfinite(vector).all():
            raise ValueError("centroid capture has incompatible or non-finite features")
        positive_cosine = float(F.cosine_similarity(vector, positive, dim=0))
        negative_cosine = float(F.cosine_similarity(vector, negative, dim=0))
        contrast = positive_cosine - negative_cosine
        prediction = (
            params["positive_label"]
            if contrast >= float(params["threshold"])
            else params["negative_label"]
        )
        rows.append(
            {
                "record_id": capture["record_id"],
                "positive_cosine": positive_cosine,
                "negative_cosine": negative_cosine,
                "contrast": contrast,
                "prediction": prediction,
                "ground_truth": capture["record"].get(params.get("ground_truth_field"))
                if params.get("ground_truth_field")
                else None,
            }
        )
    return {
        "scores": _artifact(
            "CentroidContrastTable",
            {"rows": rows},
            step_id,
            "score_centroid_contrast",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
