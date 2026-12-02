from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.operators.shared import cast as cast_operators
from mi.operators.shared import runtime as common
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors
from mi.operators.shared.directions import _direction_payload
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def fit_contrastive_pca_direction(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), common._runtime(ctx, inputs)
    mode = params.get("numeric_mode", "canonical")
    if mode == "ibm_cast":
        direction, evidence = cast_operators.fit_direction(ctx, runtime, data, params)
        payload = _direction_payload(
            torch.from_numpy(direction),
            ctx=ctx,
            model=runtime.handle,
            component=params["component"],
            layer=params["layer"],
            provenance={
                "kind": "pairwise_pca",
                "data_fingerprint": data.fingerprint,
                "numeric_mode": mode,
                "pca_seed": ctx.seed,
            },
        )
        diagnostics = {
            "rows": [
                {
                    "layer": params["layer"],
                    "sample_count": len(data.records),
                    "explained_variance_ratio": evidence["explained_variance_ratio"]["values"][0],
                    "singular_value": evidence["singular_values"]["values"][0],
                }
            ],
            "repository_fit": evidence,
        }
        return {
            "direction": _artifact(
                "ResidualDirection",
                payload,
                step_id,
                "fit_contrastive_pca_direction",
                ctx=ctx,
                model=runtime.handle,
                data=data,
            ),
            "diagnostics": _artifact(
                "DirectionFitTable",
                diagnostics,
                step_id,
                "fit_contrastive_pca_direction",
                ctx=ctx,
                model=runtime.handle,
                data=data,
            ),
        }
    if mode != "canonical":
        raise ValueError("unsupported paired PCA numeric_mode")
    selector = params["tokens"]
    if selector == {"mode": "last_valid"}:
        selector = {"mode": "last"}
    elif selector == {"mode": "mean_valid"}:
        selector = {"mode": "all_valid"}
    positive = _capture_vectors(
        ctx,
        inputs,
        data,
        params["component"],
        [int(params["layer"])],
        member=params["positive_member"],
        selector=selector,
    )
    negative = _capture_vectors(
        ctx,
        inputs,
        data,
        params["component"],
        [int(params["layer"])],
        member=params["negative_member"],
        selector=selector,
    )
    positive_by_id = {str(row["record_id"]): row for row in positive}
    negative_by_id = {str(row["record_id"]): row for row in negative}
    if (
        len(positive_by_id) != len(positive)
        or len(negative_by_id) != len(negative)
        or set(positive_by_id) != set(negative_by_id)
    ):
        raise ValueError("paired PCA members have different or duplicate record IDs")
    positive_matrix = torch.stack(
        [positive_by_id[str(record["id"])]["vectors"].mean(0) for record in data.records]
    ).to(torch.float64)
    negative_matrix = torch.stack(
        [negative_by_id[str(record["id"])]["vectors"].mean(0) for record in data.records]
    ).to(torch.float64)
    differences = positive_matrix - negative_matrix
    # Canonical symmetric half-differences; not IBM's model-dtype operation order.
    matrix = torch.cat((differences / 2, -differences / 2), dim=0)
    if not torch.isfinite(matrix).all() or float(matrix.norm()) == 0.0:
        raise ValueError("paired PCA differences are zero or non-finite")
    _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    vector = vh[0]
    positive_larger = ((positive_matrix @ vector) > (negative_matrix @ vector)).sum()
    positive_smaller = ((positive_matrix @ vector) < (negative_matrix @ vector)).sum()
    if positive_smaller > positive_larger:
        vector = -vector
    explained = float(singular[0].square() / singular.square().sum().clamp_min(1e-30))
    payload = _direction_payload(
        vector,
        ctx=ctx,
        model=runtime.handle,
        component=params["component"],
        layer=int(params["layer"]),
        provenance={"kind": "pairwise_pca", "data_fingerprint": data.fingerprint},
    )
    if ctx.parallel_partial:
        payload["_parallel_differences"] = differences.tolist()
        payload["_parallel_record_ids"] = [record["id"] for record in data.records]
    diagnostics = {
        "rows": [
            {
                "layer": int(params["layer"]),
                "sample_count": len(data.records),
                "explained_variance_ratio": explained,
                "singular_value": float(singular[0]),
            }
        ]
    }
    return {
        "direction": _artifact(
            "ResidualDirection",
            payload,
            step_id,
            "fit_contrastive_pca_direction",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
        "diagnostics": _artifact(
            "DirectionFitTable",
            diagnostics,
            step_id,
            "fit_contrastive_pca_direction",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
    }
