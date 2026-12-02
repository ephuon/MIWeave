from __future__ import annotations

import math
from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.inputs import _payload
from mi.runtime.context import ExecutionContext


def _validate_probability_rows(values: torch.Tensor, item: dict[str, Any]) -> None:
    # Preserve the legacy allclose(atol=1e-6, rtol=1e-5) bound at a target of one.
    tolerance = 1e-6 + 1e-5
    if "source_dtype" in item:
        source_dtype = item["source_dtype"]
        dtypes = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "float64": torch.float64,
        }
        if not isinstance(source_dtype, str) or source_dtype not in dtypes:
            raise ValueError(f"unsupported attention probability source_dtype: {source_dtype!r}")
        if source_dtype in {"float16", "bfloat16"}:
            dtype = dtypes[source_dtype]
            if not torch.equal(values, values.to(dtype).to(torch.float64)):
                raise ValueError(
                    f"attention probabilities are not representable in declared {source_dtype} "
                    f"(record {item.get('record_id')!r}, layer {item.get('layer')})"
                )
            info = torch.finfo(dtype)
            unit_roundoff = info.eps / 2
            # Sum of rounding errors for a nonnegative normalized probability row:
            # relative normal rounding plus at most half a subnormal ULP per key.
            subnormal_error = values.shape[-1] * info.tiny * info.eps / 2
            tolerance += (1 + tolerance) * unit_roundoff + subnormal_error
    sums = values.sum(-1)
    if not torch.allclose(sums, torch.ones_like(sums), atol=tolerance, rtol=0):
        raise ValueError(
            "attention probability rows must sum to one "
            f"(record {item.get('record_id')!r}, layer {item.get('layer')})"
        )


def score_attention_outliers(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    maps = _payload(inputs["maps"])
    quantities = {row.get("quantity") for row in maps.get("rows", []) if row.get("quantity")}
    quantity = maps.get("quantity") or (next(iter(quantities)) if len(quantities) == 1 else None)
    if quantity != "probabilities":
        raise ValueError("score_attention_outliers requires attention probabilities")
    if maps.get("head_reduction", "none") != "none":
        raise ValueError("score_attention_outliers requires unreduced attention heads")
    rows = []
    for item in maps.get("rows", []):
        values = torch.tensor(item["values"], dtype=torch.float64)
        if values.ndim == 2:
            values = values.unsqueeze(0)
        if values.ndim != 3 or values.shape[-2] != values.shape[-1]:
            raise ValueError("attention probability maps must have head, query and key axes")
        if not torch.isfinite(values).all() or (values < 0).any():
            raise ValueError("attention probabilities must be finite and nonnegative")
        _validate_probability_rows(values, item)
        if params["head_aggregation"] == "mean_before_scoring":
            domains: list[tuple[int | str, torch.Tensor]] = [("aggregate", values.mean(0))]
        else:
            domains = [(head, values[head]) for head in range(values.shape[0])]
        reduced_domains: list[tuple[int | str, torch.Tensor]] = []
        for head, domain in domains:
            if params["query_reduction"] == "max":
                reduced = domain.max(dim=-2).values
            elif params["query_reduction"] == "sum":
                reduced = domain.sum(dim=-2)
            else:
                reduced = domain.mean(dim=-2)
            reduced_domains.append((head, reduced))
        if params["head_aggregation"] in {"mean", "max"}:
            stacked = torch.stack([value for _, value in reduced_domains])
            aggregate = (
                stacked.mean(0) if params["head_aggregation"] == "mean" else stacked.max(0).values
            )
            reduced_domains = [("aggregate", aggregate)]
        for head, reduced in reduced_domains:
            baseline = reduced.median() if params["key_baseline"] == "median" else reduced.mean()
            if params["threshold_rule"] in {"baseline_multiplier", "mean_multiplier"}:
                threshold = float(baseline) * float(params["threshold_multiplier"])
            else:
                threshold = float(params["sequence_fraction"]) * reduced.numel()
            compare = torch.ge if params["comparison"] == "ge" else torch.gt
            candidates = (
                torch.nonzero(compare(reduced, threshold), as_tuple=False).flatten().tolist()
            )
            candidates.sort(key=lambda index: (-float(reduced[index]), index))
            for key_index in candidates[: int(params["top_k_keys"])]:
                rows.append(
                    {
                        "record_id": item["record_id"],
                        "layer": item["layer"],
                        "head": head,
                        "key_index": key_index,
                        "score": float(reduced[key_index]),
                        "baseline": float(baseline),
                        "ratio": float(reduced[key_index] / baseline)
                        if float(baseline)
                        else math.inf,
                        "threshold": threshold,
                    }
                )
    return {
        "outliers": _artifact(
            "AttentionOutlierTable", {"rows": rows}, step_id, "score_attention_outliers"
        )
    }
