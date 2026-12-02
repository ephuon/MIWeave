from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import stable_digest
from mi.models.handle import ModelHandle
from mi.operators.shared.inputs import _payload
from mi.runtime.context import ExecutionContext


def _direction_values(value: Any, *, layer: int | None = None) -> torch.Tensor:
    payload = _payload(value)
    if isinstance(payload, dict) and "directions" in payload:
        candidates = payload["directions"]
        selected = next(
            (item for item in candidates if layer is None or int(item["layer"]) == layer),
            None,
        )
        if selected is None:
            raise ValueError(f"direction set has no direction for layer {layer}")
        payload = selected
    if isinstance(payload, dict):
        values = payload.get("values", payload.get("direction"))
    else:
        values = payload
    tensor = torch.as_tensor(values, dtype=torch.float64)
    if tensor.ndim == 2:
        tensor = tensor.mean(dim=0)
    if tensor.ndim != 1 or tensor.numel() == 0 or not torch.isfinite(tensor).all():
        raise ValueError("direction must be a finite non-empty vector")
    return tensor


def _direction_payload(
    values: torch.Tensor,
    *,
    ctx: ExecutionContext,
    model: ModelHandle,
    component: str,
    layer: int,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    vector = values.detach().float().cpu()
    if vector.ndim != 1 or not torch.isfinite(vector).all() or float(vector.norm()) == 0:
        raise ValueError("computed direction is zero or non-finite")
    identity = {
        "model_fingerprint": model.fingerprint,
        "tokenizer_fingerprint": ctx.tokenizer.fingerprint,
        "source_component": component,
        "source_layer": layer,
        "feature_dimension": vector.numel(),
        "values": vector.tolist(),
        "provenance": provenance,
    }
    return {
        **identity,
        "direction": identity["values"],
        "component": component,
        "layer": layer,
        "direction_fingerprint": stable_digest(identity),
    }
