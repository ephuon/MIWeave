from __future__ import annotations

from typing import Any

import torch

from mi.models.coordinates import (
    ModelComponent,
)
from mi.operators.shared.inputs import _paper_unwrap as _unwrap
from mi.runtime.model_runtime import ModelRuntime


def _templates(inputs: dict[str, Any], *, many: bool = False) -> list[list[str]]:
    value = inputs.get("contexts")
    if value is None:
        return [["{input}"]]
    values = value if isinstance(value, list) else [value]
    groups: list[list[str]] = []
    for item in values:
        payload = _unwrap(item)
        templates = payload.get("templates") if isinstance(payload, dict) else None
        if not isinstance(templates, list) or not templates:
            raise ValueError("context asset must contain templates")
        if any(
            not isinstance(template, str) or template.count("{input}") != 1
            for template in templates
        ):
            raise ValueError("each context template must contain {input} exactly once")
        groups.append(list(templates))
    if not many and len(groups) != 1:
        return [[template for group in groups for template in group]]
    return groups


def _moment_payload(value: Any) -> dict[str, Any]:
    payload = _unwrap(value)
    if not isinstance(payload, dict):
        raise TypeError("activation moment must be an object")
    return payload


def _linear_solve_dtype(runtime: ModelRuntime) -> torch.dtype:
    return torch.float32 if runtime.device.type == "npu" else torch.float64


def _validate_moment(payload: dict[str, Any], runtime: ModelRuntime, layer: int) -> torch.Tensor:
    fingerprint = payload.get("model_fingerprint", payload.get("base_model"))
    if fingerprint is not None:
        if fingerprint != runtime.handle.fingerprint:
            raise ValueError("moment model fingerprint does not match")
    elif payload.get("model_revision") != runtime.handle.identity.revision:
        raise ValueError("moment model revision does not match")
    if payload.get("component") != str(ModelComponent.MLP_POST_ACTIVATION):
        raise ValueError("moment component must be mlp.post_activation")
    if int(payload.get("layer", -1)) != layer:
        raise ValueError("moment layer does not match update layer")
    matrix = torch.as_tensor(
        payload.get("matrix"), dtype=_linear_solve_dtype(runtime), device=runtime.device
    )
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("moment matrix must be square")
    if not torch.isfinite(matrix).all() or not torch.allclose(matrix, matrix.T, atol=1e-6):
        raise ValueError("moment matrix must be finite and symmetric")
    return matrix
