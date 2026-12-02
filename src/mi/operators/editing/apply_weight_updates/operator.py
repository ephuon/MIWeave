from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch

from mi.core.artifacts import Artifact, stable_digest
from mi.core.tensor_sidecars import (
    is_tensor_descriptor,
    load_tensor_sidecar,
)
from mi.models.coordinates import (
    ParameterCoordinate,
)
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.inputs import _unwrap
from mi.operators.shared.runtime import _model
from mi.runtime.context import ExecutionContext


def apply_weight_updates(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    del params
    handle = _model(ctx, inputs)
    payload = _unwrap(inputs["updates"])
    base = payload.get("base_model", payload.get("base_model_fingerprint"))
    if base != handle.fingerprint:
        raise ValueError("weight update base model fingerprint does not match")
    items = list(payload.get("items", payload.get("updates", [])))
    model = deepcopy(handle.model)
    if ctx.model_runtime is None:
        raise RuntimeError("weight updates require ModelRuntime")
    edited_handle = handle.clone_with_model(model, "pending")
    edited_runtime = ctx.model_runtime.with_handle(edited_handle)
    parameters = dict(model.named_parameters())
    prepared: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    for item in items:
        parameter_coordinate = item["parameter"]
        if isinstance(parameter_coordinate, str):
            # Compatibility for artifacts emitted before public parameter
            # coordinates were implemented.
            if parameter_coordinate not in parameters:
                raise ValueError(f"unknown model parameter: {parameter_coordinate}")
            parameter = parameters[parameter_coordinate]
        else:
            coordinate = ParameterCoordinate.from_value(parameter_coordinate)
            _, parameter = edited_runtime.resolve_parameter(coordinate)
        raw_delta = item["delta"]
        delta_value = (
            load_tensor_sidecar(raw_delta)
            if is_tensor_descriptor(raw_delta)
            else raw_delta
        )
        public_delta = torch.as_tensor(delta_value, dtype=parameter.dtype)
        if isinstance(parameter_coordinate, str):
            delta = public_delta
        else:
            coordinate = ParameterCoordinate.from_value(parameter_coordinate)
            delta = edited_runtime.public_delta_to_storage(coordinate, public_delta)
        declared_shape = item.get("shape")
        if declared_shape is not None and tuple(declared_shape) != tuple(
            public_delta.shape
        ):
            raise ValueError("declared weight update shape does not match delta")
        if delta.shape != parameter.shape:
            raise ValueError("weight update shape does not match parameter")
        if not torch.isfinite(delta).all():
            raise ValueError("weight update contains non-finite values")
        prepared.append((parameter, delta))
    with torch.no_grad():
        for parameter, delta in prepared:
            parameter.add_(delta.to(parameter.device))
    update_fingerprint = payload.get("fingerprint", stable_digest(payload))
    edited = handle.clone_with_model(model, update_fingerprint)
    return {
        "model": _artifact(
            "ModelHandle",
            edited,
            step_id,
            "apply_weight_updates",
            ctx=ctx,
            model=edited,
            cacheable=False,
        )
    }
