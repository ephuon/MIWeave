from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact, stable_digest
from mi.models.handle import clone_model
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.derived_models import _derived_model_artifact, _model
from mi.operators.shared.directions import _direction_values
from mi.operators.shared.inputs import _payload
from mi.runtime.context import ExecutionContext


def orthogonalize_residual_writers(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    handle = _model(ctx, inputs)
    runtime = shared_runtime._runtime(ctx, inputs)
    direction_payload = _payload(inputs["direction"])
    if direction_payload.get("model_fingerprint") != handle.fingerprint:
        raise ValueError("orthogonalization direction model fingerprint does not match")
    if direction_payload.get("tokenizer_fingerprint") != ctx.tokenizer.fingerprint:
        raise ValueError("orthogonalization direction tokenizer fingerprint does not match")
    direction = _direction_values(inputs["direction"])
    if float(direction.norm()) == 0:
        raise ValueError("orthogonalization direction must be nonzero")
    unit = direction / direction.norm()
    projection_unit = unit.to(device="cpu", dtype=torch.float64)
    cloned = clone_model(handle)
    hidden = unit.numel()
    inventory = runtime.residual_writer_inventory()
    if not inventory:
        raise ValueError("adapter could not prove a residual-writer inventory")
    parameters = dict(cloned.named_parameters())
    changed: list[dict[str, Any]] = []
    with torch.no_grad():
        for item in inventory:
            name, axis = str(item["name"]), int(item["axis"])
            if name not in parameters:
                raise ValueError(f"residual-writer inventory parameter is missing: {name}")
            parameter = parameters[name]
            if axis < 0 or axis >= parameter.ndim or parameter.shape[axis] != hidden:
                raise ValueError("residual-writer inventory has an incompatible residual axis")
            value = parameter.detach().to(device="cpu", dtype=torch.float64).movedim(axis, -1)
            projection = torch.einsum("...d,d->...", value, projection_unit)
            projected = value - projection.unsqueeze(-1) * projection_unit
            parameter.copy_(
                projected.movedim(-1, axis).to(device=parameter.device, dtype=parameter.dtype)
            )
            changed.append({"name": name, "residual_axis": axis})
    update = stable_digest(
        {
            "base": handle.fingerprint,
            "direction": _payload(inputs["direction"]),
            "writers": changed,
            "algorithm": "orthogonalize-v1",
        }
    )
    derived = handle.clone_with_model(cloned, update)
    return {
        "model": _derived_model_artifact(
            ctx,
            derived,
            step_id,
            "orthogonalize_residual_writers",
            kind="residual_writer_orthogonalization",
            provenance={
                "writers": changed,
                "direction_fingerprint": getattr(inputs["direction"], "fingerprint", None),
            },
        )
    }
