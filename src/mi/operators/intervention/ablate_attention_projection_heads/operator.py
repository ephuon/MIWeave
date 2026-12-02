from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact, stable_digest
from mi.models.handle import clone_model
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.derived_models import _derived_model_artifact, _model
from mi.operators.shared.inputs import _payload
from mi.runtime.context import ExecutionContext


def ablate_attention_projection_heads(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    handle = _model(ctx, inputs)
    runtime = shared_runtime._runtime(ctx, inputs)
    selection = _payload(inputs["heads"])
    if selection.get("model_fingerprint") not in {None, handle.fingerprint}:
        raise ValueError("AttentionHeadSet model fingerprint does not match")
    cloned = clone_model(handle)
    raw_selected = [(int(item["layer"]), int(item["head"])) for item in selection.get("heads", [])]
    selected = set(raw_selected)
    if not selected:
        raise ValueError("AttentionHeadSet must not be empty")
    if len(raw_selected) != len(selected):
        raise ValueError("AttentionHeadSet contains duplicate coordinates")
    changed = []
    inventory: list[dict[str, Any]] = []
    for layer, head in sorted(selected):
        inventory.extend(
            runtime.attention_projection_inventory(layer, head, list(params["projections"]))
        )
    parameters = dict(cloned.named_parameters())
    applied: set[tuple[str, int, int, int]] = set()
    with torch.no_grad():
        for item in inventory:
            name = str(item["name"])
            if name not in parameters:
                raise ValueError(f"attention projection inventory parameter is missing: {name}")
            parameter = parameters[name]
            axis, start, stop = int(item["axis"]), int(item["start"]), int(item["stop"])
            key = (name, axis, start, stop)
            if key in applied:
                continue
            applied.add(key)
            if axis < 0 or axis >= parameter.ndim or not 0 <= start < stop <= parameter.shape[axis]:
                raise ValueError("attention projection inventory slice is invalid")
            index = [slice(None)] * parameter.ndim
            index[axis] = slice(start, stop)
            selected_block = parameter[tuple(index)]
            if params["mode"] == "zero":
                selected_block.zero_()
            elif params["mode"] == "scale":
                selected_block.mul_(float(params["scale_factor"]))
            else:
                width = stop - start
                if parameter.shape[axis] % width:
                    raise ValueError("projection rows cannot be partitioned into equal head blocks")
                moved = parameter.movedim(axis, 0)
                blocks = moved.reshape(parameter.shape[axis] // width, width, *moved.shape[1:])
                selected_block.copy_(blocks.mean(0).movedim(0, axis))
            changed.append(
                {
                    "name": name,
                    "axis": axis,
                    "start": start,
                    "stop": stop,
                    "projection": item.get("projection"),
                }
            )
    update = stable_digest(
        {
            "base": handle.fingerprint,
            "heads": sorted(selected),
            "projections": params["projections"],
            "mode": params["mode"],
            "scale_factor": params["scale_factor"],
            "changed": changed,
        }
    )
    derived = handle.clone_with_model(cloned, update)
    return {
        "model": _derived_model_artifact(
            ctx,
            derived,
            step_id,
            "ablate_attention_projection_heads",
            kind="attention_projection_ablation",
            provenance={
                "heads": sorted(selected),
                "projections": params["projections"],
                "changed": changed,
            },
        )
    }
