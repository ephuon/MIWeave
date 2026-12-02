from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact, stable_digest
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.capture import _capture_many, _coordinate, _record_layout
from mi.operators.shared.inputs import _dataset
from mi.operators.shared.runtime import _eval_mode, _runtime
from mi.runtime.context import ExecutionContext


def build_direction(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    if len(data.records) != 1 or not isinstance(data.records[0]["input"], dict):
        raise ValueError("build_direction requires exactly one paired record")
    record = data.records[0]
    positive = str(params["positive_member"])
    negative = str(params["negative_member"])
    component = str(params.get("component", "residual.pre"))
    coordinate = _coordinate(component, int(params["layer"]))
    layouts = [_record_layout(data, record, member=member) for member in (positive, negative)]
    ids = [list(layout.input_ids) for layout in layouts]
    alignment = str(params.get("alignment", "right_pad"))
    padding_token = params.get("padding_token")
    if alignment == "strict" and len(ids[0]) != len(ids[1]):
        raise ValueError("strict direction alignment requires equal token counts")
    if alignment == "right_pad":
        padding_token = padding_token or "space"
        if padding_token == "space":
            encoded_padding = ctx.tokenizer.encode(" ", add_special_tokens=False)
            if len(encoded_padding) != 1:
                raise ValueError("space padding must encode to exactly one token")
            padding_id = encoded_padding[0]
        else:
            padding_id = ctx.tokenizer.pad_token_id
        target_length = max(map(len, ids))
        ids = [value + [padding_id] * (target_length - len(value)) for value in ids]
    tensors = []
    with _eval_mode(runtime), torch.inference_mode():
        for token_ids in ids:
            input_ids = torch.tensor([token_ids], dtype=torch.long, device=runtime.device)
            mask = torch.ones_like(input_ids)
            tensors.append(_capture_many(runtime, input_ids, mask, [coordinate])[coordinate][0])
    if tensors[0].shape != tensors[1].shape:
        raise ValueError("paired activation shapes do not match after alignment")
    direction = (tensors[0] - tensors[1]).detach().float().cpu()
    if direction.ndim != 2 or direction.shape[0] == 0 or not torch.isfinite(direction).all():
        raise ValueError("direction must be a finite non-empty matrix")
    provenance = {
        "kind": "paired_prompt_difference",
        "data_fingerprint": data.fingerprint,
        "source_record_id": record["id"],
        "positive_member": positive,
        "negative_member": negative,
        "alignment": alignment,
        "padding_token": padding_token if alignment == "right_pad" else None,
    }
    identity = {
        "model_fingerprint": runtime.handle.fingerprint,
        "tokenizer_fingerprint": ctx.tokenizer.fingerprint,
        "source_component": coordinate.component.value,
        "source_layer": coordinate.layer,
        "sequence_length": direction.shape[0],
        "feature_dimension": direction.shape[1],
        "values": direction.tolist(),
        "provenance": provenance,
    }
    payload = {
        **identity,
        "direction_fingerprint": stable_digest(identity),
        "pair_token_ids": {
            positive: ids[0],
            negative: ids[1],
        },
        "positive_residual": tensors[0].detach().float().cpu().tolist(),
        "negative_residual": tensors[1].detach().float().cpu().tolist(),
        # Compatibility aliases used by pre-v1 Golden artifacts.
        "component": coordinate.component.value,
        "layer": coordinate.layer,
        "direction": direction.tolist(),
        "alignment": alignment,
    }
    return {
        "direction": _artifact(
            "ActivationDirection",
            payload,
            step_id,
            "build_direction",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
