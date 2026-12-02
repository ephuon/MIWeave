from __future__ import annotations

import math
from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared import capture as common
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors, _layers
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def capture_attention_maps(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), common._runtime(ctx, inputs)
    layers = _layers(runtime, params["layers"])
    rows: list[dict[str, Any]] = []

    def serialize_logits(
        values: torch.Tensor, valid: torch.Tensor
    ) -> tuple[list[Any], list[Any]]:
        if values.ndim == 3:
            if valid.ndim == 2:
                valid = valid.unsqueeze(0).expand(values.shape[0], -1, -1)
        elif values.ndim == 2 and valid.ndim == 3:
            valid = valid[0]
        if values.shape != valid.shape:
            raise ValueError("attention logits and validity mask shapes do not match")
        if not torch.isfinite(values[valid]).all():
            raise ValueError("valid attention logits must be finite")
        serialized = values.tolist()
        validity = valid.tolist()

        def mask_invalid(value: Any, mask: Any) -> Any:
            if isinstance(mask, list):
                return [mask_invalid(item, flag) for item, flag in zip(value, mask, strict=True)]
            return value if mask else None

        return mask_invalid(serialized, validity), validity

    if runtime.handle.identity.backend == "toy":
        captures = _capture_vectors(ctx, inputs, data, "layer.input", layers)
        for row in captures:
            vectors = row["vectors"]
            logits = vectors @ vectors.T / math.sqrt(vectors.shape[-1])
            causal = torch.triu(torch.ones_like(logits, dtype=torch.bool), diagonal=1)
            masked_logits = logits.masked_fill(causal, -torch.inf)
            values = (
                logits
                if params["quantity"] == "logits"
                else torch.softmax(masked_logits, dim=-1)
            )
            values = values.unsqueeze(0)
            if params["head_reduction"] == "mean":
                values = values.mean(0)
            elif params["head_reduction"] == "max":
                values = values.max(0).values
            output_row = {
                "record_id": row["record_id"],
                "layer": row["layer"],
                "quantity": params["quantity"],
                "values": values.tolist(),
                "groups": row["groups"],
            }
            if params["quantity"] == "probabilities":
                output_row["source_dtype"] = str(values.dtype).removeprefix("torch.")
            if params["quantity"] == "logits":
                causal_valid = ~causal
                output_row["values"], output_row["valid_mask"] = serialize_logits(
                    values, causal_valid
                )
            rows.append(output_row)
    else:
        component = (
            ModelComponent.ATTENTION_LOGITS
            if params["quantity"] == "logits"
            else ModelComponent.ATTENTION_PROBABILITIES
        )
        coordinate = ModelCoordinate(component, layers[0])
        runtime.capabilities.require(coordinate)
        capture_mode = getattr(runtime.adapter, "attention_capture_mode", None)
        if not callable(capture_mode):
            raise ValueError("model adapter does not provide an attention capture context")
        with (
            capture_mode(coordinate) as captures,
            common._eval_mode(runtime),
            torch.inference_mode(),
        ):
            for record in data.records:
                layout = common._record_layout(data, record)
                ids, mask = common._layout_tensors(runtime, layout)
                output = runtime.forward(
                    ids,
                    attention_mask=mask,
                    output_attentions=params["quantity"] == "probabilities",
                )
                if params["quantity"] == "probabilities" and output.attentions is None:
                    raise ValueError("model did not return attention probabilities")
                for layer in layers:
                    valid: torch.Tensor | None = None
                    source_dtype: str | None = None
                    if params["quantity"] == "logits":
                        if not isinstance(captures, dict) or layer not in captures:
                            raise ValueError(
                                f"model did not capture attention logits for layer {layer}"
                            )
                        captured_values, captured_valid = captures[layer]
                        values = captured_values[0]
                        valid = captured_valid[0]
                    else:
                        source_dtype = str(output.attentions[layer].dtype).removeprefix("torch.")
                        values = output.attentions[layer][0].detach().float().cpu()
                    if params["head_reduction"] == "mean":
                        values = values.mean(0)
                        if valid is not None:
                            valid = valid.all(0)
                    elif params["head_reduction"] == "max":
                        values = values.max(0).values
                        if valid is not None:
                            valid = valid.all(0)
                    output_row = {
                        "record_id": record["id"],
                        "layer": layer,
                        "quantity": params["quantity"],
                        "values": values.tolist(),
                        "groups": record.get("_groups", {}),
                    }
                    if source_dtype is not None:
                        output_row["source_dtype"] = source_dtype
                    if valid is not None:
                        output_row["values"], output_row["valid_mask"] = serialize_logits(
                            values, valid
                        )
                    rows.append(output_row)
                if isinstance(captures, dict):
                    captures.clear()
    return {
        "maps": _artifact(
            "AttentionMapSet",
            {"rows": rows, "head_reduction": params["head_reduction"]},
            step_id,
            "capture_attention_maps",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
