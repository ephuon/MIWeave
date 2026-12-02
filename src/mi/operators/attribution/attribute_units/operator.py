from __future__ import annotations

from typing import Any

from mi.core.artifacts import Artifact
from mi.models.coordinates import (
    ModelComponent,
)
from mi.operators.attribution._shared import _attribute_record_layer_scores
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.capture import _masked_record
from mi.operators.shared.inputs import _paper_dataset as _dataset
from mi.operators.shared.runtime import _model_scope
from mi.operators.shared.runtime import _paper_runtime as _runtime
from mi.runtime.context import ExecutionContext


def attribute_units(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    layer_values = params.get("layers", "all")
    layers = (
        list(range(runtime.num_layers))
        if layer_values == "all"
        else [int(value) for value in layer_values]
    )
    if any(layer < 0 or layer >= runtime.num_layers for layer in layers):
        raise ValueError("attribution layer is out of range")
    coordinate_component = ModelComponent.MLP_POST_ACTIVATION
    records = []
    with _model_scope(
        runtime,
        gradients=params.get("method", "integrated_gradients") == "integrated_gradients",
    ):
        for record in ctx.track(data.records, label="attribution", unit="records"):
            ids, attention_mask, mask_position, target_id = _masked_record(runtime, data, record)
            layer_scores, _, _ = _attribute_record_layer_scores(
                runtime,
                ids,
                attention_mask,
                mask_position,
                target_id,
                layers,
                params,
            )
            records.append(
                {
                    "record_id": record["id"],
                    "group_values": dict(record.get("_groups", {})),
                    "target_token_id": target_id,
                    "target_token_index": mask_position,
                    "layers": {layer: scores.tolist() for layer, scores in layer_scores.items()},
                }
            )
    payload = {
        "component": str(coordinate_component),
        "method": params.get("method", "integrated_gradients"),
        "objective": "target_probability",
        "model_fingerprint": runtime.handle.fingerprint,
        "group_dimensions": list(data.config.groups),
        "records": records,
    }
    return {
        "scores": _artifact(
            "UnitScores", payload, step_id, "attribute_units", runtime=runtime, data=data
        )
    }
