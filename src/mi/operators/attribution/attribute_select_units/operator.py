from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.core.tensor_sidecars import save_tensor_sidecar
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


def attribute_select_units(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    """Run attribution and immediately retain only threshold-selected coordinates.

    This is mathematically equivalent to ``attribute_units`` followed by
    ``select_units(threshold_ratio=...)`` while keeping memory proportional to the
    sparse selection rather than to every dense neuron score in the dataset.
    """
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    layer_values = params.get("layers", "all")
    layers = (
        list(range(runtime.num_layers))
        if layer_values == "all"
        else [int(value) for value in layer_values]
    )
    if any(layer < 0 or layer >= runtime.num_layers for layer in layers):
        raise ValueError("attribution layer is out of range")
    threshold_ratio = float(params["threshold_ratio"])
    records = []
    dense_scores: list[torch.Tensor] = []
    baseline_activations: list[torch.Tensor] = []
    target_logits: list[torch.Tensor] = []
    diagnostic_rows: list[dict[str, Any]] = []
    with _model_scope(
        runtime,
        gradients=params.get("method", "integrated_gradients") == "integrated_gradients",
    ):
        for record in ctx.track(data.records, label="attribution_and_selection", unit="records"):
            ids, attention_mask, mask_position, target_id = _masked_record(runtime, data, record)
            layer_scores, record_activations, record_logits = _attribute_record_layer_scores(
                runtime,
                ids,
                attention_mask,
                mask_position,
                target_id,
                layers,
                params,
            )
            if bool(params.get("emit_diagnostics", False)):
                dense_scores.append(torch.stack([layer_scores[str(layer)] for layer in layers]))
                baseline_activations.append(
                    torch.stack([record_activations[str(layer)] for layer in layers])
                )
                target_logits.append(record_logits)
                diagnostic_rows.append(
                    {
                        "record_id": record["id"],
                        "group_values": dict(record.get("_groups", {})),
                        "target_token_id": target_id,
                        "target_token_index": mask_position,
                        "layers": layers,
                    }
                )
            maximum = max(float(scores.max().item()) for scores in layer_scores.values())
            threshold = threshold_ratio * maximum
            selected_layers: dict[str, list[int]] = {}
            for layer, scores in layer_scores.items():
                indices = torch.nonzero(scores >= threshold, as_tuple=False).flatten()
                if indices.numel():
                    selected_layers[layer] = indices.tolist()
            records.append(
                {
                    "record_id": record["id"],
                    "group_values": dict(record.get("_groups", {})),
                    "layers": selected_layers,
                }
            )
    payload = {
        "component": str(ModelComponent.MLP_POST_ACTIVATION),
        "source_method": params.get("method", "integrated_gradients"),
        "group_dimensions": list(data.config.groups),
        "records": records,
    }
    outputs = {
        "selection": _artifact(
            "Selection",
            payload,
            step_id,
            "attribute_select_units",
            runtime=runtime,
            data=data,
        )
    }
    if bool(params.get("emit_diagnostics", False)):
        outputs["diagnostics"] = _artifact(
            "AttributionDiagnostics",
            {
                "component": str(ModelComponent.MLP_POST_ACTIVATION),
                "method": params.get("method", "integrated_gradients"),
                "integration_rule": params.get("integration_rule"),
                "row_index": diagnostic_rows,
                "scores": save_tensor_sidecar(ctx, torch.stack(dense_scores), dtype="float32"),
                "base_activations": save_tensor_sidecar(
                    ctx, torch.stack(baseline_activations), dtype="float32"
                ),
                "target_logits": save_tensor_sidecar(
                    ctx, torch.stack(target_logits), dtype="float32"
                ),
            },
            step_id,
            "attribute_select_units",
            runtime=runtime,
            data=data,
        )
    return outputs
