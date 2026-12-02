from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from typing import Any

import torch

from mi.core.artifacts import Artifact, stable_digest
from mi.data.token_layout import TokenLayout
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.inputs import _paper_dataset as _dataset
from mi.operators.shared.runtime import _model_scope
from mi.operators.shared.runtime import _paper_runtime as _runtime
from mi.runtime.context import ExecutionContext


def compute_activation_frequency(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    group_by = str(params["group_by"])
    if group_by not in data.config.groups:
        raise ValueError("activation frequency group_by is absent from dataset groups")
    component = ModelComponent(str(params["component"]))
    layer_values = params.get("layers", "all")
    layers = (
        list(range(runtime.num_layers))
        if layer_values == "all"
        else ([int(layer_values)] if isinstance(layer_values, int) else list(layer_values))
    )
    threshold = float(
        params.get(
            "activation_threshold",
            (params.get("condition") or {}).get("value", 0.0),
        )
        or 0.0
    )
    counts: dict[Any, dict[int, torch.Tensor]] = {}
    totals: Counter[Any] = Counter()
    group_order: list[Any] = []
    with _model_scope(runtime), torch.inference_mode():
        for record in ctx.track(data.records, label="activation_frequency", unit="records"):
            group = record.get("_groups", {}).get(group_by)
            if group is None:
                raise ValueError("activation frequency record has no group value")
            if group not in counts:
                counts[group] = {}
                group_order.append(group)
            layouts = data.layouts.get(record["id"])
            if not isinstance(layouts, tuple) or len(layouts) != 1:
                raise ValueError("activation-frequency input requires exactly one tokenized chunk")
            layout = layouts[0]
            if not isinstance(layout, TokenLayout):
                raise TypeError("activation-frequency dataset layout is not a TokenLayout")
            ids = torch.tensor([layout.input_ids], dtype=torch.long, device=runtime.device)
            attention_mask = torch.tensor(
                [layout.attention_mask], dtype=torch.long, device=runtime.device
            )
            coordinates = [ModelCoordinate(component, layer) for layer in layers]
            with ExitStack() as stack:
                slots = {
                    layer: stack.enter_context(runtime.capture(coordinate))
                    for layer, coordinate in zip(layers, coordinates, strict=True)
                }
                runtime.forward(ids, attention_mask=attention_mask)
            remaining = params.get("max_tokens_per_group")
            valid_positions = torch.nonzero(
                attention_mask[0].to(dtype=torch.bool), as_tuple=False
            ).flatten()
            if remaining is not None:
                valid_positions = valid_positions[: max(0, int(remaining) - totals[group])]
            usable = int(valid_positions.numel())
            if usable <= 0:
                continue
            for layer in layers:
                if len(slots[layer]) != 1:
                    raise RuntimeError("activation frequency capture count mismatch")
                activation = slots[layer][0][0].index_select(
                    0, valid_positions.to(slots[layer][0].device)
                )
                active = (activation.float() > threshold).sum(0).cpu()
                counts[group][layer] = counts[group].get(layer, torch.zeros_like(active)) + active
            totals[group] += usable
    if any(totals[group] <= 0 for group in group_order):
        raise ValueError("each activation-frequency group requires at least one valid token")
    neuron_count = len(next(iter(next(iter(counts.values())).values())))
    values = [
        [(counts[group][layer].float() / totals[group]).tolist() for layer in layers]
        for group in group_order
    ]
    identity = {
        "model": runtime.handle.fingerprint,
        "data": data.fingerprint,
        "tokenizer": runtime.tokenizer.fingerprint,
        "component": component.value,
        "threshold": threshold,
        "groups": group_order,
        "layers": layers,
        "values": values,
    }
    payload: dict[str, Any] = {
        "scores_fingerprint": stable_digest(identity),
        "model_fingerprint": runtime.handle.fingerprint,
        "data_fingerprint": data.fingerprint,
        "tokenizer_fingerprint": runtime.tokenizer.fingerprint,
        "component": component.value,
        "activation_threshold": threshold,
        "dimensions": [group_by, "layer", "neuron"],
        "coordinates": {
            group_by: group_order,
            "layer": layers,
            "neuron": list(range(neuron_count)),
        },
        "values": values,
        "token_counts": dict(totals),
    }
    if ctx.parallel is not None:
        payload["_parallel_activation_counts"] = [
            {
                "group": group,
                "token_count": totals[group],
                "layers": {str(layer): counts[group][layer].tolist() for layer in layers},
            }
            for group in group_order
        ]
    return {
        "frequency": _artifact(
            "GroupedNeuronScores",
            payload,
            step_id,
            "compute_activation_frequency",
            runtime=runtime,
            data=data,
        )
    }
