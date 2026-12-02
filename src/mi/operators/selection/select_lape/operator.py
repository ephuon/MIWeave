from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact, stable_digest
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.inputs import _paper_unwrap as _unwrap
from mi.runtime.context import ExecutionContext


def _lape_quantile(values: torch.Tensor, rate: float) -> float:
    flattened = values.reshape(-1).to(dtype=torch.float32)
    if flattened.numel() == 0:
        raise ValueError("LAPE selection requires at least one activation frequency")
    position = max(1, min(flattened.numel(), round(flattened.numel() * rate)))
    return float(torch.sort(flattened).values[position - 1])


def select_lape(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    del ctx
    source = _unwrap(inputs["frequency"])
    dimensions = source.get("dimensions")
    if not isinstance(dimensions, list) or len(dimensions) != 3:
        raise ValueError("LAPE frequency must have [group, layer, neuron] dimensions")
    group_dimension = dimensions[0]
    if dimensions[1:] != ["layer", "neuron"] or not isinstance(group_dimension, str):
        raise ValueError("LAPE frequency must have [group, layer, neuron] dimensions")

    coordinates = source.get("coordinates")
    if not isinstance(coordinates, dict):
        raise ValueError("LAPE frequency coordinates are missing")
    groups = list(coordinates.get(group_dimension, []))
    layers = list(coordinates.get("layer", []))
    neurons = list(coordinates.get("neuron", []))
    if len(groups) < 2:
        raise ValueError("LAPE selection requires at least two groups")
    if (
        len({(type(value).__name__, repr(value)) for value in groups}) != len(groups)
        or len(set(layers)) != len(layers)
        or len(set(neurons)) != len(neurons)
    ):
        raise ValueError("LAPE frequency coordinates must be unique")
    if not layers or not neurons:
        raise ValueError("LAPE frequency layer and neuron coordinates must not be empty")

    try:
        values = torch.tensor(source.get("values"), dtype=torch.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("LAPE frequency values must be a rectangular numeric tensor") from error
    expected_shape = (len(groups), len(layers), len(neurons))
    if tuple(values.shape) != expected_shape:
        raise ValueError(
            f"LAPE frequency shape mismatch: expected {expected_shape}, "
            f"observed {tuple(values.shape)}"
        )
    if not torch.isfinite(values).all() or bool(((values < 0) | (values > 1)).any()):
        raise ValueError("LAPE activation frequencies must be finite values in [0, 1]")

    totals = values.sum(dim=0, keepdim=True)
    probabilities = torch.where(
        totals > 0,
        values / totals.clamp_min(torch.finfo(values.dtype).tiny),
        0,
    )
    entropy = torch.where(
        probabilities > 0,
        -(probabilities * probabilities.clamp_min(torch.finfo(values.dtype).tiny).log()),
        0,
    ).sum(dim=0)

    filter_rate = float(params.get("filter_rate", 0.95))
    top_rate = float(params.get("top_rate", 0.01))
    activation_bar_ratio = float(params.get("activation_bar_ratio", 0.95))
    filter_threshold = _lape_quantile(values, filter_rate)
    assignment_threshold = _lape_quantile(values, activation_bar_ratio)
    candidate_mask = (values > filter_threshold).any(dim=0)
    target_count = round(len(layers) * len(neurons) * top_rate)
    ranked_entropy = entropy.masked_fill(~candidate_mask, torch.inf)
    _, flat_indices = ranked_entropy.flatten().topk(target_count, largest=False)
    selected = [
        (int(index) // len(neurons), int(index) % len(neurons)) for index in flat_indices.tolist()
    ]

    grouped: dict[Any, dict[str, list[int]]] = {
        group: {str(int(layer)): [] for layer in layers} for group in groups
    }
    for layer_index, neuron_index in selected:
        for group_index, group in enumerate(groups):
            if float(values[group_index, layer_index, neuron_index]) > assignment_threshold:
                grouped[group][str(int(layers[layer_index]))].append(int(neurons[neuron_index]))
    for per_layer in grouped.values():
        for indices in per_layer.values():
            indices.sort()

    identity = {
        "frequency": source.get("scores_fingerprint"),
        "filter_rate": filter_rate,
        "top_rate": top_rate,
        "activation_bar_ratio": activation_bar_ratio,
        "filter_threshold": filter_threshold,
        "assignment_threshold": assignment_threshold,
        "groups": grouped,
    }
    payload = {
        "selection_fingerprint": stable_digest(identity),
        "frequency_fingerprint": source.get("scores_fingerprint"),
        "model_fingerprint": source.get("model_fingerprint"),
        "data_fingerprint": source.get("data_fingerprint"),
        "tokenizer_fingerprint": source.get("tokenizer_fingerprint"),
        "component": source.get("component"),
        "activation_threshold": source.get("activation_threshold"),
        "group_dimension": group_dimension,
        "groups": grouped,
        "filter_rate": filter_rate,
        "top_rate": top_rate,
        "activation_bar_ratio": activation_bar_ratio,
        "filter_threshold": filter_threshold,
        "assignment_threshold": assignment_threshold,
        "selected_coordinate_count": len(selected),
    }
    return {"selection": _artifact("Selection", payload, step_id, "select_lape")}
