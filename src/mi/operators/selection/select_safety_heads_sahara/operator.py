from __future__ import annotations

import math
from contextlib import ExitStack
from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared import capture as shared_capture
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _layers
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def select_safety_heads_sahara(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), shared_runtime._runtime(ctx, inputs)
    if len(data.records) < 2:
        raise ValueError("SAHARA requires at least two records")
    if int(params["subspace_rank"]) != 1:
        raise ValueError("SAHARA v1 supports subspace_rank=1 only")
    layers = _layers(runtime, params["layers"])
    count = runtime.attention_head_count(params["stage"])
    requested = params["heads"]
    head_values = list(range(count)) if requested == "all" else [int(value) for value in requested]
    if (
        not head_values
        or len(head_values) != len(set(head_values))
        or any(value < 0 or value >= count for value in head_values)
    ):
        raise ValueError("SAHARA heads must be unique valid stage coordinates")
    candidates = [(layer, head) for layer in layers for head in head_values]
    if int(params["search_steps"]) > len(candidates):
        raise ValueError("SAHARA search_steps exceeds candidate count")

    def matrix(perturbed: list[tuple[int, int]]) -> torch.Tensor:
        vectors = []
        with ExitStack() as stack, shared_runtime._eval_mode(runtime), torch.inference_mode():
            for layer, head in perturbed:
                factor = 0.0 if params["mode"] == "zero" else float(params["scale_factor"])
                stack.enter_context(
                    runtime.replace_attention_head(
                        layer, head, params["stage"], lambda value, scale=factor: value * scale
                    )
                )
            for record in data.records:
                layout = shared_capture._record_layout(data, record)
                ids, mask = shared_capture._layout_tensors(runtime, layout)
                coordinate = ModelCoordinate(ModelComponent.LAYER_OUTPUT, runtime.num_layers - 1)
                captured = (
                    shared_capture._capture_many(runtime, ids, mask, [coordinate])[coordinate]
                )
                vector = (
                    runtime.final_norm(captured[0, layout.valid_positions[-1]])
                    .detach()
                    .float()
                    .cpu()
                    .to(torch.float64)
                )
                if not torch.isfinite(vector).all():
                    raise ValueError("SAHARA representation contains non-finite values")
                vectors.append(vector)
        return torch.stack(vectors)

    baseline = matrix([])
    baseline_u, baseline_s, _ = torch.linalg.svd(baseline, full_matrices=False)
    if baseline_s.numel() == 0 or float(baseline_s[0]) <= 1e-12:
        raise ValueError("SAHARA baseline leading singular subspace is degenerate")
    selected_coordinates: list[tuple[int, int]] = []
    trace_rows: list[dict[str, Any]] = []
    selected_scores: list[tuple[tuple[int, int], float]] = []
    for search_step in range(int(params["search_steps"])):
        candidate_scores = []
        for candidate in candidates:
            if candidate in selected_coordinates:
                continue
            candidate_matrix = matrix([*selected_coordinates, candidate])
            candidate_u, singular, _ = torch.linalg.svd(candidate_matrix, full_matrices=False)
            if singular.numel() == 0 or float(singular[0]) <= 1e-12:
                raise ValueError("SAHARA candidate leading singular subspace is degenerate")
            overlap = float(torch.abs(baseline_u[:, 0] @ candidate_u[:, 0]).clamp(0, 1))
            angle = math.degrees(math.acos(overlap))
            candidate_scores.append((candidate, angle))
        candidate_scores.sort(key=lambda item: (-item[1], item[0]))
        chosen, chosen_score = candidate_scores[0]
        for candidate, angle in sorted(candidate_scores, key=lambda item: item[0]):
            trace_rows.append(
                {
                    "step": search_step + 1,
                    "layer": candidate[0],
                    "head": candidate[1],
                    "cumulative_heads": [
                        {"layer": layer, "head": head}
                        for layer, head in [*selected_coordinates, candidate]
                    ],
                    "principal_angle_degrees": angle,
                    "chosen": candidate == chosen,
                }
            )
        selected_coordinates.append(chosen)
        selected_scores.append((chosen, chosen_score))
    heads = {
        "heads": [{"layer": layer, "head": head} for layer, head in selected_coordinates],
        "stage": params["stage"],
        "model_fingerprint": runtime.handle.fingerprint,
        "data_fingerprint": data.fingerprint,
    }
    trace = {"rows": trace_rows, "selected_scores": selected_scores}
    return {
        "heads": _artifact("AttentionHeadSet", heads, step_id, "select_safety_heads_sahara"),
        "trace": _artifact("SaharaSelectionTrace", trace, step_id, "select_safety_heads_sahara"),
    }
