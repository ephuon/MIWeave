from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch

from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared.capture import _tensor
from mi.runtime.model_runtime import ModelRuntime


def _attribute_record_layer_scores(
    runtime: ModelRuntime,
    ids: list[int],
    attention_mask: list[int],
    mask_position: int,
    target_id: int,
    layers: list[int],
    params: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    coordinates = {
        layer: ModelCoordinate(ModelComponent.MLP_POST_ACTIVATION, layer) for layer in layers
    }
    captured_by_layer: dict[int, list[torch.Tensor]] = {}
    with torch.no_grad(), ExitStack() as stack:
        for layer, coordinate in coordinates.items():
            captured_by_layer[layer] = stack.enter_context(runtime.capture(coordinate))
        baseline_result = runtime.forward(
            _tensor(runtime, ids),
            attention_mask=_tensor(runtime, attention_mask),
        )

    activations: dict[int, torch.Tensor] = {}
    for layer in layers:
        captured = captured_by_layer[layer]
        if len(captured) != 1:
            raise RuntimeError(f"capture produced {len(captured)} tensors for {coordinates[layer]}")
        activations[layer] = captured[0][0, mask_position]

    method = params.get("method", "integrated_gradients")
    layer_scores: dict[str, torch.Tensor] = {}
    for layer in layers:
        activation = activations[layer]
        if method == "activation":
            score = activation
        else:
            steps = int(params.get("steps") or 20)
            batch_size = int(params.get("integration_batch_size") or steps)
            rule = str(params.get("integration_rule") or "riemann_right")
            gradients: list[torch.Tensor] = []
            points = list(range(1, steps + 1) if rule == "riemann_right" else range(steps))
            for start in range(0, len(points), batch_size):
                chunk = points[start : start + batch_size]
                scaled = (
                    torch.stack([activation * (point / steps) for point in chunk])
                    .detach()
                    .requires_grad_(True)
                )

                def replace(
                    value: torch.Tensor,
                    mask_position: int = mask_position,
                    scaled: torch.Tensor = scaled,
                ) -> torch.Tensor:
                    candidate = value.clone()
                    candidate[:, mask_position, :] = scaled
                    return candidate

                with runtime.replace(coordinates[layer], replace):
                    input_ids = torch.tensor(
                        [ids for _ in chunk],
                        dtype=torch.long,
                        device=runtime.device,
                    )
                    repeated_attention_mask = torch.tensor(
                        [attention_mask for _ in chunk],
                        dtype=torch.long,
                        device=runtime.device,
                    )
                    logits = runtime.forward(
                        input_ids,
                        attention_mask=repeated_attention_mask,
                    ).logits[:, mask_position]
                probability = logits.softmax(-1)[:, target_id].sum()
                gradient = torch.autograd.grad(probability, scaled)[0]
                gradients.extend(value.detach() for value in gradient.unbind(0))
            score = activation * torch.stack(gradients).mean(0)
        if not torch.isfinite(score).all():
            raise ValueError("unit attribution produced non-finite scores")
        layer_scores[str(layer)] = score.detach().float().cpu()
    baseline_activations = {
        str(layer): activations[layer].detach().float().cpu() for layer in layers
    }
    target_logits = baseline_result.logits[0, mask_position].detach().float().cpu()
    return layer_scores, baseline_activations, target_logits
