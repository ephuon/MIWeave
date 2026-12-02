from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch
import torch.nn.functional as F

from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.runtime.model_runtime import ModelRuntime


def _early_coordinates(depths: list[int], num_layers: int) -> dict[int, ModelCoordinate]:
    result: dict[int, ModelCoordinate] = {}
    for depth in depths:
        if depth < 0 or depth > num_layers:
            raise ValueError(f"early-exit depth is out of range: {depth}")
        result[depth] = (
            ModelCoordinate(ModelComponent.EMBEDDING_OUTPUT)
            if depth == 0
            else ModelCoordinate(ModelComponent.LAYER_OUTPUT, depth - 1)
        )
    return result


def _early_forward(
    runtime: ModelRuntime,
    input_ids: torch.Tensor,
    depths: list[int],
    *,
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any = None,
    use_cache: bool = False,
) -> tuple[Any, dict[int, torch.Tensor]]:
    coordinates = _early_coordinates(depths, runtime.num_layers)
    with ExitStack() as stack:
        slots = {
            depth: stack.enter_context(runtime.capture(coordinate))
            for depth, coordinate in coordinates.items()
        }
        result = runtime.forward(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
    captured: dict[int, torch.Tensor] = {}
    for depth, values in slots.items():
        if len(values) != 1:
            raise RuntimeError(f"early-exit depth {depth} produced {len(values)} captures")
        captured[depth] = values[0]
    return result, captured


def _js_divergence(
    mature_log: torch.Tensor, premature_log: torch.Tensor, *, reverse: bool
) -> torch.Tensor:
    mature = mature_log.exp()
    premature = premature_log.exp()
    mixture = 0.5 * (mature + premature)
    mixture_log = mixture.clamp_min(torch.finfo(mixture.dtype).tiny).log()
    if reverse:
        return 0.5 * (
            (mixture * (mixture_log - mature_log)).sum(-1)
            + (mixture * (mixture_log - premature_log)).sum(-1)
        )
    return 0.5 * (
        (mature * (mature_log - mixture_log)).sum(-1)
        + (premature * (premature_log - mixture_log)).sum(-1)
    )


def _dola_score_details(
    runtime: ModelRuntime,
    hidden: dict[int, torch.Tensor],
    *,
    mature_depth: int,
    premature_depths: list[int],
    selection: str,
    divergence: str,
    relative_top: float,
    implausible_score: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    mature_logits = runtime.intermediate_logits(hidden[mature_depth])
    if selection == "none":
        # The fixed DoLa baseline keeps the model's FP16 dtype through
        # log-softmax and sequence summation.  Promoting here changes the
        # reported likelihoods even when every model logit is identical.
        baseline_log = F.log_softmax(mature_logits, dim=-1)
        empty = torch.full(
            baseline_log.shape[:-1], -1, dtype=torch.long, device=baseline_log.device
        )
        return (
            baseline_log,
            empty,
            {
                "mature_logits": mature_logits.float(),
                "premature_logits": torch.empty(
                    (*mature_logits.shape[:-1], 0, mature_logits.shape[-1]),
                    dtype=torch.float32,
                    device=mature_logits.device,
                ),
                "jsd": torch.empty(
                    (*mature_logits.shape[:-1], 0),
                    dtype=torch.float32,
                    device=mature_logits.device,
                ),
                "apc_mask": torch.zeros_like(mature_logits, dtype=torch.bool),
            },
        )
    mature_log = F.log_softmax(mature_logits.float(), dim=-1)
    candidates = []
    candidate_logits = []
    divergences = []
    for depth in premature_depths:
        # The fixed DoLa fork projects outputs.hidden_states[depth] directly
        # through lm_head.  Only outputs.hidden_states[num_layers] has already
        # passed through the model's final norm; applying final norm to every
        # premature layer changes the method and its selected layer.
        logits = runtime.project_logits(hidden[depth]).float()
        premature_log = F.log_softmax(logits, dim=-1)
        candidate_logits.append(logits)
        candidates.append(premature_log)
        divergences.append(
            _js_divergence(
                mature_log,
                premature_log,
                reverse=divergence == "reverse_jsd",
            )
        )
    if selection == "fixed":
        chosen_index = torch.zeros(
            mature_log.shape[:-1], dtype=torch.long, device=mature_log.device
        )
    else:
        chosen_index = torch.stack(divergences, dim=-1).argmax(-1)
    stacked = torch.stack(candidates, dim=-2)
    gather_index = chosen_index[..., None, None].expand(*chosen_index.shape, 1, stacked.shape[-1])
    chosen = torch.gather(stacked, -2, gather_index).squeeze(-2)
    scores = mature_log - chosen
    apc_mask = torch.zeros_like(scores, dtype=torch.bool)
    if relative_top > 0:
        mature_probability = mature_log.exp()
        threshold = mature_probability.amax(-1, keepdim=True) * relative_top
        apc_mask = mature_probability < threshold
        scores = scores.masked_fill(apc_mask, implausible_score)
    depth_tensor = torch.tensor(premature_depths, device=chosen_index.device)
    return (
        scores,
        depth_tensor[chosen_index],
        {
            "mature_logits": mature_logits.float(),
            "premature_logits": torch.stack(candidate_logits, dim=-2),
            "jsd": torch.stack(divergences, dim=-1).float(),
            "apc_mask": apc_mask,
        },
    )


def _sample_contrast(
    scores: torch.Tensor,
    *,
    decoding: str,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    previous: list[int],
    generator: torch.Generator,
) -> int:
    value = scores.detach().float().cpu().clone()
    for token in set(previous):
        value[token] = (
            value[token] / repetition_penalty
            if value[token] > 0
            else value[token] * repetition_penalty
        )
    if decoding == "greedy":
        return int(value.argmax())
    value /= temperature
    if top_k > 0:
        keep = torch.topk(value, min(top_k, value.numel())).indices
        filtered = torch.full_like(value, -torch.inf)
        filtered[keep] = value[keep]
        value = filtered
    if top_p < 1:
        ordered, indices = torch.sort(value, descending=True)
        probabilities = torch.softmax(ordered, dim=-1)
        remove = probabilities.cumsum(-1) - probabilities > top_p
        ordered[remove] = -torch.inf
        filtered = torch.full_like(value, -torch.inf)
        filtered.scatter_(0, indices, ordered)
        value = filtered
    probabilities = torch.softmax(value, dim=-1)
    if not torch.isfinite(probabilities).all() or probabilities.sum() <= 0:
        raise ValueError("contrastive sampling produced an invalid distribution")
    return int(torch.multinomial(probabilities, 1, generator=generator))
