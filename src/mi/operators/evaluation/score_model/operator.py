from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact
from mi.data.token_layout import TokenLayout
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.capture import _record_layout
from mi.operators.shared.inputs import _dataset
from mi.operators.shared.interventions import (
    _forward_with_plans,
    _plans,
    _resolve_direction_plan_tokens,
)
from mi.operators.shared.runtime import _eval_mode, _runtime
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime


def score_model(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    data, runtime, plans = _dataset(inputs), _runtime(ctx, inputs), _plans(inputs)
    rows: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    with _eval_mode(runtime), torch.inference_mode():
        for record in ctx.track(data.records, label="model_scoring", unit="records"):
            layout: TokenLayout | None = None
            if "text" in record:
                ids = ctx.tokenizer.encode(str(record["text"]), add_special_tokens=False)
            else:
                layout = _record_layout(data, record)
                ids = [
                    token
                    for token, attended in zip(layout.input_ids, layout.attention_mask, strict=True)
                    if attended
                ]
            resolved_plans = _resolve_direction_plan_tokens(plans, layout, phase="forward")
            with _reft_prompt_positions(runtime.model, layout):
                nll, token_losses = _sequence_nll(runtime, ids, resolved_plans)
            score_span = params.get("score_span_field")
            if score_span is not None:
                if layout is None:
                    raise ValueError("score_span_field requires a tokenized DatasetView layout")
                spans = layout.spans.get(str(score_span), ())
                if len(spans) != 1:
                    raise ValueError("score_span_field must resolve to exactly one token span")
                selected = [
                    token_losses[token_index - 1]
                    for token_index in range(spans[0].start, spans[0].end)
                    if token_index > 0
                ]
                if not selected:
                    raise ValueError("score_span_field contains no teacher-forced target tokens")
                nll = sum(selected) / len(selected)
            rows.append(
                {
                    "record_id": record["id"],
                    "mean_nll": nll,
                    "perplexity": math.exp(nll),
                    "group_values": dict(record.get("_groups", {})),
                }
            )
            token_rows.append({"record_id": record["id"], "nll": token_losses})
    outputs = {
        "scores": _artifact(
            "ScoreTable",
            {"rows": rows},
            step_id,
            "score_model",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
    if params.get("return_token_scores"):
        outputs["token_scores"] = _artifact(
            "TokenScoreTable",
            {"rows": token_rows},
            step_id,
            "score_model",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    return outputs


def _sequence_nll(
    runtime: ModelRuntime,
    token_ids: list[int],
    plans: list[dict[str, Any]],
) -> tuple[float, list[float]]:
    if len(token_ids) < 2:
        raise ValueError("teacher-forced scoring requires at least two tokens")
    tensor = torch.tensor([token_ids], dtype=torch.long, device=runtime.device)
    mask = torch.ones_like(tensor)
    result = _forward_with_plans(runtime, tensor, mask, plans)
    losses = F.cross_entropy(
        result.logits[:, :-1].float().reshape(-1, result.logits.shape[-1]),
        tensor[:, 1:].reshape(-1),
        reduction="none",
    )
    if not torch.isfinite(losses).all():
        raise ValueError("model scoring produced non-finite losses")
    return float(losses.mean()), losses.detach().float().cpu().tolist()


@contextmanager
def _reft_prompt_positions(model: Any, layout: TokenLayout | None) -> Iterator[None]:
    """Bind persistent LoReFT overlays to the declared prompt, never the completion tail."""
    if (
        layout is None
        or not hasattr(model, "reft_active_positions")
        or not hasattr(model, "layers")
    ):
        yield
        return
    spans = layout.spans.get("prompt_span", ())
    if len(spans) != 1:
        raise ValueError("LoReFT scoring requires exactly one prompt_span")
    prompt = spans[0]
    prefix_count = int(getattr(model, "prefix_count", 0))
    suffix_count = int(getattr(model, "suffix_count", 0))
    prefix = min(prefix_count, prompt.end - prompt.start)
    suffix = min(suffix_count, prompt.end - prompt.start)
    positions = list(range(prompt.start, prompt.start + prefix))
    suffix_start = max(prompt.start + prefix, prompt.end - suffix)
    positions.extend(range(suffix_start, prompt.end))
    previous = model.reft_active_positions
    model.reft_active_positions = {str(layer): positions for layer in model.layers}
    try:
        yield
    finally:
        model.reft_active_positions = previous
