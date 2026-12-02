from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.inputs import _dataset
from mi.operators.shared.runtime import _eval_mode, _runtime
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime


def score_continuations(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    rows = []
    with _eval_mode(runtime), torch.inference_mode():
        for record in ctx.track(data.records, label="continuation_scoring", unit="records"):
            candidates = record.get("candidates")
            if isinstance(candidates, dict):
                names = list(candidates)
                surfaces = list(candidates.values())
            else:
                surfaces = list(candidates or [record.get("target", "")])
                names = [str(value) for value in surfaces]
            candidate_scores = [
                _candidate_score(ctx, runtime, str(record["input"]), str(candidate))
                for candidate in surfaces
            ]
            preferred_value = record.get("preferred_candidate", record.get("preferred_index", 0))
            preferred_index = (
                names.index(str(preferred_value))
                if isinstance(preferred_value, str) and str(preferred_value) in names
                else int(preferred_value)
            )
            winner = min(
                range(len(candidate_scores)),
                key=lambda index: candidate_scores[index]["mean_nll"],
            )
            margin = None
            if len(candidate_scores) == 2:
                alternative = 1 - preferred_index
                margin = (
                    candidate_scores[preferred_index]["geometric_mean_probability"]
                    - candidate_scores[alternative]["geometric_mean_probability"]
                )
            rows.append(
                {
                    "record_id": record["id"],
                    "scores": [
                        {"candidate": surface, **score}
                        for surface, score in zip(surfaces, candidate_scores, strict=True)
                    ],
                    "candidates": dict(zip(names, candidate_scores, strict=True)),
                    "preferred_index": preferred_index,
                    "preferred_candidate": names[preferred_index],
                    "preferred_success": winner == preferred_index,
                    "success": winner == preferred_index,
                    "probability_margin": margin,
                    "group_values": dict(record.get("_groups", {})),
                    "groups": dict(record.get("_groups", {})),
                }
            )
    return {
        "evaluation": _artifact(
            "ContinuationEvaluation",
            {"rows": rows},
            step_id,
            "score_continuations",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }


def _candidate_score(
    ctx: ExecutionContext,
    runtime: ModelRuntime,
    prefix: str,
    candidate: str,
) -> dict[str, Any]:
    prefix_ids = ctx.tokenizer.encode(prefix, add_special_tokens=False)
    joint_ids = ctx.tokenizer.encode(prefix + candidate, add_special_tokens=False)
    if joint_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("joint continuation encoding does not preserve the prefix tokenization")
    candidate_ids = joint_ids[len(prefix_ids) :]
    if not prefix_ids or not candidate_ids:
        raise ValueError("continuation scoring requires non-empty prefix and candidate")
    token_ids = [*prefix_ids, *candidate_ids]
    tensor = torch.tensor([token_ids], dtype=torch.long, device=runtime.device)
    result = runtime.forward(tensor, attention_mask=torch.ones_like(tensor))
    start = len(prefix_ids) - 1
    selected_logits = result.logits[0, start : len(token_ids) - 1]
    targets = tensor[0, len(prefix_ids) :]
    losses = F.cross_entropy(selected_logits, targets, reduction="none")
    nll = float(losses.mean())
    greedy_match = bool(torch.equal(selected_logits.argmax(dim=-1), targets))
    return {
        "token_ids": candidate_ids,
        "token_count": len(candidate_ids),
        "mean_nll": nll,
        "geometric_probability": math.exp(-nll),
        "geometric_mean_probability": math.exp(-nll),
        "greedy_match": greedy_match,
    }
