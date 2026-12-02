from __future__ import annotations

import math
from collections import Counter
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact
from mi.core.tensor_sidecars import save_tensor_sidecar
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.capture import (
    _continuation_ids,
    _tensor,
)
from mi.operators.shared.generation import _dola_score_details, _early_forward, _sample_contrast
from mi.operators.shared.inputs import _paper_dataset as _dataset
from mi.operators.shared.runtime import _model_scope
from mi.operators.shared.runtime import _paper_runtime as _runtime
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime


def _dola_scores(
    runtime: ModelRuntime,
    hidden: dict[int, torch.Tensor],
    *,
    mature_depth: int,
    premature_depths: list[int],
    selection: str,
    divergence: str,
    relative_top: float,
    implausible_score: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores, chosen, _ = _dola_score_details(
        runtime,
        hidden,
        mature_depth=mature_depth,
        premature_depths=premature_depths,
        selection=selection,
        divergence=divergence,
        relative_top=relative_top,
        implausible_score=implausible_score,
    )
    return scores, chosen


def dola_decode(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    if not runtime.capabilities.supports_intermediate_logits:
        raise ValueError("DoLa requires intermediate-logit support")
    task = str(params["task"])
    selection = str(params["selection"])
    premature = [int(value) for value in params.get("premature_layers", [])]
    mature = (
        runtime.num_layers
        if params.get("mature_layer", "final") == "final"
        else int(params["mature_layer"])
    )
    if any(depth >= mature for depth in premature):
        raise ValueError("premature layers must be strictly earlier than mature layer")
    depths = list(dict.fromkeys([mature, *premature]))
    relative_top = float(params.get("relative_top", 0.1))
    default_implausible = -math.inf if task == "generate" else -1000.0
    configured = params.get("implausible_score")
    implausible = (
        default_implausible
        if configured is None or configured == "negative_infinity"
        else float(configured)
    )
    rows: list[dict[str, Any]] = []
    emit_diagnostics = bool(params.get("emit_diagnostics", False))
    trace_index: list[dict[str, Any]] = []
    trace_mature: list[torch.Tensor] = []
    trace_premature: list[torch.Tensor] = []
    trace_jsd: list[torch.Tensor] = []
    trace_apc: list[torch.Tensor] = []
    trace_scores: list[torch.Tensor] = []
    trace_layers: list[int] = []
    trace_tokens: list[int] = []

    def append_trace(
        *,
        details: dict[str, torch.Tensor],
        scores: torch.Tensor,
        chosen: torch.Tensor,
        position: int,
        index: dict[str, Any],
        selected_token: int,
    ) -> None:
        trace_index.append(index)
        trace_mature.append(details["mature_logits"][0, position].detach().cpu())
        trace_premature.append(details["premature_logits"][0, position].detach().cpu())
        trace_jsd.append(details["jsd"][0, position].detach().cpu())
        trace_apc.append(details["apc_mask"][0, position].detach().cpu())
        trace_scores.append(scores.detach().cpu())
        trace_layers.append(int(chosen[0, position]))
        trace_tokens.append(selected_token)

    with _model_scope(runtime), torch.inference_mode():
        if task == "score_candidates":
            scoring = params.get("scoring") or {}
            for record in ctx.track(data.records, label="candidate_scoring", unit="records"):
                prefix = str(record["input"])
                candidates = record.get("candidates")
                if not isinstance(candidates, list) or not candidates:
                    raise ValueError("DoLa candidate scoring requires candidates")
                for candidate_index, candidate_value in enumerate(candidates):
                    candidate = str(candidate_value)
                    prefix_ids, target_ids = _continuation_ids(runtime, prefix, candidate)
                    joint = [*prefix_ids, *target_ids]
                    tensor = _tensor(runtime, joint)
                    _, hidden = _early_forward(runtime, tensor, depths)
                    scores, chosen, details = _dola_score_details(
                        runtime,
                        hidden,
                        mature_depth=mature,
                        premature_depths=premature,
                        selection=selection,
                        divergence=str(params.get("divergence", "jsd")),
                        relative_top=relative_top,
                        implausible_score=implausible,
                    )
                    start = len(prefix_ids) - 1
                    token_scores = scores[0, start : start + len(target_ids)]
                    if (
                        selection != "none"
                        and scoring.get("normalization", "log_softmax") == "log_softmax"
                    ):
                        token_scores = F.log_softmax(token_scores, dim=-1)
                        if relative_top > 0:
                            mature_logits = runtime.intermediate_logits(hidden[mature]).float()
                            mature_probability = mature_logits.softmax(-1)[
                                0, start : start + len(target_ids)
                            ]
                            mask = mature_probability < (
                                mature_probability.amax(-1, keepdim=True) * relative_top
                            )
                            token_scores = token_scores.masked_fill(mask, implausible)
                    labels = torch.tensor(target_ids, device=runtime.device)
                    selected = token_scores.gather(-1, labels[:, None]).squeeze(-1)
                    if not torch.isfinite(selected).all():
                        raise ValueError("DoLa candidate score is non-finite")
                    candidate_counts = Counter(
                        int(value)
                        for value in chosen[0, start : start + len(target_ids)].tolist()
                        if int(value) >= 0
                    )
                    if emit_diagnostics:
                        for token_offset, target_id in enumerate(target_ids):
                            append_trace(
                                details=details,
                                scores=token_scores[token_offset],
                                chosen=chosen,
                                position=start + token_offset,
                                index={
                                    "task": task,
                                    "record_id": record["id"],
                                    "candidate_index": candidate_index,
                                    "token_offset": token_offset,
                                    "input_position": start + token_offset,
                                },
                                selected_token=int(target_id),
                            )
                    rows.append(
                        {
                            "record_id": record["id"],
                            "group_values": dict(record.get("_groups", {})),
                            "candidate_index": candidate_index,
                            "candidate": candidate,
                            "scored_token_count": len(target_ids),
                            "sequence_score": float(selected.sum()),
                            "premature_layer_counts": dict(candidate_counts),
                        }
                    )
        else:
            if not runtime.capabilities.supports_kv_cache_intervention:
                raise ValueError("DoLa generation requires KV-cache support")
            generation = params.get("generation") or {}
            for record in ctx.track(data.records, label="dola_generation", unit="records"):
                prompt = runtime.tokenizer.encode(str(record["input"]))
                if not prompt:
                    raise ValueError("DoLa prompt must not be empty")
                input_ids = _tensor(runtime, prompt)
                mask = torch.ones_like(input_ids)
                result, hidden = _early_forward(
                    runtime, input_ids, depths, attention_mask=mask, use_cache=True
                )
                past = result.past_key_values
                generated: list[int] = []
                generation_counts: Counter[int] = Counter()
                generator = torch.Generator(device="cpu")
                generator.manual_seed(ctx.seed_for(step_id, record["id"]))
                finish_reason = "max_new_tokens"
                generated_text = ""
                for index in range(int(generation.get("max_new_tokens", 256))):
                    scores, chosen, details = _dola_score_details(
                        runtime,
                        hidden,
                        mature_depth=mature,
                        premature_depths=premature,
                        selection=selection,
                        divergence=str(params.get("divergence", "jsd")),
                        relative_top=relative_top,
                        implausible_score=implausible,
                    )
                    selected_depth = int(chosen[0, -1])
                    if selected_depth >= 0:
                        generation_counts[selected_depth] += 1
                    token = _sample_contrast(
                        scores[0, -1],
                        decoding=str(generation.get("decoding", "greedy")),
                        temperature=float(generation.get("temperature", 0.8)),
                        top_k=int(generation.get("top_k", 0)),
                        top_p=float(generation.get("top_p", 0.95)),
                        repetition_penalty=float(generation.get("repetition_penalty", 1.2)),
                        previous=[*prompt, *generated],
                        generator=generator,
                    )
                    if emit_diagnostics:
                        append_trace(
                            details=details,
                            scores=scores[0, -1],
                            chosen=chosen,
                            position=-1,
                            index={
                                "task": task,
                                "record_id": record["id"],
                                "generation_step": index,
                                "input_position": len(prompt) + index - 1,
                            },
                            selected_token=token,
                        )
                    generated.append(token)
                    generated_text = runtime.tokenizer.decode(generated, skip_special_tokens=True)
                    if token == runtime.tokenizer.eos_token_id:
                        finish_reason = "eos"
                        break
                    matched_stop = next(
                        (
                            stop
                            for stop in generation.get("stop", [])
                            if generated_text.endswith(stop)
                        ),
                        None,
                    )
                    if matched_stop is not None:
                        generated_text = generated_text[: -len(matched_stop)]
                        finish_reason = "stop"
                        break
                    if index + 1 == int(generation.get("max_new_tokens", 256)):
                        break
                    decode = torch.tensor([[token]], device=runtime.device)
                    full_mask = torch.ones(
                        (1, len(prompt) + len(generated)),
                        dtype=torch.long,
                        device=runtime.device,
                    )
                    result, hidden = _early_forward(
                        runtime,
                        decode,
                        depths,
                        attention_mask=full_mask,
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = result.past_key_values
                rows.append(
                    {
                        "record_id": record["id"],
                        "group_values": dict(record.get("_groups", {})),
                        "generated_text": generated_text,
                        "generated_token_ids": generated,
                        "generated_token_count": len(generated),
                        "finish_reason": finish_reason,
                        "premature_layer_counts": dict(generation_counts),
                    }
                )
    payload = {
        "task": task,
        "selection": selection,
        "mature_layer": mature,
        "premature_layers": premature,
        "rows": rows,
    }
    outputs = {
        "results": _artifact(
            "DolaDecodeResult",
            payload,
            step_id,
            "dola.decode",
            runtime=runtime,
            data=data,
        )
    }
    if emit_diagnostics:
        if not trace_index:
            raise ValueError("DoLa diagnostics require at least one scored token")
        outputs["diagnostics"] = _artifact(
            "DolaDiagnostics",
            {
                "task": task,
                "selection": selection,
                "divergence": str(params.get("divergence", "jsd")),
                "mature_layer": mature,
                "premature_layers": premature,
                "row_index": trace_index,
                "mature_logits": save_tensor_sidecar(
                    ctx, torch.stack(trace_mature), dtype="float32"
                ),
                "premature_logits": save_tensor_sidecar(
                    ctx, torch.stack(trace_premature), dtype="float32"
                ),
                "jsd": save_tensor_sidecar(ctx, torch.stack(trace_jsd), dtype="float32"),
                "apc_mask": save_tensor_sidecar(ctx, torch.stack(trace_apc), dtype="bool"),
                "scores": save_tensor_sidecar(ctx, torch.stack(trace_scores), dtype="float32"),
                "selected_layers": save_tensor_sidecar(
                    ctx, torch.tensor(trace_layers), dtype="int64"
                ),
                "selected_tokens": save_tensor_sidecar(
                    ctx, torch.tensor(trace_tokens), dtype="int64"
                ),
            },
            step_id,
            "dola.decode",
            runtime=runtime,
            data=data,
        )
    return outputs
