from __future__ import annotations

from collections import Counter
from typing import Any

import torch

from mi.core.artifacts import Artifact, stable_digest
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.capture import _record_layout
from mi.operators.shared.inputs import _dataset, _unwrap
from mi.operators.shared.interventions import (
    _apply_plans,
    _plans,
    _resolve_direction_plan_tokens,
)
from mi.operators.shared.runtime import _eval_mode, _runtime
from mi.runtime.context import ExecutionContext


def generate_text(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    data, runtime, plans = _dataset(inputs), _runtime(ctx, inputs), _plans(inputs)
    strategy = str(params.get("strategy", params.get("decoding", "greedy")))
    max_new = int(params.get("max_new_tokens", 10))
    max_total = params.get("max_total_tokens")
    stop_on_eos = bool(params.get("stop_on_eos", True))
    eos_id = ctx.tokenizer.eos_token_id
    if stop_on_eos and eos_id is None:
        raise ValueError("stop_on_eos requires tokenizer eos_token_id")
    rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    with _eval_mode(runtime), torch.inference_mode():
        for record in ctx.track(data.records, label="generation", unit="records"):
            layout = _record_layout(data, record)
            prompt_ids = list(layout.input_ids)
            prompt_mask = torch.tensor(
                [layout.attention_mask], dtype=torch.long, device=runtime.device
            )
            valid_prompt_ids = [
                token
                for token, attended in zip(layout.input_ids, layout.attention_mask, strict=True)
                if attended
            ]
            limit = max_new
            if max_total is not None:
                if int(max_total) <= len(valid_prompt_ids):
                    raise ValueError("max_total_tokens must exceed prompt token count")
                limit = min(limit, int(max_total) - len(valid_prompt_ids))
            for return_index in range(int(params.get("num_return_sequences", 1))):
                for plan in plans:
                    if plan.get("kind") == "conditional_direction":
                        plan["_conditional_state"] = {
                            "evaluated": False,
                            "active": False,
                            "raw_score": None,
                            "score": None,
                        }
                generator = torch.Generator(device="cpu")
                generator.manual_seed(ctx.seed_for(step_id, record["id"], return_index))
                counts = Counter(valid_prompt_ids)
                generated: list[int] = []
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=runtime.device)
                forward_index = 0
                prompt_plans = _generation_forward_plans(
                    plans,
                    phase="prompt",
                    forward_index=forward_index,
                    record_id=str(record["id"]),
                    return_index=return_index,
                )
                prompt_plans = _resolve_direction_plan_tokens(prompt_plans, layout, phase="prompt")
                with _apply_plans(runtime, prompt_plans, prompt_mask, phase="prompt") as toy_plans:
                    result = runtime.forward(
                        input_ids,
                        attention_mask=prompt_mask,
                        use_cache=runtime.capabilities.supports_kv_cache_intervention,
                        interventions=toy_plans,
                    )
                past = result.past_key_values
                current_logits = result.logits[0, layout.valid_positions[-1]]
                if bool(params.get("emit_trace", False)) and return_index == 0:
                    trace_rows.append(
                        {
                            "record_id": record["id"],
                            "prompt_token_ids": valid_prompt_ids,
                            "first_step_logits": current_logits.detach().float().cpu().tolist(),
                        }
                    )
                finish_reason = "length"
                for index in range(limit):
                    token = _sample_token(
                        current_logits,
                        strategy=strategy,
                        temperature=float(params.get("temperature", 1.0)),
                        top_k=int(params.get("top_k", 0)),
                        top_p=float(params.get("top_p", 1.0)),
                        frequency_penalty=float(params.get("frequency_penalty", 0.0)),
                        counts=counts,
                        generator=generator,
                    )
                    generated.append(token)
                    counts[token] += 1
                    if stop_on_eos and token == eos_id:
                        finish_reason = "eos"
                        break
                    if index + 1 == limit:
                        break
                    if past is not None:
                        decode_ids = torch.tensor(
                            [[token]], dtype=torch.long, device=runtime.device
                        )
                        full_mask = torch.ones(
                            (1, len(generated)),
                            dtype=prompt_mask.dtype,
                            device=prompt_mask.device,
                        )
                        full_mask = torch.cat((prompt_mask, full_mask), dim=1)
                        forward_index += 1
                        decode_plans = _generation_forward_plans(
                            plans,
                            phase="decode",
                            forward_index=forward_index,
                            record_id=str(record["id"]),
                            return_index=return_index,
                        )
                        decode_plans = _resolve_direction_plan_tokens(
                            decode_plans, layout, phase="decode"
                        )
                        with _apply_plans(
                            runtime, decode_plans, full_mask[:, -1:], phase="decode"
                        ) as toy_plans:
                            result = runtime.forward(
                                decode_ids,
                                attention_mask=full_mask,
                                past_key_values=past,
                                use_cache=True,
                                interventions=toy_plans,
                            )
                    else:
                        combined = [*prompt_ids, *generated]
                        combined_ids = torch.tensor(
                            [combined], dtype=torch.long, device=runtime.device
                        )
                        generated_mask = torch.ones(
                            (1, len(generated)),
                            dtype=prompt_mask.dtype,
                            device=prompt_mask.device,
                        )
                        combined_mask = torch.cat((prompt_mask, generated_mask), dim=1)
                        forward_index += 1
                        decode_plans = _generation_forward_plans(
                            plans,
                            phase="decode",
                            forward_index=forward_index,
                            record_id=str(record["id"]),
                            return_index=return_index,
                        )
                        decode_plans = _resolve_direction_plan_tokens(
                            decode_plans, layout, phase="decode"
                        )
                        with _apply_plans(
                            runtime, decode_plans, combined_mask, phase="decode"
                        ) as toy_plans:
                            result = runtime.forward(
                                combined_ids,
                                attention_mask=combined_mask,
                                interventions=toy_plans,
                            )
                    past = result.past_key_values
                    current_logits = result.logits[0, -1]
                generated_text = ctx.tokenizer.decode(generated, skip_special_tokens=True)
                groups = dict(record.get("_groups", {}))
                rows.append(
                    {
                        "record_id": record["id"],
                        "return_index": return_index,
                        "group_values": groups,
                        "groups": groups,
                        "generated_token_ids": generated,
                        "generated_ids": generated,
                        "generated_text": generated_text,
                        "continuation": generated_text,
                        "finish_reason": finish_reason,
                        "input": record["input"],
                    }
                )
    decoding = {
        key: params.get(key)
        for key in (
            "strategy",
            "decoding",
            "max_new_tokens",
            "max_total_tokens",
            "stop_on_eos",
            "temperature",
            "top_k",
            "top_p",
            "frequency_penalty",
            "num_return_sequences",
        )
    }
    plan_fingerprint = (
        _unwrap(inputs["planlist"]).get("planlist_fingerprint")
        if inputs.get("planlist") is not None and isinstance(_unwrap(inputs["planlist"]), dict)
        else None
    )
    identity = {
        "model": runtime.handle.fingerprint,
        "data": data.fingerprint,
        "tokenizer": ctx.tokenizer.fingerprint,
        "decoding": stable_digest(decoding),
        "planlist": plan_fingerprint,
    }
    payload = {
        "generation_fingerprint": stable_digest(identity),
        "model_fingerprint": runtime.handle.fingerprint,
        "data_fingerprint": data.fingerprint,
        "tokenizer_fingerprint": ctx.tokenizer.fingerprint,
        "decoding_fingerprint": identity["decoding"],
        "planlist_fingerprint": plan_fingerprint,
        "group_dimensions": list(data.config.groups),
        "rows": rows,
    }
    outputs = {
        "generations": _artifact(
            "GenerationTable",
            payload,
            step_id,
            "generate_text",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
    if bool(params.get("emit_trace", False)):
        outputs["trace"] = _artifact(
            "GenerationTrace",
            {"rows": trace_rows},
            step_id,
            "generate_text",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    return outputs


def _sample_token(
    logits: torch.Tensor,
    *,
    strategy: str,
    temperature: float,
    top_k: int,
    top_p: float,
    frequency_penalty: float,
    counts: Counter[int],
    generator: torch.Generator,
) -> int:
    scores = logits.detach().float().cpu().clone()
    if strategy == "greedy":
        return int(torch.argmax(scores))
    for token, count in counts.items():
        scores[token] -= frequency_penalty * count
    scores /= temperature
    if top_k > 0:
        keep = min(top_k, scores.numel())
        indices = torch.topk(scores, keep).indices
        filtered = torch.full_like(scores, -torch.inf)
        filtered[indices] = scores[indices]
        scores = filtered
    if top_p < 1:
        sorted_scores, indices = torch.sort(scores, descending=True)
        probabilities = torch.softmax(sorted_scores, dim=-1)
        remove = probabilities.cumsum(dim=-1) - probabilities > top_p
        sorted_scores[remove] = -torch.inf
        filtered = torch.full_like(scores, -torch.inf)
        filtered.scatter_(0, indices, sorted_scores)
        scores = filtered
    probabilities = torch.softmax(scores, dim=-1)
    if not torch.isfinite(probabilities).all() or float(probabilities.sum()) <= 0:
        raise ValueError("sampling produced an invalid probability distribution")
    return int(torch.multinomial(probabilities, 1, generator=generator))


def _generation_forward_plans(
    plans: list[dict[str, Any]],
    *,
    phase: str,
    forward_index: int,
    record_id: str,
    return_index: int,
) -> list[dict[str, Any]]:
    """Resolve schedules for one generation forward without sharing sequence state."""
    resolved: list[dict[str, Any]] = []
    for source in plans:
        plan = dict(source)
        plan["_record_id"] = record_id
        plan["_return_index"] = return_index
        plan["_forward_index"] = forward_index
        if str(plan.get("schedule")) == "bounded_generation_forwards":
            maximum = plan.get("max_generation_forwards")
            if maximum != "all" and (
                not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 1
            ):
                raise ValueError(
                    "bounded generation plan requires max_generation_forwards="
                    "'all' or a positive integer"
                )
            if maximum == "all":
                applies = True
            else:
                assert isinstance(maximum, int) and not isinstance(maximum, bool)
                applies = forward_index < maximum
            plan["is_noop"] = bool(plan.get("is_noop", False) or not applies)
            plan["schedule"] = "prompt_only" if phase == "prompt" else "decode_only"
        resolved.append(plan)
    return resolved
