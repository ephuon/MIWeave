from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared import capture as shared_capture
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def activation_sharpness_decode(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), shared_runtime._runtime(ctx, inputs)

    def raw_output_head(hidden: torch.Tensor) -> torch.Tensor:
        head = getattr(runtime.model, "lm_head", None)
        if head is None:
            raise ValueError("activation sharpness requires a raw model output head")
        weight = getattr(head, "weight", None)
        dtype = weight.dtype if isinstance(weight, torch.Tensor) else hidden.dtype
        return head(hidden.to(device=runtime.device, dtype=dtype))

    captures = _capture_vectors(
        ctx, inputs, data, "layer.output", [int(params["info_layer"])], selector="all_valid"
    )
    diagnostic_rows, candidate_rows = [], []
    entropy_by_record: dict[str, torch.Tensor] = {}
    for capture in captures:
        with torch.no_grad():
            logits = torch.stack(
                [raw_output_head(vector).detach().float().cpu() for vector in capture["vectors"]]
            )
        position_probabilities = torch.softmax(logits, dim=0)
        entropy = -(
            position_probabilities * torch.log(position_probabilities.clamp_min(1e-30))
        ).sum(0)
        entropy_by_record[str(capture["record_id"])] = entropy
        diagnostic_rows.append(
            {
                "record_id": capture["record_id"],
                "info_layer": params["info_layer"],
                "entropy_mean": float(entropy.mean()),
                "entropy_max": float(entropy.max()),
            }
        )
    diagnostics = _artifact(
        "SharpnessDecodeDiagnostics",
        {"rows": diagnostic_rows, "task": params["task"]},
        step_id,
        "activation_sharpness_decode",
        ctx=ctx,
        model=runtime.handle,
        data=data,
    )
    if params["task"] == "generate":
        generation = params.get("generation") or {"max_new_tokens": 1, "decoding": "greedy"}
        if generation.get("decoding", "greedy") != "greedy":
            raise ValueError("activation sharpness v1 supports greedy generation only")
        premature = [int(value) for value in params.get("premature_layers", [])]
        if params["base_method"] == "dola_dynamic":
            if not premature or any(
                value < 0 or value >= runtime.num_layers for value in premature
            ):
                raise ValueError("DoLa activation decoding requires valid premature layers")
            mature = params.get("mature_layer", "final")
            if mature not in {"final", runtime.num_layers}:
                raise ValueError("DoLa mature_layer must identify the final model output")

        def reverse_jsd(left_log: torch.Tensor, right_log: torch.Tensor) -> torch.Tensor:
            mixture = 0.5 * (left_log.exp() + right_log.exp())
            mixture_log = mixture.clamp_min(torch.finfo(mixture.dtype).tiny).log()
            return 0.5 * (
                (mixture * (mixture_log - left_log)).sum(-1)
                + (mixture * (mixture_log - right_log)).sum(-1)
            )

        def apply_repetition(scores: torch.Tensor, previous: list[int]) -> torch.Tensor:
            value = scores.detach().float().cpu().clone()
            penalty = float(generation.get("repetition_penalty", 1.0))
            for token in set(previous):
                value[token] = (
                    value[token] / penalty if value[token] > 0 else value[token] * penalty
                )
            return value

        rows = []
        with shared_runtime._eval_mode(runtime), torch.inference_mode():
            for record in data.records:
                layout = shared_capture._record_layout(data, record)
                prompt_ids = list(layout.input_ids)
                mask = torch.tensor(
                    [layout.attention_mask], dtype=torch.long, device=runtime.device
                )
                current = torch.tensor([prompt_ids], dtype=torch.long, device=runtime.device)
                generated: list[int] = []
                past = None
                finish_reason = "length"
                for index in range(int(generation.get("max_new_tokens", 1))):
                    output = runtime.forward(
                        current,
                        attention_mask=mask,
                        past_key_values=past,
                        use_cache=runtime.capabilities.supports_kv_cache_intervention,
                        output_hidden_states=params["base_method"] == "dola_dynamic",
                    )
                    mature_log = F.log_softmax(output.logits[0, -1].float(), dim=-1)
                    base_scores = mature_log
                    if params["base_method"] == "dola_dynamic":
                        hidden_states = output.hidden_states
                        if not isinstance(hidden_states, (tuple, list)):
                            raise ValueError("DoLa activation decoding requires hidden states")
                        candidate_logs = [
                            F.log_softmax(
                                raw_output_head(hidden_states[layer + 1][0, -1]).float(),
                                dim=-1,
                            )
                            for layer in premature
                        ]
                        divergences = [
                            reverse_jsd(mature_log, candidate) for candidate in candidate_logs
                        ]
                        chosen = int(torch.stack(divergences).argmax())
                        base_scores = mature_log - candidate_logs[chosen]
                    probability = mature_log.exp()
                    plausible = probability >= probability.max() * float(params["relative_top"])
                    entropy = entropy_by_record[str(record["id"])].to(base_scores)
                    adjusted = (base_scores - float(params["alpha"]) * entropy).masked_fill(
                        ~plausible, -torch.inf
                    )
                    token = int(apply_repetition(adjusted, [*prompt_ids, *generated]).argmax())
                    generated.append(token)
                    if token == ctx.tokenizer.eos_token_id:
                        finish_reason = "eos"
                        break
                    decoded = ctx.tokenizer.decode(generated, skip_special_tokens=True)
                    if any(decoded.endswith(str(stop)) for stop in generation.get("stop", [])):
                        finish_reason = "stop"
                        break
                    if index + 1 == int(generation.get("max_new_tokens", 1)):
                        break
                    past = output.past_key_values
                    if past is None:
                        current = torch.tensor(
                            [[*prompt_ids, *generated]], dtype=torch.long, device=runtime.device
                        )
                    else:
                        current = torch.tensor([[token]], dtype=torch.long, device=runtime.device)
                    mask = torch.ones(
                        (1, len(prompt_ids) + len(generated)),
                        dtype=torch.long,
                        device=runtime.device,
                    )
                text = ctx.tokenizer.decode(generated, skip_special_tokens=True)
                groups = dict(record.get("_groups", {}))
                rows.append(
                    {
                        "record_id": record["id"],
                        "return_index": 0,
                        "group_values": groups,
                        "groups": groups,
                        "generated_token_ids": generated,
                        "generated_ids": generated,
                        "generated_text": text,
                        "continuation": text,
                        "finish_reason": finish_reason,
                        "input": record["input"],
                    }
                )
        outputs = {
            "generations": _artifact(
                "GenerationTable",
                {"group_dimensions": list(data.config.groups), "rows": rows},
                step_id,
                "activation_sharpness_decode",
                ctx=ctx,
                model=runtime.handle,
                data=data,
            ),
            "diagnostics": diagnostics,
        }
        return outputs
    with shared_runtime._eval_mode(runtime), torch.inference_mode():
        for record in data.records:
            candidates = record.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError("score_candidates records require non-empty candidates")
            for candidate_index, candidate in enumerate(candidates):
                ids = ctx.tokenizer.encode(
                    str(record["input"]) + str(candidate), add_special_tokens=False
                )
                if len(ids) < 2:
                    raise ValueError("candidate scoring requires at least two joint tokens")
                tensor = torch.tensor([ids], dtype=torch.long, device=runtime.device)
                mask = torch.ones_like(tensor)
                coordinate = ModelCoordinate(ModelComponent.LAYER_OUTPUT, int(params["info_layer"]))
                captured = (
                    shared_capture._capture_many(runtime, tensor, mask, [coordinate])[coordinate]
                )
                with torch.no_grad():
                    joint_logits = torch.stack(
                        [raw_output_head(vector).detach().float() for vector in captured[0]]
                    )
                position_probabilities = torch.softmax(joint_logits, dim=0)
                joint_entropy = -(
                    position_probabilities * torch.log(position_probabilities.clamp_min(1e-30))
                ).sum(0)
                output = runtime.forward(tensor, attention_mask=mask)
                prompt_ids = ctx.tokenizer.encode(str(record["input"]), add_special_tokens=False)
                start = max(1, len(prompt_ids))
                selected = list(range(start, len(ids)))
                if not selected:
                    raise ValueError("candidate text contributes no teacher-forced tokens")
                prediction = torch.tensor([index - 1 for index in selected], device=runtime.device)
                targets = tensor[0, torch.tensor(selected, device=runtime.device)]
                base = F.log_softmax(output.logits[0].float(), dim=-1).index_select(0, prediction)
                score = float(base.gather(1, targets.unsqueeze(1)).sum())
                entropy_penalty = float(joint_entropy.index_select(0, targets).sum()) * float(
                    params["alpha"]
                )
                candidate_rows.append(
                    {
                        "record_id": record["id"],
                        "candidate_index": candidate_index,
                        "candidate": candidate,
                        "base_score": score,
                        "sharpness_penalty": entropy_penalty,
                        "score": score - entropy_penalty,
                        "joint_token_count": len(ids),
                    }
                )
    return {
        "candidate_scores": _artifact(
            "CandidateScoreTable",
            {"rows": candidate_rows},
            step_id,
            "activation_sharpness_decode",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
        "diagnostics": diagnostics,
    }
