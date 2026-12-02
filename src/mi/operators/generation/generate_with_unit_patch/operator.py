from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch

from mi.core.artifacts import Artifact, stable_digest
from mi.models.coordinates import ModelComponent, ModelCoordinate
from mi.operators.shared.capture import _capture_many
from mi.operators.shared.cross_model import (
    _artifact,
    _dataset,
    _layers,
    _runtimes,
    _valid_prompt_ids,
)
from mi.operators.shared.runtime import _eval_mode
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime


def _selection(value: Any) -> dict[str, Any]:
    artifact = value if isinstance(value, Artifact) else None
    payload = artifact.payload if artifact is not None else value
    if artifact is not None and artifact.artifact_type != "NeuronSelection":
        raise TypeError("selection input is not a NeuronSelection")
    if not isinstance(payload, dict):
        raise TypeError("selection payload must be a mapping")
    identity = {
        "scores_fingerprint": payload.get("scores_fingerprint"),
        "component": payload.get("component"),
        "layers": payload.get("layers"),
    }
    if payload.get("selection_fingerprint") != stable_digest(identity):
        raise ValueError("selection fingerprint does not match its coordinates")
    layers = payload.get("layers")
    if not isinstance(layers, dict) or not any(layers.values()):
        raise ValueError("live unit patching requires a non-empty ungrouped selection")
    return payload


def _patched_forward(
    target: ModelRuntime,
    guide: ModelRuntime,
    ids: list[int],
    selected: dict[int, list[int]],
) -> Any:
    coordinates = [
        ModelCoordinate(ModelComponent.MLP_POST_ACTIVATION, layer) for layer in sorted(selected)
    ]
    guide_tensor = torch.tensor([ids], dtype=torch.long, device=guide.device)
    guide_mask = torch.ones_like(guide_tensor)
    guide_values = _capture_many(guide, guide_tensor, guide_mask, coordinates)
    target_tensor = guide_tensor.to(target.device)
    target_mask = torch.ones_like(target_tensor)
    with ExitStack() as stack:
        for coordinate in coordinates:
            source = guide_values[coordinate].detach()
            assert coordinate.layer is not None
            indices = selected[int(coordinate.layer)]

            def replace(
                value: torch.Tensor,
                source: torch.Tensor = source,
                indices: list[int] = indices,
            ) -> torch.Tensor:
                if value.shape != source.shape:
                    raise ValueError("guide and target MLP activation shapes do not match")
                if not indices or any(index < 0 or index >= value.shape[-1] for index in indices):
                    raise ValueError("selected neuron is out of range")
                if not torch.isfinite(source).all():
                    raise ValueError("guide activation contains NaN or infinity")
                result = value.clone()
                result[..., indices] = source.to(value.device, value.dtype)[..., indices]
                return result

            stack.enter_context(target.replace(coordinate, replace))
        result = target.forward(target_tensor, attention_mask=target_mask)
    if not torch.isfinite(result.logits).all():
        raise ValueError("patched target produced non-finite logits")
    return result


def generate_with_unit_patch(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    data = _dataset(inputs)
    target, guide = _runtimes(ctx, inputs, "guide_model")
    selection = _selection(inputs["selection"])
    if selection["component"] != params.get("component", "mlp.post_activation"):
        raise ValueError("selection component does not match patch component")
    if selection.get("model_fingerprint") != guide.handle.fingerprint:
        raise ValueError("guide model must be the comparison model used for selection")
    if selection.get("reference_model_fingerprint") != target.handle.fingerprint:
        raise ValueError("target model must be the reference model used for selection")
    selected = {
        int(layer): sorted({int(neuron) for neuron in neurons})
        for layer, neurons in selection["layers"].items()
    }
    _layers(target, sorted(selected))
    eos = target.tokenizer.eos_token_id
    if bool(params.get("stop_on_eos", True)) and eos is None:
        raise ValueError("stop_on_eos requires tokenizer eos_token_id")
    rows: list[dict[str, Any]] = []
    with _eval_mode(target), _eval_mode(guide), torch.inference_mode():
        for record in ctx.track(data.records, label="live_unit_patch", unit="records"):
            prompt = _valid_prompt_ids(data, record)
            limit = int(params.get("max_new_tokens", 128))
            max_total = params.get("max_total_tokens")
            if max_total is not None:
                if int(max_total) <= len(prompt):
                    raise ValueError("max_total_tokens must exceed every prompt length")
                limit = min(limit, int(max_total) - len(prompt))
            generated: list[int] = []
            finish_reason = "length"
            for _ in range(limit):
                result = _patched_forward(target, guide, [*prompt, *generated], selected)
                token = int(torch.argmax(result.logits[0, -1]))
                generated.append(token)
                if bool(params.get("stop_on_eos", True)) and token == eos:
                    finish_reason = "eos"
                    break
            text = target.tokenizer.decode(generated, skip_special_tokens=True)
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
    plan = {
        "kind": "live_unit_patch",
        "target_model_fingerprint": target.handle.fingerprint,
        "guide_model_fingerprint": guide.handle.fingerprint,
        "selection_fingerprint": selection["selection_fingerprint"],
        "component": params.get("component", "mlp.post_activation"),
        "source": params.get("source", "live_guide_model"),
        "schedule": params.get("schedule", "prefill_and_decode"),
    }
    planlist_identity = {
        "group_dimension": None,
        "items": [{"group_value": None, "plan": plan}],
    }
    planlist_fingerprint = stable_digest(planlist_identity)
    decoding_config = {
        "strategy": "greedy",
        "max_new_tokens": int(params.get("max_new_tokens", 128)),
        "max_total_tokens": params.get("max_total_tokens"),
        "stop_on_eos": bool(params.get("stop_on_eos", True)),
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
        "num_return_sequences": 1,
    }
    decoding_fingerprint = stable_digest(decoding_config)
    generation_identity = {
        "model": target.handle.fingerprint,
        "data": data.fingerprint,
        "tokenizer": target.tokenizer.fingerprint,
        "decoding": decoding_fingerprint,
        "planlist": planlist_fingerprint,
    }
    payload = {
        "generation_fingerprint": stable_digest(generation_identity),
        "model_fingerprint": target.handle.fingerprint,
        "guide_model_fingerprint": guide.handle.fingerprint,
        "data_fingerprint": data.fingerprint,
        "tokenizer_fingerprint": target.tokenizer.fingerprint,
        "decoding_fingerprint": decoding_fingerprint,
        "planlist_fingerprint": planlist_fingerprint,
        "group_dimensions": list(data.config.groups),
        "selection_fingerprint": selection["selection_fingerprint"],
        "rows": rows,
    }
    return {
        "generations": _artifact(
            "GenerationTable",
            payload,
            step_id,
            "generate_with_unit_patch",
            target=target,
            data=data,
        )
    }
