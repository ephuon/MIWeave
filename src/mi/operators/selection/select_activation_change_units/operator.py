from __future__ import annotations

import math
from collections import defaultdict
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


def _forward_ids(runtime: ModelRuntime, ids: list[int]) -> Any:
    tensor = torch.tensor([ids], dtype=torch.long, device=runtime.device)
    mask = torch.ones_like(tensor)
    return runtime.forward(tensor, attention_mask=mask)


def _greedy_completion(
    runtime: ModelRuntime,
    prompt: list[int],
    *,
    max_new_tokens: int,
    stop_on_eos: bool,
) -> list[int]:
    eos = runtime.tokenizer.eos_token_id
    if stop_on_eos and eos is None:
        raise ValueError("stop_on_eos requires tokenizer eos_token_id")
    generated: list[int] = []
    for _ in range(max_new_tokens):
        result = _forward_ids(runtime, [*prompt, *generated])
        logits = result.logits[0, -1]
        if not torch.isfinite(logits).all():
            raise ValueError("model produced non-finite generation logits")
        token = int(torch.argmax(logits))
        generated.append(token)
        if stop_on_eos and token == eos:
            break
    return generated


def select_activation_change_units(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    data = _dataset(inputs)
    target, reference = _runtimes(ctx, inputs, "reference_model")
    layers = _layers(target, params.get("layers", "all"))
    coordinates = [ModelCoordinate(ModelComponent.MLP_POST_ACTIVATION, layer) for layer in layers]
    sums: dict[int, torch.Tensor] = {}
    occurrence_count = 0
    completion_identities: list[dict[str, Any]] = []
    token_scope = str(params.get("token_scope", "completion"))
    with _eval_mode(target), _eval_mode(reference), torch.inference_mode():
        for record in ctx.track(data.records, label="activation_change", unit="records"):
            prompt = _valid_prompt_ids(data, record)
            completion: list[int] = []
            if token_scope == "completion":
                completion = _greedy_completion(
                    target,
                    prompt,
                    max_new_tokens=int(params["max_new_tokens"]),
                    stop_on_eos=bool(params["stop_on_eos"]),
                )
                if not completion:
                    raise ValueError("comparison model produced an empty completion")
                ids = [*prompt, *completion]
                positions = list(range(len(prompt), len(ids)))
                completion_identities.append({"record_id": record["id"], "token_ids": completion})
            else:
                ids = prompt
                positions = list(range(len(prompt)))
                if token_scope == "prompt_last":
                    positions = positions[-1:]
            tensor = torch.tensor([ids], dtype=torch.long, device=target.device)
            target_mask = torch.ones_like(tensor)
            reference_tensor = tensor.to(reference.device)
            reference_mask = torch.ones_like(reference_tensor)
            target_values = _capture_many(target, tensor, target_mask, coordinates)
            reference_values = _capture_many(
                reference, reference_tensor, reference_mask, coordinates
            )
            occurrence_count += len(positions)
            for coordinate in coordinates:
                target_value = target_values[coordinate][0, positions].detach().float().cpu()
                reference_value = reference_values[coordinate][0, positions].detach().float().cpu()
                if target_value.shape != reference_value.shape:
                    raise ValueError("cross-model MLP activation shapes do not match")
                delta = reference_value - target_value
                if not torch.isfinite(delta).all():
                    raise ValueError("activation difference contains NaN or infinity")
                assert coordinate.layer is not None
                layer = int(coordinate.layer)
                value = delta.square().sum(dim=0)
                if layer in sums and sums[layer].shape != value.shape:
                    raise ValueError("MLP width changed across records")
                sums[layer] = sums.get(layer, torch.zeros_like(value)) + value
    if occurrence_count < 1:
        raise ValueError("token scope selected no token occurrences")
    candidates: list[tuple[float, int, int]] = []
    for layer in layers:
        scores = torch.sqrt(sums[layer] / occurrence_count)
        candidates.extend(
            (float(score), layer, neuron) for neuron, score in enumerate(scores.tolist())
        )
    ranked = sorted(candidates, key=lambda item: (-item[0], item[1], item[2]))
    selection_config = params["selection"]
    if selection_config["mode"] == "top_k":
        keep = min(int(selection_config["k"]), len(ranked))
    else:
        keep = math.ceil(float(selection_config["fraction"]) * len(ranked))
    selected_coordinates = {(layer, neuron) for _, layer, neuron in ranked[:keep]}
    rank = {(layer, neuron): index + 1 for index, (_, layer, neuron) in enumerate(ranked)}
    rows = [
        {
            "layer": layer,
            "neuron": neuron,
            "rms_change": score,
            "rank": rank[(layer, neuron)],
            "selected": (layer, neuron) in selected_coordinates,
        }
        for score, layer, neuron in sorted(candidates, key=lambda item: (item[1], item[2]))
    ]
    generation_fingerprint = (
        stable_digest(
            {
                "strategy": "greedy",
                "max_new_tokens": params["max_new_tokens"],
                "stop_on_eos": params["stop_on_eos"],
                "completions": completion_identities,
            }
        )
        if token_scope == "completion"
        else None
    )
    score_identity = {
        "reference_model": reference.handle.fingerprint,
        "model": target.handle.fingerprint,
        "tokenizer": target.tokenizer.fingerprint,
        "data": data.fingerprint,
        "component": params.get("component", "mlp.post_activation"),
        "layers": layers,
        "token_scope": token_scope,
        "generation": generation_fingerprint,
        "selection": selection_config,
        "rows": rows,
    }
    scores_fingerprint = stable_digest(score_identity)
    grouped: dict[str, list[int]] = defaultdict(list)
    for layer, neuron in sorted(selected_coordinates):
        grouped[str(layer)].append(neuron)
    selection_identity = {
        "scores_fingerprint": scores_fingerprint,
        "component": params.get("component", "mlp.post_activation"),
        "layers": dict(grouped),
    }
    selection_fingerprint = stable_digest(selection_identity)
    score_payload = {
        **score_identity,
        "scores_fingerprint": scores_fingerprint,
        "candidate_unit_count": len(candidates),
        "selected_unit_count": keep,
        "token_occurrence_count": occurrence_count,
    }
    if ctx.parallel is not None:
        score_payload["_parallel_sum_squares"] = {
            str(layer): sums[layer].tolist() for layer in layers
        }
        score_payload["_parallel_completion_identities"] = completion_identities
    selection_payload = {
        **selection_identity,
        "selection_fingerprint": selection_fingerprint,
        "model_fingerprint": target.handle.fingerprint,
        "reference_model_fingerprint": reference.handle.fingerprint,
    }
    return {
        "scores": _artifact(
            "UnitChangeScoreTable",
            score_payload,
            step_id,
            "select_activation_change_units",
            target=target,
            data=data,
        ),
        "selection": _artifact(
            "NeuronSelection",
            selection_payload,
            step_id,
            "select_activation_change_units",
            target=target,
            data=data,
        ),
    }
