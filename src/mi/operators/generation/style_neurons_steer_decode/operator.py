from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact, stable_digest
from mi.core.tensor_sidecars import save_tensor_sidecar
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.models.handle import clone_model
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.capture import (
    _tensor,
)
from mi.operators.shared.generation import _dola_score_details, _early_forward, _sample_contrast
from mi.operators.shared.inputs import _paper_dataset as _dataset
from mi.operators.shared.inputs import _paper_unwrap as _unwrap
from mi.operators.shared.runtime import _model_scope
from mi.operators.shared.runtime import _paper_runtime as _runtime
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime


@contextmanager
def _style_zero(runtime: ModelRuntime, selection: dict[str, Any]) -> Iterator[None]:
    with ExitStack() as stack:
        for layer, neurons in selection["layers"].items():
            indices = [int(value) for value in neurons]

            def zero(value: torch.Tensor, indices: list[int] = indices) -> torch.Tensor:
                candidate = value.clone()
                candidate[..., indices] = 0
                return candidate

            stack.enter_context(
                runtime.replace(
                    ModelCoordinate(
                        ModelComponent.MLP_NONLINEARITY_OUTPUT,
                        int(layer),
                    ),
                    zero,
                )
            )
        yield


def style_neurons_steer_decode(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    selection = _unwrap(inputs["selection"])
    if selection.get("model_fingerprint") != runtime.handle.fingerprint:
        raise ValueError("style-neuron selection model fingerprint does not match")
    if selection.get("component") != str(ModelComponent.MLP_NONLINEARITY_OUTPUT):
        raise ValueError("style-neuron decode requires mlp.nonlinearity_output selection")
    dimension = selection["group_dimension"]
    if dimension not in data.config.groups:
        raise ValueError("style-neuron generation data is missing selection group dimension")
    if any(
        record.get("_groups", {}).get(dimension) != selection["source_group"]
        for record in data.records
    ):
        raise ValueError("style-neuron generation data must belong to the source group")
    contrast = params.get("contrast") or {}
    mode = str(contrast.get("mode", "style_layers"))
    candidate_config = contrast.get("candidate_layers", "last_four_before_final")
    if candidate_config == "last_four_before_final":
        start = max(0, runtime.num_layers - 4)
        candidates = list(range(start, runtime.num_layers))
    elif candidate_config is None:
        candidates = []
    else:
        candidates = [int(value) for value in candidate_config]
    if mode == "style_layers" and len(candidates) < 2:
        raise ValueError("style-layer contrast requires at least two candidate depths")
    generation = params.get("generation") or {
        key: value
        for key, value in params.items()
        if key
        in {
            "max_new_tokens",
            "decoding",
            "temperature",
            "top_k",
            "top_p",
            "repetition_penalty",
            "stop_on_eos",
        }
    }
    defaults: dict[str, Any] = {
        "max_new_tokens": 256,
        "decoding": "greedy",
        "temperature": 0.9,
        "top_k": 0,
        "top_p": 0.95,
        "repetition_penalty": 1.2,
        "stop_on_eos": True,
    }
    defaults.update(generation)
    reference_runtime: ModelRuntime | None = None
    if mode == "reference_model":
        reference_model = clone_model(runtime.handle)
        reference_handle = runtime.handle.clone_with_model(
            reference_model, stable_digest({"reference": runtime.handle.fingerprint})
        )
        reference_runtime = runtime.with_handle(reference_handle)
    rows = []
    diagnostic_index: list[dict[str, Any]] = []
    diagnostic_mature: list[torch.Tensor] = []
    diagnostic_premature: list[torch.Tensor] = []
    diagnostic_jsd: list[torch.Tensor] = []
    diagnostic_apc: list[torch.Tensor] = []
    diagnostic_scores: list[torch.Tensor] = []
    diagnostic_layers: list[int] = []
    diagnostic_tokens: list[int] = []
    mature = runtime.num_layers
    depths = list(dict.fromkeys([mature, *candidates]))
    with _model_scope(runtime), torch.inference_mode():
        for record in ctx.track(data.records, label="style_generation", unit="records"):
            prompt = runtime.tokenizer.encode(str(record["input"]))
            mask = torch.ones((1, len(prompt)), dtype=torch.long, device=runtime.device)
            with _style_zero(runtime, selection):
                steered_result, steered_hidden = _early_forward(
                    runtime, _tensor(runtime, prompt), depths, attention_mask=mask, use_cache=True
                )
            steered_forward_count = 1
            steered_past = steered_result.past_key_values
            reference_past = None
            reference_log = None
            if reference_runtime is not None:
                reference_result = reference_runtime.forward(
                    _tensor(reference_runtime, prompt), attention_mask=mask, use_cache=True
                )
                reference_past = reference_result.past_key_values
                reference_log = F.log_softmax(reference_result.logits.float(), dim=-1)
            generated: list[int] = []
            counts: Counter[int] = Counter()
            generator = torch.Generator(device="cpu")
            generator.manual_seed(ctx.seed_for(step_id, record["id"]))
            finish_reason = "max_new_tokens"
            for index in range(int(defaults["max_new_tokens"])):
                chosen: torch.Tensor | None = None
                score_details: dict[str, torch.Tensor] | None = None
                if mode == "style_layers":
                    scores, chosen, score_details = _dola_score_details(
                        runtime,
                        steered_hidden,
                        mature_depth=mature,
                        premature_depths=candidates,
                        selection="dynamic",
                        divergence="jsd",
                        relative_top=float(contrast.get("relative_top", 0.1)),
                        implausible_score=-math.inf,
                    )
                    counts[int(chosen[0, -1])] += 1
                    current_scores = scores[0, -1]
                else:
                    final_log = F.log_softmax(steered_result.logits.float(), dim=-1)
                    assert reference_log is not None
                    current_scores = final_log[0, -1] - reference_log[0, -1]
                    probability = final_log[0, -1].exp()
                    relative_top = float(contrast.get("relative_top", 0.1))
                    if relative_top > 0:
                        current_scores = current_scores.masked_fill(
                            probability < probability.max() * relative_top, -math.inf
                        )
                token = _sample_contrast(
                    current_scores,
                    decoding=str(defaults["decoding"]),
                    temperature=float(defaults["temperature"]),
                    top_k=int(defaults["top_k"]),
                    top_p=float(defaults["top_p"]),
                    repetition_penalty=float(defaults["repetition_penalty"]),
                    previous=[*prompt, *generated],
                    generator=generator,
                )
                if bool(params.get("emit_diagnostics", False)):
                    if mode != "style_layers":
                        raise ValueError(
                            "sNeuron diagnostics are defined for the paper style_layers variant"
                        )
                    if score_details is None or chosen is None:
                        raise RuntimeError("sNeuron diagnostics were not computed")
                    diagnostic_index.append(
                        {
                            "record_id": str(record["id"]),
                            "generation_step": index,
                            "input_position": len(prompt) + len(generated) - 1,
                        }
                    )
                    diagnostic_mature.append(score_details["mature_logits"][0, -1].cpu())
                    diagnostic_premature.append(score_details["premature_logits"][0, -1].cpu())
                    diagnostic_jsd.append(score_details["jsd"][0, -1].cpu())
                    diagnostic_apc.append(score_details["apc_mask"][0, -1].cpu())
                    diagnostic_scores.append(current_scores.cpu())
                    diagnostic_layers.append(int(chosen[0, -1]))
                    diagnostic_tokens.append(token)
                generated.append(token)
                if bool(defaults["stop_on_eos"]) and token == runtime.tokenizer.eos_token_id:
                    finish_reason = "eos"
                    break
                if index + 1 == int(defaults["max_new_tokens"]):
                    break
                decode = torch.tensor([[token]], device=runtime.device)
                full_mask = torch.ones(
                    (1, len(prompt) + len(generated)), dtype=torch.long, device=runtime.device
                )
                with _style_zero(runtime, selection):
                    steered_result, steered_hidden = _early_forward(
                        runtime,
                        decode,
                        depths,
                        attention_mask=full_mask,
                        past_key_values=steered_past,
                        use_cache=True,
                    )
                steered_forward_count += 1
                steered_past = steered_result.past_key_values
                if reference_runtime is not None:
                    reference_result = reference_runtime.forward(
                        decode,
                        attention_mask=full_mask,
                        past_key_values=reference_past,
                        use_cache=True,
                    )
                    reference_past = reference_result.past_key_values
                    reference_log = F.log_softmax(reference_result.logits.float(), dim=-1)
            text = runtime.tokenizer.decode(generated, skip_special_tokens=True)
            rows.append(
                {
                    "record_id": record["id"],
                    "return_index": 0,
                    "group_values": dict(record.get("_groups", {})),
                    "generated_token_ids": generated,
                    "generated_ids": generated,
                    "generated_text": text,
                    "continuation": text,
                    "finish_reason": finish_reason,
                    "intervention_forward_count": steered_forward_count,
                    "premature_layer_counts": dict(counts),
                }
            )
    decoding = stable_digest({"contrast": contrast, "generation": defaults})
    identity = {
        "model": runtime.handle.fingerprint,
        "data": data.fingerprint,
        "tokenizer": runtime.tokenizer.fingerprint,
        "decoding": decoding,
        "selection": selection["selection_fingerprint"],
    }
    payload = {
        "generation_fingerprint": stable_digest(identity),
        "model_fingerprint": runtime.handle.fingerprint,
        "data_fingerprint": data.fingerprint,
        "tokenizer_fingerprint": runtime.tokenizer.fingerprint,
        "decoding_fingerprint": decoding,
        "planlist_fingerprint": None,
        "group_dimensions": list(data.config.groups),
        "selection_fingerprint": selection["selection_fingerprint"],
        "rows": rows,
    }
    outputs = {
        "generations": _artifact(
            "GenerationTable",
            payload,
            step_id,
            "style_neurons.steer_decode",
            runtime=runtime,
            data=data,
        )
    }
    if bool(params.get("emit_diagnostics", False)):
        if not diagnostic_mature:
            raise ValueError("sNeuron diagnostics require at least one generation step")
        outputs["diagnostics"] = _artifact(
            "StyleNeuronDiagnostics",
            {
                "task": "generate",
                "selection": "dynamic",
                "divergence": "jsd",
                "mature_layer": mature,
                "premature_layers": candidates,
                "row_index": diagnostic_index,
                "mature_logits": save_tensor_sidecar(
                    ctx, torch.stack(diagnostic_mature), dtype="float32"
                ),
                "premature_logits": save_tensor_sidecar(
                    ctx, torch.stack(diagnostic_premature), dtype="float32"
                ),
                "jsd": save_tensor_sidecar(ctx, torch.stack(diagnostic_jsd), dtype="float32"),
                "apc_mask": save_tensor_sidecar(ctx, torch.stack(diagnostic_apc), dtype="bool"),
                "scores": save_tensor_sidecar(ctx, torch.stack(diagnostic_scores), dtype="float32"),
                "selected_layers": save_tensor_sidecar(
                    ctx, torch.tensor(diagnostic_layers), dtype="int64"
                ),
                "selected_tokens": save_tensor_sidecar(
                    ctx, torch.tensor(diagnostic_tokens), dtype="int64"
                ),
            },
            step_id,
            "style_neurons.steer_decode",
            runtime=runtime,
            data=data,
        )
    return outputs
