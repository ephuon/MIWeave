from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact, stable_digest
from mi.models.handle import clone_model
from mi.models.interventions import TransformersLoReFTModel
from mi.operators.shared import capture as shared_capture
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.derived_models import _derived_model_artifact, _model
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def reft_train_intervention(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, handle = _data(inputs), _model(ctx, inputs)
    if handle.identity.backend not in {"toy", "transformers"}:
        raise ValueError(
            "reft.train_intervention requires an adapter with a persistent LoReFT overlay"
        )
    hidden = int(
        getattr(getattr(handle.model, "config", {}), "hidden_size", 0)
        or getattr(handle.model, "config", {}).get("hidden_size", 0)
    )
    if hidden <= 0:
        hidden = next(
            parameter.shape[-1] for parameter in handle.model.parameters() if parameter.ndim == 2
        )
    rank = int(params["rank"])
    if rank > hidden:
        raise ValueError("LoReFT rank exceeds hidden size")
    seed = ctx.seed_for(step_id)
    base_clone = cast(Any, clone_model(handle))
    if handle.identity.backend == "toy":
        cloned = base_clone
        cloned.configure_loreft(params["layers"], rank, params["positions"], seed=seed)
    else:
        cloned = TransformersLoReFTModel(
            base_clone, params["layers"], rank, params["positions"], seed=seed
        )
    for parameter in cloned.parameters():
        parameter.requires_grad_(False)
    trainable = list(cloned.reft_overlays.parameters())
    for parameter in trainable:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
        betas=(float(params["adam_beta1"]), float(params["adam_beta2"])),
        eps=float(params["adam_epsilon"]),
    )
    training_handle = handle.clone_with_model(cloned, stable_digest([step_id, "loreft-training"]))
    if ctx.model_runtime is None:
        raise RuntimeError("LoReFT training requires ModelRuntime")
    runtime = ctx.model_runtime.with_handle(training_handle)
    accumulation = int(params["gradient_accumulation_steps"])
    updates_per_epoch = max(1, math.ceil(len(data.records) / accumulation))
    total_updates = int(params["epochs"]) * updates_per_epoch
    warmup = int(total_updates * float(params["warmup_ratio"]))

    def scale(update: int) -> float:
        if update < warmup:
            return (update + 1) / max(1, warmup)
        return max(0.0, (total_updates - update) / max(1, total_updates - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    epoch_losses: list[float] = []
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cloned.train()
    optimizer.zero_grad(set_to_none=True)
    try:
        for _epoch in range(int(params["epochs"])):
            if params["shuffle"]:
                order = torch.randperm(len(data.records), generator=generator).tolist()
            else:
                order = list(range(len(data.records)))
            if params["drop_last"]:
                usable = len(order) - len(order) % int(params["batch_size"])
                order = order[:usable]
            if not order:
                raise ValueError("LoReFT drop_last removed every training record")
            losses: list[float] = []
            for position, record_index in enumerate(order):
                record = data.records[record_index]
                layout = shared_capture._record_layout(data, record)
                prompt_spans = layout.spans.get("prompt_span", ())
                if len(prompt_spans) != 1:
                    raise ValueError("LoReFT data requires exactly one prompt_span")
                prompt = prompt_spans[0]
                prefix_count = min(
                    int(params["positions"]["prefix_count"]), prompt.end - prompt.start
                )
                suffix_count = min(
                    int(params["positions"]["suffix_count"]), prompt.end - prompt.start
                )
                positions = list(range(prompt.start, prompt.start + prefix_count))
                suffix_start = max(prompt.start + prefix_count, prompt.end - suffix_count)
                positions.extend(range(suffix_start, prompt.end))
                cloned.reft_active_positions = {str(layer): positions for layer in params["layers"]}
                ids, mask = shared_capture._layout_tensors(runtime, layout)
                output = runtime.forward(ids, attention_mask=mask)
                targets = list(range(max(1, prompt.end), len(layout.input_ids)))
                if not targets:
                    raise ValueError("LoReFT record has no completion tokens after prompt_span")
                prediction_indices = torch.tensor(
                    [index - 1 for index in targets], dtype=torch.long, device=runtime.device
                )
                target_indices = torch.tensor(targets, dtype=torch.long, device=runtime.device)
                loss = F.cross_entropy(
                    output.logits[0].index_select(0, prediction_indices),
                    ids[0].index_select(0, target_indices),
                )
                if not torch.isfinite(loss):
                    raise ValueError("LoReFT training produced a non-finite loss")
                (loss / accumulation).backward()
                losses.append(float(loss.detach()))
                if (position + 1) % accumulation == 0 or position + 1 == len(order):
                    torch.nn.utils.clip_grad_norm_(trainable, float(params["max_grad_norm"]))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            epoch_losses.append(float(np.mean(losses)))
    finally:
        cloned.reft_active_positions = None
    cloned.eval()
    overlay_rows = []
    for layer in params["layers"]:
        overlay = cloned.reft_overlays[str(layer)]
        overlay_rows.append(
            {
                "layer": int(layer),
                "rotation": overlay.rotation.detach().float().cpu().tolist(),
                "learned_source": overlay.learned_source.detach().float().cpu().tolist(),
                "bias": overlay.bias.detach().float().cpu().tolist(),
            }
        )
    intervention = {
        "method": "loreft",
        "layers": params["layers"],
        "component": "layer.output",
        "rank": rank,
        "overlays": overlay_rows,
        "positions": params["positions"],
        "base_model_fingerprint": handle.fingerprint,
        "training_records": len(data.records),
        "epoch_losses": epoch_losses,
        "algorithm": "loreft-affine-subspace-adamw/v1",
    }
    intervention["fingerprint"] = stable_digest(intervention)
    derived = handle.clone_with_model(cloned, intervention["fingerprint"])
    return {
        "intervention": _artifact(
            "RepresentationIntervention",
            intervention,
            step_id,
            "reft.train_intervention",
            ctx=ctx,
            model=handle,
            data=data,
        ),
        "model": _derived_model_artifact(
            ctx,
            derived,
            step_id,
            "reft.train_intervention",
            kind="loreft_overlay",
            provenance={
                "intervention_fingerprint": intervention["fingerprint"],
                "layers": params["layers"],
                "rank": rank,
                "positions": params["positions"],
                "seed": seed,
            },
        ),
    }
