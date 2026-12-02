from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact, stable_digest
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.models.handle import clone_model
from mi.operators.shared import capture as shared_capture
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.derived_models import _derived_model_artifact, _model
from mi.operators.shared.directions import _direction_values
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext


@contextmanager
def _isolated_module_seed(seed: int):
    """Seed adapter construction without leaking CPU or Ascend RNG state."""
    cpu_state = torch.random.get_rng_state()
    npu = getattr(torch, "npu", None)
    npu_states = None
    if npu is not None and hasattr(npu, "is_available") and npu.is_available():
        npu_states = npu.get_rng_state_all()
    try:
        torch.manual_seed(seed)
        if npu is not None and npu_states is not None:
            npu.manual_seed_all(seed)
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if npu is not None and npu_states is not None:
            npu.set_rng_state_all(npu_states)


def finetune_with_direction_intervention(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, handle = _data(inputs), _model(ctx, inputs)
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as error:
        raise RuntimeError("finetune_with_direction_intervention requires peft") from error
    cloned = clone_model(handle)
    adapter = params["adapter"]
    config = LoraConfig(
        r=int(adapter["rank"]),
        lora_alpha=int(adapter["alpha"]),
        lora_dropout=float(adapter["dropout"]),
        target_modules=list(adapter["target_modules"]),
        bias=adapter["bias"],
        task_type="CAUSAL_LM",
    )
    try:
        with _isolated_module_seed(ctx.seed_for(step_id)):
            trained = get_peft_model(cast(Any, cloned), config)
    except Exception as error:
        raise ValueError("model does not expose the requested LoRA target modules") from error
    if ctx.model_runtime is None:
        raise RuntimeError("direction-steered fine-tuning requires ModelRuntime")
    direction_payload = _payload(inputs["direction"])
    if direction_payload.get("model_fingerprint") != handle.fingerprint:
        raise ValueError("training direction does not match the base model")
    if direction_payload.get("tokenizer_fingerprint") != ctx.tokenizer.fingerprint:
        raise ValueError("training direction tokenizer does not match the runtime tokenizer")
    direction = _direction_values(inputs["direction"])
    identity = {
        "base": handle.fingerprint,
        "direction": getattr(
            inputs["direction"], "fingerprint", stable_digest(_payload(inputs["direction"]))
        ),
        "adapter": adapter,
        "epochs": params["epochs"],
        "records": len(data.records),
    }
    training_model = cast(Any, trained).get_base_model()
    training_handle = handle.clone_with_model(
        training_model, stable_digest({**identity, "phase": "train"})
    )
    runtime = ctx.model_runtime.with_handle(training_handle)
    coordinate = ModelCoordinate(
        ModelComponent(params["target_component"]), int(params["target_layer"])
    )
    trainable = [parameter for parameter in trained.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("LoRA configuration produced no trainable parameters")
    optimizer = torch.optim.AdamW(trainable, lr=float(params["learning_rate"]))
    accumulation = int(params["gradient_accumulation_steps"])
    updates_per_epoch = max(1, math.ceil(len(data.records) / accumulation))
    total_updates = int(params["epochs"]) * updates_per_epoch

    def learning_rate_scale(update: int) -> float:
        if params["scheduler"] == "constant":
            return 1.0
        return max(0.0, 1.0 - update / max(1, total_updates))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)

    def target_positions(layout: Any) -> list[int]:
        selector = params["tokens"]
        valid = list(layout.valid_positions)
        if selector == "all_valid" or selector == {"mode": "all_valid"}:
            return valid
        if isinstance(selector, dict) and selector.get("mode") == "span":
            spans = layout.spans.get(str(selector.get("field")), ())
            if len(spans) != 1:
                raise ValueError("training intervention span must resolve exactly once")
            return list(range(spans[0].start, spans[0].end))
        if selector in {"last", "last_valid"}:
            return valid[-1:]
        raise ValueError("unsupported training intervention token selector")

    def completion_loss(logits: torch.Tensor, ids: torch.Tensor, layout: Any) -> torch.Tensor:
        spans = layout.spans.get("target_span", ())
        if len(spans) != 1:
            raise ValueError("fine-tuning data requires exactly one target_span")
        selected = [index for index in range(spans[0].start, spans[0].end) if index > 0]
        if not selected:
            raise ValueError("target_span contains no teacher-forced completion token")
        prediction_indices = torch.tensor(
            [index - 1 for index in selected], dtype=torch.long, device=logits.device
        )
        target_indices = torch.tensor(selected, dtype=torch.long, device=ids.device)
        return F.cross_entropy(
            logits[0].index_select(0, prediction_indices),
            ids[0].index_select(0, target_indices),
        )

    def steered_loss(record: dict[str, Any]) -> torch.Tensor:
        layout = shared_capture._record_layout(data, record)
        ids, mask = shared_capture._layout_tensors(runtime, layout)
        positions = target_positions(layout)

        def steer(value: torch.Tensor) -> torch.Tensor:
            vector = direction.to(device=value.device, dtype=value.dtype)
            if vector.ndim != 1 or vector.shape[0] != value.shape[-1]:
                raise ValueError(
                    "training direction feature dimension does not match model hidden size"
                )
            result = value.clone()
            result[:, positions, :] += float(params["strength"]) * vector
            return result

        with runtime.replace(coordinate, steer):
            output = runtime.forward(ids, attention_mask=mask)
        return completion_loss(output.logits, ids, layout)

    epoch_losses: list[float] = []
    trained.train()
    optimizer.zero_grad(set_to_none=True)
    generator = torch.Generator(device="cpu").manual_seed(ctx.seed_for(step_id))
    for _epoch in range(int(params["epochs"])):
        order = torch.randperm(len(data.records), generator=generator).tolist()
        losses: list[float] = []
        for position, record_index in enumerate(order):
            loss = steered_loss(data.records[record_index])
            if not torch.isfinite(loss):
                raise ValueError("direction-steered training produced a non-finite loss")
            (loss / accumulation).backward()
            losses.append(float(loss.detach()))
            if (position + 1) % accumulation == 0 or position + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        epoch_losses.append(float(np.mean(losses)))
    trained.eval()

    validation_loss = None
    if inputs.get("validation_data") is not None:
        validation_data = _data(inputs, "validation_data")
        original_data = data
        data = validation_data
        with torch.no_grad():
            values = [float(steered_loss(record)) for record in validation_data.records]
        data = original_data
        validation_loss = float(np.mean(values))

    final_identity = {
        **identity,
        "epoch_losses": epoch_losses,
        "validation_loss": validation_loss,
        "algorithm": "direction-steered-lora-adamw/v1",
    }
    merge_and_unload = getattr(trained, "merge_and_unload", None)
    published_model: torch.nn.Module = cast(
        torch.nn.Module,
        merge_and_unload() if callable(merge_and_unload) else cast(torch.nn.Module, trained),
    )
    published_model.eval()
    derived = handle.clone_with_model(published_model, stable_digest(final_identity))
    report = {
        "status": "trained",
        "training_records": len(data.records),
        "validation_records": len(_data(inputs, "validation_data").records)
        if inputs.get("validation_data") is not None
        else 0,
        "epochs": params["epochs"],
        "adapter": adapter,
        "epoch_losses": epoch_losses,
        "validation_loss": validation_loss,
        "loss_trend": (validation_loss - epoch_losses[-1] if validation_loss is not None else None),
        "optimizer_steps": total_updates,
    }
    return {
        "model": _derived_model_artifact(
            ctx,
            derived,
            step_id,
            "finetune_with_direction_intervention",
            kind="direction_steered_lora",
            provenance=final_identity,
        ),
        "report": _artifact(
            "DirectionSteeredTrainingReport",
            report,
            step_id,
            "finetune_with_direction_intervention",
            ctx=ctx,
            model=handle,
            data=data,
        ),
    }
