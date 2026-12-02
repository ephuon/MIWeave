from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact, stable_digest
from mi.core.tensor_sidecars import save_tensor_sidecar
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
    ModelParameterComponent,
    ParameterCoordinate,
)
from mi.models.handle import clone_model
from mi.operators.editing._shared import _moment_payload, _templates, _validate_moment
from mi.operators.shared.artifacts import _asset_values
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.capture import (
    _continuation_ids,
    _subject_position,
)
from mi.operators.shared.inputs import _paper_dataset as _dataset
from mi.operators.shared.runtime import _model_scope
from mi.operators.shared.runtime import _paper_runtime as _runtime
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime


def _capture_memit_representations(
    runtime: ModelRuntime,
    contexts: list[str],
    subjects: list[str],
    coordinate: ModelCoordinate,
) -> torch.Tensor:
    if not contexts or len(contexts) != len(subjects):
        raise ValueError("MEMIT representation contexts and subjects must align")
    if runtime.tokenizer.padding_side != "right":
        raise ValueError("fixed-repository MEMIT representation capture requires right padding")

    positions = [
        _subject_position(runtime, context, subject)
        for context, subject in zip(contexts, subjects, strict=True)
    ]
    selected: list[torch.Tensor] = []
    for start in range(0, len(contexts), 128):
        batch_contexts = contexts[start : start + 128]
        batch_positions = positions[start : start + 128]
        encoded = [
            runtime.tokenizer.encode(context, add_special_tokens=True) for context in batch_contexts
        ]
        if any(not values for values in encoded):
            raise ValueError("MEMIT representation context must encode to at least one token")
        width = max(len(values) for values in encoded)
        input_ids = torch.full(
            (len(encoded), width),
            runtime.tokenizer.pad_token_id,
            dtype=torch.long,
            device=runtime.device,
        )
        attention_mask = torch.zeros_like(input_ids)
        for row, values in enumerate(encoded):
            input_ids[row, : len(values)] = torch.tensor(
                values, dtype=torch.long, device=runtime.device
            )
            attention_mask[row, : len(values)] = 1

        with runtime.capture(coordinate) as captured:
            runtime.forward(
                input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
        if len(captured) != 1:
            raise RuntimeError(f"MEMIT capture produced {len(captured)} tensors for {coordinate}")
        selected.extend(captured[0][row, position] for row, position in enumerate(batch_positions))
    return torch.stack(selected)


def _memit_repository_solve(
    moment: torch.Tensor,
    keys: torch.Tensor,
    target_error: torch.Tensor,
    *,
    moment_weight: float,
    remaining_layers: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if remaining_layers <= 0:
        raise ValueError("MEMIT remaining layer count must be positive")
    solve_moment = moment.detach().to(device="cpu", dtype=torch.float64)
    solve_keys = keys.detach().to(device="cpu", dtype=torch.float64)
    solve_error = target_error.detach().to(device="cpu", dtype=torch.float64)
    system = moment_weight * solve_moment + solve_keys @ solve_keys.T
    solved_keys = torch.linalg.solve(system, solve_keys)
    residual = solve_error / remaining_layers
    public_update = (residual @ solved_keys.T).to(torch.float32)
    return solved_keys, residual, public_update


def _optimize_memit_target(
    runtime: ModelRuntime,
    record: dict[str, Any],
    contexts: list[str],
    *,
    coordinate: ModelCoordinate,
    params: dict[str, Any],
) -> torch.Tensor:
    if not contexts:
        raise ValueError("MEMIT target optimization requires at least one context")
    if runtime.tokenizer.padding_side != "right":
        raise ValueError("fixed-repository MEMIT target optimization requires right padding")
    if coordinate.layer is None:
        raise ValueError("MEMIT target coordinate requires a layer")

    subject = record["subject"]
    target_ids = runtime.tokenizer.encode(str(record["target"]), add_special_tokens=True)
    if not target_ids:
        raise ValueError("MEMIT target must encode to at least one token")
    target_prefix = runtime.tokenizer.decode(target_ids[:-1])
    rewrite_prompts = [f"{context}{target_prefix}" for context in contexts]
    preservation = str(params.get("preservation_template", "{subject} is a")).format(
        subject=subject
    )
    prompts = [*rewrite_prompts, preservation]
    positions = [_subject_position(runtime, prompt, subject) for prompt in prompts]
    encoded = [runtime.tokenizer.encode(prompt, add_special_tokens=True) for prompt in prompts]
    lengths = [len(values) for values in encoded]
    width = max(lengths)
    input_ids = torch.full(
        (len(encoded), width),
        runtime.tokenizer.pad_token_id,
        dtype=torch.long,
        device=runtime.device,
    )
    attention_mask = torch.zeros_like(input_ids)
    for row, values in enumerate(encoded):
        length = len(values)
        input_ids[row, :length] = torch.tensor(values, dtype=torch.long, device=runtime.device)
        attention_mask[row, :length] = 1

    target_tensor = torch.tensor(target_ids, dtype=torch.long, device=runtime.device)
    rewrite_targets = torch.full(
        (len(rewrite_prompts), width),
        -100,
        dtype=torch.long,
        device=runtime.device,
    )
    for row, length in enumerate(lengths[: len(rewrite_prompts)]):
        rewrite_targets[row, length - len(target_ids) : length] = target_tensor

    config = runtime.model.config
    if isinstance(config, dict):
        hidden_size = config.get("n_embd") or config.get("hidden_size")
    else:
        hidden_size = getattr(config, "n_embd", None) or getattr(config, "hidden_size", None)
    if not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError("MEMIT model does not expose a positive hidden size")

    lm_head = getattr(runtime.model, "lm_head", None)
    lm_weight_value = getattr(lm_head, "weight", None)
    if not isinstance(lm_head, torch.nn.Module) or not isinstance(lm_weight_value, torch.Tensor):
        raise ValueError("MEMIT model does not expose lm_head.weight")
    lm_weight = lm_weight_value.T
    lm_bias_value = getattr(lm_head, "bias", None)
    if lm_bias_value is None:
        lm_bias = next(runtime.model.parameters()).new_zeros(runtime.tokenizer.vocab_size)
    elif isinstance(lm_bias_value, torch.Tensor):
        lm_bias = lm_bias_value
    else:
        raise ValueError("MEMIT model lm_head.bias must be a tensor or None")

    delta = torch.zeros(hidden_size, device=runtime.device, requires_grad=True)
    optimizer = torch.optim.Adam(
        [delta],
        lr=float(params.get("learning_rate", 0.5)),
    )
    loss_coordinate = ModelCoordinate(
        ModelComponent.LAYER_OUTPUT,
        max(runtime.num_layers - 1, coordinate.layer),
    )
    target_initial: torch.Tensor | None = None
    clean_log_probs: torch.Tensor | None = None
    loss_outputs: list[torch.Tensor] = []

    def add_delta(value: torch.Tensor) -> torch.Tensor:
        nonlocal target_initial
        if target_initial is None:
            target_initial = value[0, positions[0]].detach().clone()
        for row, position in enumerate(positions):
            value[row, position, :] += delta
        if loss_coordinate == coordinate:
            loss_outputs.append(value)
        return value

    def capture_loss_output(value: torch.Tensor) -> torch.Tensor:
        loss_outputs.append(value)
        return value

    steps = int(params.get("optimization_steps", 20))
    for iteration in range(steps):
        optimizer.zero_grad()
        loss_outputs.clear()
        with ExitStack() as stack:
            stack.enter_context(runtime.replace(coordinate, add_delta))
            if loss_coordinate != coordinate:
                stack.enter_context(runtime.replace(loss_coordinate, capture_loss_output))
            output = runtime.forward(
                input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
        if target_initial is None or len(loss_outputs) != 1:
            raise RuntimeError("MEMIT target optimization did not capture model outputs")

        kl_logits = output.logits[-1, positions[-1], :].unsqueeze(0)
        kl_log_probs = F.log_softmax(kl_logits, dim=1)
        if clean_log_probs is None:
            clean_log_probs = kl_log_probs.detach().clone()

        full_repr = loss_outputs[0][: len(rewrite_prompts)]
        log_probs = F.log_softmax(
            runtime.final_norm(full_repr) @ lm_weight + lm_bias,
            dim=2,
        )
        selected = torch.gather(
            log_probs,
            2,
            torch.where(rewrite_targets != -100, rewrite_targets, 0).unsqueeze(2),
        ).squeeze(2)
        mask = (rewrite_targets != -100).float()
        nll_each = -(selected * mask).sum(1) / target_tensor.size(0)
        nll = nll_each.mean()
        kl = float(params.get("kl_factor", 0.0625)) * F.kl_div(
            clean_log_probs,
            kl_log_probs,
            log_target=True,
            reduction="batchmean",
        )
        regularizer = float(params.get("weight_decay", 0.5)) * (
            delta.norm() / target_initial.norm().square()
        )
        loss = nll + kl + regularizer
        if not torch.isfinite(loss):
            raise ValueError("target value optimization produced a non-finite loss")
        threshold = params.get("early_stop_loss", 0.05)
        if threshold is not None and bool(loss.detach() < float(threshold)):
            break
        if iteration == steps - 1:
            break

        loss.backward()
        optimizer.step()
        max_norm = float(params.get("clamp_norm_factor", 4.0)) * target_initial.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()

    if target_initial is None:
        raise RuntimeError("MEMIT target optimization did not execute")
    return (target_initial + delta).detach()


def memit_compute_updates(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, base_runtime = _dataset(inputs), _runtime(ctx, inputs)
    if not data.records:
        raise ValueError("MEMIT requires at least one edit record")
    ids = [record["id"] for record in data.records]
    if len(ids) != len({str(value) for value in ids}):
        raise ValueError("MEMIT record IDs must be unique")
    coordinates: set[tuple[str, str]] = set()
    prompts: set[str] = set()
    for record in data.records:
        coordinate = (str(record.get("subject", "")), str(record.get("edit_key", "")))
        if not all(coordinate) or coordinate in coordinates:
            raise ValueError("MEMIT edit coordinates must be non-empty and unique")
        coordinates.add(coordinate)
        prompt = str(record["input"])
        if prompt in prompts:
            raise ValueError("MEMIT prompts must be unique")
        prompts.add(prompt)
        _continuation_ids(base_runtime, prompt, str(record["target"]))

    layers = [int(value) for value in params["layers"]]
    moment_values = inputs["moments"]
    if not isinstance(moment_values, list) or len(moment_values) != len(layers):
        raise ValueError("MEMIT requires exactly one moment per target layer")
    moments = [
        _validate_moment(_moment_payload(value), base_runtime, layer)
        for value, layer in zip(moment_values, layers, strict=True)
    ]
    template_groups = _templates(inputs, many=True)
    rendered: list[list[list[str]]] = []
    for record in data.records:
        rendered.append(
            [
                [template.format(input=record["input"]) for template in group]
                for group in template_groups
            ]
        )

    top_layer = layers[-1]
    target_coordinate = ModelCoordinate(ModelComponent.LAYER_OUTPUT, top_layer)
    targets: list[torch.Tensor] = []
    with _model_scope(base_runtime, gradients=True):
        for record, groups in ctx.track(
            zip(data.records, rendered, strict=True),
            label="memit_target_optimization",
            total=len(data.records),
            unit="edits",
        ):
            targets.append(
                _optimize_memit_target(
                    base_runtime,
                    record,
                    [item for group in groups for item in group],
                    coordinate=target_coordinate,
                    params=params,
                )
            )
    target_matrix = torch.stack(targets, dim=1)

    working_model = clone_model(base_runtime.handle)
    working_handle = base_runtime.handle.clone_with_model(
        working_model, stable_digest({"method": "memit-work", "requests": ids})
    )
    runtime = base_runtime.with_handle(working_handle)
    update_items: list[dict[str, Any]] = []
    diagnostic_layers: list[dict[str, Any]] = []
    for index, (layer, moment) in enumerate(
        ctx.track(
            zip(layers, moments, strict=True),
            label="memit_update_layers",
            total=len(layers),
            unit="layers",
        )
    ):
        key_coordinate = ModelCoordinate(ModelComponent.MLP_POST_ACTIVATION, layer)
        key_contexts = [text for groups in rendered for group in groups for text in group]
        key_subjects = [
            str(record["subject"])
            for record, groups in zip(data.records, rendered, strict=True)
            for group in groups
            for _ in group
        ]
        with _model_scope(runtime):
            context_keys = _capture_memit_representations(
                runtime,
                key_contexts,
                key_subjects,
                key_coordinate,
            )
            keys = []
            offset = 0
            for groups in rendered:
                group_keys = []
                for group in groups:
                    group_keys.append(context_keys[offset : offset + len(group)].mean(0))
                    offset += len(group)
                keys.append(torch.stack(group_keys).mean(0))
            key_matrix = torch.stack(keys, dim=1)
            current_matrix = _capture_memit_representations(
                runtime,
                [str(record["input"]) for record in data.records],
                [str(record["subject"]) for record in data.records],
                target_coordinate,
            ).T
        target_error = target_matrix.to(torch.float32) - current_matrix.to(torch.float32)
        solved, residual, public_delta = _memit_repository_solve(
            moment,
            key_matrix,
            target_error,
            moment_weight=float(params["moment_weight"]),
            remaining_layers=len(layers) - index,
        )
        if not torch.isfinite(public_delta).all():
            raise ValueError("MEMIT solve produced non-finite values")
        parameter_coordinate = ParameterCoordinate(
            ModelParameterComponent.MLP_OUTPUT_PROJECTION, layer
        )
        name, parameter = runtime.resolve_parameter(parameter_coordinate)
        storage_delta = runtime.public_delta_to_storage(parameter_coordinate, public_delta)
        with torch.no_grad():
            parameter.add_(storage_delta.to(parameter.device, parameter.dtype))
        public_delta_sidecar = save_tensor_sidecar(ctx, public_delta, dtype="float32")
        update_items.append(
            {
                "parameter": parameter_coordinate.to_dict(),
                "shape": list(public_delta.shape),
                "delta": public_delta_sidecar,
            }
        )
        if bool(params.get("emit_diagnostics", False)):
            diagnostic_layers.append(
                {
                    "layer": layer,
                    "keys": save_tensor_sidecar(ctx, key_matrix.T, dtype="float32"),
                    "current_output": save_tensor_sidecar(ctx, current_matrix.T, dtype="float32"),
                    "residual": save_tensor_sidecar(ctx, residual, dtype="float64"),
                    "solved_keys": save_tensor_sidecar(ctx, solved, dtype="float64"),
                    "public_update": public_delta_sidecar,
                }
            )

    payload = {
        "base_model_fingerprint": base_runtime.handle.fingerprint,
        "method": "memit",
        "request_ids": ids,
        "updates": update_items,
    }
    payload["fingerprint"] = stable_digest(
        {
            **payload,
            "updates": [
                {
                    **item,
                    "delta": {key: value for key, value in item["delta"].items() if key != "path"},
                }
                for item in update_items
            ],
        }
    )
    outputs = {
        "updates": _artifact(
            "WeightUpdateSet",
            payload,
            step_id,
            "memit.compute_updates",
            runtime=base_runtime,
            data=data,
            assets=_asset_values(inputs.get("contexts")),
        )
    }
    if bool(params.get("emit_diagnostics", False)):
        outputs["diagnostics"] = _artifact(
            "MemitUpdateDiagnostics",
            {
                "request_ids": ids,
                "layers": diagnostic_layers,
                "optimized_targets": save_tensor_sidecar(ctx, target_matrix.T, dtype="float32"),
                "solve_dtype": "float64",
            },
            step_id,
            "memit.compute_updates",
            runtime=base_runtime,
            data=data,
            assets=_asset_values(inputs.get("contexts")),
        )
    return outputs
