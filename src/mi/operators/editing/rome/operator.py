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
from mi.operators.editing._shared import _moment_payload, _templates, _validate_moment
from mi.operators.shared.artifacts import _asset_values
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.capture import (
    _capture,
    _continuation_ids,
    _subject_position,
    _tensor,
)
from mi.operators.shared.inputs import _paper_dataset as _dataset
from mi.operators.shared.runtime import _model_scope
from mi.operators.shared.runtime import _paper_runtime as _runtime
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime


def _rome_preconditioned_key(moment: torch.Tensor, key: torch.Tensor, solver: str) -> torch.Tensor:
    try:
        if solver == "repository_inverse":
            solved = (torch.inverse(moment).float() @ key.float().unsqueeze(1)).squeeze()
        elif solver == "stable_solve":
            ridge = 1e-6 * moment.diag().abs().mean().clamp_min(1.0)
            solved = torch.linalg.solve(
                moment
                + ridge * torch.eye(moment.shape[0], dtype=moment.dtype, device=moment.device),
                key.to(moment.dtype),
            )
        else:
            raise ValueError(f"unsupported ROME preconditioning solver: {solver}")
    except RuntimeError as error:
        raise ValueError("ROME preconditioned key is numerically unsafe") from error
    if not torch.isfinite(solved).all() or solved.norm() <= 1e-12:
        raise ValueError("ROME preconditioned key is numerically unsafe")
    return (solved / solved.norm()).to(key.dtype)


def _target_nll(
    runtime: ModelRuntime,
    context: str,
    target: str,
    *,
    replacement_coordinate: ModelCoordinate | None = None,
    position: int | None = None,
    delta: torch.Tensor | None = None,
) -> torch.Tensor:
    prefix, target_ids = _continuation_ids(runtime, context, target)
    joint = [*prefix, *target_ids]

    def add_delta(value: torch.Tensor) -> torch.Tensor:
        assert position is not None and delta is not None
        candidate = value.clone()
        candidate[:, position, :] = candidate[:, position, :] + delta
        return candidate

    with ExitStack() as stack:
        if replacement_coordinate is not None:
            stack.enter_context(runtime.replace(replacement_coordinate, add_delta))
        output = runtime.forward(_tensor(runtime, joint))
    start = len(prefix) - 1
    logits = output.logits[:, start : start + len(target_ids), :]
    labels = torch.tensor(target_ids, device=runtime.device)
    return F.cross_entropy(logits[0], labels, reduction="mean")


def _log_probs_at_position(logits: torch.Tensor, position: int) -> torch.Tensor:
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError("preservation logits must have shape [1, sequence, vocabulary]")
    if position < 0 or position >= logits.shape[1]:
        raise ValueError("preservation position is out of range")
    return F.log_softmax(logits[0, position], dim=-1)


def _preservation_kl(clean_log: torch.Tensor, edited_log: torch.Tensor) -> torch.Tensor:
    # Match the fixed ROME/MEMIT commits exactly.  With ``log_target=True``,
    # PyTorch interprets the first argument as log q and the second as log p,
    # so this computes KL(p_edited || p_clean).
    return F.kl_div(clean_log, edited_log, log_target=True, reduction="sum")


def _optimize_delta(
    runtime: ModelRuntime,
    record: dict[str, Any],
    contexts: list[str],
    *,
    coordinate: ModelCoordinate,
    initial: torch.Tensor,
    params: dict[str, Any],
) -> torch.Tensor:
    subject = record["subject"]
    target = str(record["target"])
    positions = [_subject_position(runtime, text, subject) for text in contexts]
    preservation = str(params.get("preservation_template", "{subject} is a")).format(
        subject=subject
    )
    preservation_position = _subject_position(runtime, preservation, subject)
    preservation_ids = runtime.tokenizer.encode(preservation)
    with torch.no_grad():
        clean_logits = runtime.forward(_tensor(runtime, preservation_ids)).logits
        clean_log = _log_probs_at_position(clean_logits, preservation_position)

    delta = torch.zeros_like(initial, requires_grad=True)
    # Keep the tiny/offline parity path stable across PyTorch releases.  Adam's
    # default may select foreach or fused kernels depending on version/device;
    # those paths can diverge enough in this short optimization to change the
    # direction of a weak golden trend.
    optimizer = torch.optim.Adam(
        [delta],
        lr=float(params.get("learning_rate", 0.5)),
        foreach=False,
        fused=False,
    )
    initial_norm = initial.detach().norm().clamp_min(1e-12)
    steps = int(params.get("optimization_steps", 20))
    for iteration in range(steps):
        optimizer.zero_grad(set_to_none=True)
        losses = [
            _target_nll(
                runtime,
                text,
                target,
                replacement_coordinate=coordinate,
                position=position,
                delta=delta,
            )
            for text, position in zip(contexts, positions, strict=True)
        ]

        def add_preservation(value: torch.Tensor) -> torch.Tensor:
            candidate = value.clone()
            candidate[:, preservation_position, :] += delta
            return candidate

        with runtime.replace(coordinate, add_preservation):
            edited_logits = runtime.forward(_tensor(runtime, preservation_ids)).logits
        edited_log = _log_probs_at_position(edited_logits, preservation_position)
        kl = _preservation_kl(clean_log, edited_log)
        regularizer = delta.norm() / initial_norm.square()
        loss = (
            torch.stack(losses).mean()
            + float(params.get("kl_factor", 0.0625)) * kl
            + float(params.get("weight_decay", 0.5)) * regularizer
        )
        if not torch.isfinite(loss):
            raise ValueError("target value optimization produced a non-finite loss")
        threshold = params.get("early_stop_loss", 0.05)
        if threshold is not None and float(loss.detach()) < float(threshold):
            break
        # The fixed ROME/MEMIT implementations use the final iteration to
        # evaluate the optimized target without taking another Adam step.
        if iteration == steps - 1:
            break
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            limit = float(params.get("clamp_norm_factor", 4.0)) * initial_norm
            norm = delta.norm()
            if norm > limit:
                delta.mul_(limit / norm)
    return (initial + delta.detach()).detach()


def rome_compute_update(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    if len(data.records) != 1:
        raise ValueError("ROME requires exactly one edit record")
    record = data.records[0]
    layer = int(params["layer"])
    moment = _validate_moment(_moment_payload(inputs["moment"]), runtime, layer)
    groups = _templates(inputs)
    contexts = [template.format(input=record["input"]) for template in groups[0]]
    subject_positions = [
        _subject_position(runtime, text, record.get("subject")) for text in contexts
    ]
    key_coordinate = ModelCoordinate(ModelComponent.MLP_POST_ACTIVATION, layer)
    output_coordinate = ModelCoordinate(ModelComponent.MLP_OUTPUT, layer)
    request_text = str(record["input"])
    request_position = _subject_position(runtime, request_text, record.get("subject"))

    with _model_scope(runtime, gradients=True):
        keys = [
            _capture(runtime, runtime.tokenizer.encode(text), key_coordinate)[0, position]
            for text, position in zip(contexts, subject_positions, strict=True)
        ]
        key = torch.stack(keys).mean(0)
        if moment.shape[0] != key.numel():
            raise ValueError("moment feature dimension does not match ROME key")
        direction = _rome_preconditioned_key(
            moment, key, str(params.get("preconditioning_solver", "stable_solve"))
        )
        request_ids = runtime.tokenizer.encode(request_text)
        request_key = _capture(runtime, request_ids, key_coordinate)[0, request_position]
        initial = _capture(runtime, request_ids, output_coordinate)[0, request_position]
        target_value = _optimize_delta(
            runtime,
            record,
            contexts,
            coordinate=output_coordinate,
            initial=initial,
            params=params,
        )
        denominator = torch.dot(request_key, direction)
        if not torch.isfinite(denominator) or denominator.abs() <= 1e-12:
            raise ValueError("ROME rank-one denominator is numerically unsafe")
        # ``mlp.output`` is the value after the output projection (including its
        # bias) and before the residual addition.  The rank-one update changes
        # only the projection weight, so it must contribute exactly the desired
        # change from the observed output.  Subtracting ``W @ key`` here would
        # add the unchanged projection bias a second time on biased backends.
        residual = target_value - initial
        delta = torch.outer(residual / denominator, direction).float().cpu()

    coordinate = ParameterCoordinate(ModelParameterComponent.MLP_OUTPUT_PROJECTION, layer)
    payload: dict[str, Any] = {
        "base_model_fingerprint": runtime.handle.fingerprint,
        "method": "rome",
        "request_ids": [record["id"]],
        "updates": [
            {
                "parameter": coordinate.to_dict(),
                "shape": list(delta.shape),
                "delta": delta.tolist(),
                "rank": 1,
            }
        ],
    }
    payload["fingerprint"] = stable_digest(payload)
    outputs = {
        "updates": _artifact(
            "WeightUpdateSet",
            payload,
            step_id,
            "rome.compute_update",
            runtime=runtime,
            data=data,
            assets=_asset_values(inputs.get("contexts")),
        )
    }
    if bool(params.get("emit_diagnostics", False)):
        outputs["diagnostics"] = _artifact(
            "RomeUpdateDiagnostics",
            {
                "layer": layer,
                "request_id": record["id"],
                "request_token_ids": request_ids,
                "request_subject_position": request_position,
                "context_subject_positions": subject_positions,
                "division_factor": float(denominator.detach().cpu()),
                "raw_key": save_tensor_sidecar(ctx, key, dtype="float32"),
                "preconditioned_key": save_tensor_sidecar(ctx, direction, dtype="float32"),
                "right_vector": save_tensor_sidecar(ctx, residual / denominator, dtype="float32"),
                "request_key": save_tensor_sidecar(ctx, request_key, dtype="float32"),
                "current_output": save_tensor_sidecar(ctx, initial, dtype="float32"),
                "optimized_delta": save_tensor_sidecar(ctx, residual, dtype="float32"),
                "optimized_target": save_tensor_sidecar(ctx, target_value, dtype="float32"),
            },
            step_id,
            "rome.compute_update",
            runtime=runtime,
            data=data,
            assets=_asset_values(inputs.get("contexts")),
        )
    return outputs
