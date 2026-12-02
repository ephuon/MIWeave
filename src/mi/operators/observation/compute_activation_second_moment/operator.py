from __future__ import annotations

import random
from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.capture import _capture_many, _coordinate, _layout_tensors, _record_layout
from mi.operators.shared.inputs import _dataset
from mi.operators.shared.runtime import _eval_mode, _runtime
from mi.runtime.context import ExecutionContext


def compute_activation_second_moment(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    coordinate = _coordinate(str(params["component"]), int(params["layer"]))
    records = list(data.records)
    sample_size = params.get("sample_size")
    if sample_size is not None and int(sample_size) < len(records):
        if params.get("sample_mode", "random") == "random":
            generator = random.Random(ctx.seed_for(step_id))
            records = generator.sample(records, int(sample_size))
        else:
            records = records[: int(sample_size)]
    vectors = []
    with _eval_mode(runtime), torch.inference_mode():
        for record in ctx.track(records, label="second_moment", unit="records"):
            layout = _record_layout(data, record)
            ids, mask = _layout_tensors(runtime, layout)
            tensor = _capture_many(runtime, ids, mask, [coordinate])[coordinate]
            valid = torch.tensor(layout.valid_positions, device=tensor.device)
            vectors.append(tensor[0].index_select(0, valid).reshape(-1, tensor.shape[-1]))
    if not vectors:
        raise ValueError("second moment requires at least one activation vector")
    matrix = torch.cat(vectors).float()
    accumulation = matrix.double() if ctx.parallel_partial else matrix
    gram = accumulation.T @ accumulation
    moment = (gram / matrix.shape[0]).float()
    if not torch.isfinite(moment).all():
        raise ValueError("activation second moment contains non-finite values")
    payload = {
        "matrix": moment.cpu().tolist(),
        "layer": coordinate.layer,
        "component": coordinate.component.value,
        "token_count": matrix.shape[0],
        "base_model": runtime.handle.fingerprint,
        "model_fingerprint": runtime.handle.fingerprint,
    }
    if ctx.parallel_partial:
        payload["_parallel_gram"] = gram.cpu().tolist()
    return {
        "moment": _artifact(
            "ActivationSecondMoment",
            payload,
            step_id,
            "compute_activation_second_moment",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
