from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact
from mi.operators.shared import capture as shared_capture
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _layers
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def score_attention_head_perturbations(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), shared_runtime._runtime(ctx, inputs)
    layers = _layers(runtime, params["layers"])
    requested_heads = params["heads"]
    head_count = runtime.attention_head_count(params["stage"])
    heads = (
        list(range(head_count))
        if requested_heads == "all"
        else [int(value) for value in requested_heads]
    )
    if (
        not heads
        or len(heads) != len(set(heads))
        or any(value < 0 or value >= head_count for value in heads)
    ):
        raise ValueError("attention heads must be unique and valid for the requested stage")
    rows = []
    with shared_runtime._eval_mode(runtime), torch.inference_mode():
        for record in data.records:
            layout = shared_capture._record_layout(data, record)
            ids, mask = shared_capture._layout_tensors(runtime, layout)
            valid = list(layout.valid_positions)
            baseline = runtime.forward(ids, attention_mask=mask).logits[0, valid].float()
            baseline_probability = torch.softmax(baseline, dim=-1)
            for layer in layers:
                for head in heads:

                    def replace(value: torch.Tensor) -> torch.Tensor:
                        return value * (
                            0.0 if params["mode"] == "zero" else float(params["scale_factor"])
                        )

                    with runtime.replace_attention_head(layer, head, params["stage"], replace):
                        changed = runtime.forward(ids, attention_mask=mask).logits[0, valid].float()
                    if params["metric"] in {"next_token_kl", "forward_kl"}:
                        positions = (
                            [-1] if params["metric"] == "next_token_kl" else list(range(len(valid)))
                        )
                        divergences = []
                        for position in positions:
                            divergences.append(
                                F.kl_div(
                                    F.log_softmax(changed[position], dim=-1),
                                    baseline_probability[position],
                                    reduction="sum",
                                )
                            )
                        value = float(torch.stack(divergences).mean())
                    else:
                        value = float((changed - baseline).abs().mean())
                    if not math.isfinite(value) or value < -max(float(params["epsilon"]), 1e-6):
                        raise ValueError("attention head perturbation produced an invalid score")
                    value = max(0.0, value)
                    rows.append(
                        {
                            "record_id": record["id"],
                            "layer": layer,
                            "head": head,
                            "score": value,
                            "stage": params["stage"],
                        }
                    )
    return {
        "scores": _artifact(
            "HeadPerturbationScoreTable",
            {"rows": rows},
            step_id,
            "score_attention_head_perturbations",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
