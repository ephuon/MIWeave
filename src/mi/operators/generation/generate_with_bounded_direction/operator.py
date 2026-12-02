from __future__ import annotations

from typing import Any

from mi.core.artifacts import Artifact, stable_digest
from mi.operators.generation.generate_text import operator as common
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.directions import _direction_values
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext


def generate_with_bounded_direction(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), shared_runtime._runtime(ctx, inputs)
    direction_set = _payload(inputs["directions"])
    source = next(
        (
            item
            for item in direction_set["directions"]
            if int(item["layer"]) == int(params["source_layer"])
        ),
        None,
    )
    if source is None:
        raise ValueError("direction set has no source_layer")
    if direction_set.get("model_fingerprint") != runtime.handle.fingerprint:
        raise ValueError("direction set model fingerprint does not match")
    if source.get("tokenizer_fingerprint") != ctx.tokenizer.fingerprint:
        raise ValueError("direction tokenizer fingerprint does not match")
    source_values = _direction_values(source)
    if float(source_values.norm()) == 0:
        raise ValueError("bounded direction must be nonzero")
    target_layers = [int(layer) for layer in params["target_layers"]]
    if not target_layers or len(target_layers) != len(set(target_layers)):
        raise ValueError("target_layers must be non-empty and unique")
    if any(layer < 0 or layer >= runtime.num_layers for layer in target_layers):
        raise ValueError("target layer is out of range")
    maximum = params["max_generation_forwards"]
    items = []
    for layer in target_layers:
        items.append(
            {
                "group_value": None,
                "plan": {
                    "kind": "direction_addition",
                    "is_noop": float(params["strength"]) == 0,
                    "target": {"component": params["target_component"], "layer": int(layer)},
                    "direction": source,
                    "strength": float(params["strength"]),
                    "alignment": "back",
                    "tokens": params["prefill_tokens"],
                    "schedule": "bounded_generation_forwards",
                    "max_generation_forwards": maximum,
                },
            }
        )
    plan: dict[str, Any] = {"group_dimension": None, "items": items}
    plan["planlist_fingerprint"] = stable_digest(plan)
    generation_params = {
        key: value
        for key, value in params.items()
        if key
        in {"strategy", "max_new_tokens", "temperature", "top_p", "top_k", "num_return_sequences"}
    }
    generation_params.update({"frequency_penalty": 0.0, "stop_on_eos": True})
    outputs = common.generate_text(
        ctx,
        {"data": data, "model": runtime.handle, "planlist": Artifact("InterventionPlanList", plan)},
        generation_params,
        step_id,
    )
    outputs["generations"].producer_operator = "generate_with_bounded_direction"
    trace_rows = []
    for row in outputs["generations"].payload["rows"]:
        forward_count = max(1, len(row["generated_token_ids"]))
        for forward_index in range(forward_count):
            applied = maximum == "all" or forward_index < int(maximum)
            trace_rows.append(
                {
                    "record_id": row["record_id"],
                    "return_index": row["return_index"],
                    "forward_index": forward_index,
                    "phase": "prefill" if forward_index == 0 else "decode",
                    "source_layer": params["source_layer"],
                    "target_layers": target_layers,
                    "max_generation_forwards": maximum,
                    "applied": bool(applied),
                    "skipped": not bool(applied),
                }
            )
    return {
        "generations": outputs["generations"],
        "trace": _artifact(
            "DirectionScheduleTrace",
            {"rows": trace_rows},
            step_id,
            "generate_with_bounded_direction",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
    }
