from __future__ import annotations

from typing import Any

from mi.core.artifacts import Artifact, stable_digest
from mi.operators.generation.generate_text import operator as common
from mi.operators.shared import cast as cast_operators
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.directions import _direction_values
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext


def generate_with_conditional_direction(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), shared_runtime._runtime(ctx, inputs)
    condition_payload = _payload(inputs["condition"])
    condition = _direction_values(inputs["condition"])
    behavior_payload = _payload(inputs["behavior"])
    behavior = _direction_values(inputs["behavior"])
    if float(condition.norm()) == 0 or float(behavior.norm()) == 0:
        raise ValueError("conditional directions must be nonzero")
    for name, payload in (("condition", condition_payload), ("behavior", behavior_payload)):
        if payload.get("model_fingerprint") != runtime.handle.fingerprint:
            raise ValueError(f"{name} direction model fingerprint does not match")
        if payload.get("tokenizer_fingerprint") != ctx.tokenizer.fingerprint:
            raise ValueError(f"{name} direction tokenizer fingerprint does not match")
    for layer_name in ("condition_layer", "behavior_layer"):
        layer = int(params[layer_name])
        if layer < 0 or layer >= runtime.num_layers:
            raise ValueError(f"{layer_name} is out of range")
    condition_order = (
        int(params["condition_layer"]),
        0 if params["condition_component"] == "layer.input" else 1,
    )
    behavior_order = (
        int(params["behavior_layer"]),
        0 if params["behavior_component"] == "layer.input" else 1,
    )
    if behavior_order <= condition_order:
        raise ValueError("behavior coordinate must execute after the condition coordinate")
    if params.get("numeric_mode", "canonical") == "ibm_cast":
        generations, decisions_payload = cast_operators.generate(
            ctx, runtime, data, params, condition_payload, behavior_payload
        )
        return {
            name: _artifact(
                kind,
                payload,
                step_id,
                "generate_with_conditional_direction",
                ctx=ctx,
                model=runtime.handle,
                data=data,
            )
            for name, kind, payload in (
                ("generations", "GenerationTable", generations),
                ("decisions", "ConditionDecisionTable", decisions_payload),
            )
        }
    decisions: list[dict[str, Any]] = []
    item = {
        "kind": "conditional_direction",
        "is_noop": float(params["strength"]) == 0,
        "condition": {
            "component": params["condition_component"],
            "layer": int(params["condition_layer"]),
            "reduction": params["condition_reduction"],
        },
        "behavior": {
            "component": params["behavior_component"],
            "layer": int(params["behavior_layer"]),
        },
        "condition_direction": condition_payload,
        "behavior_direction": behavior_payload,
        "strength": float(params["strength"]),
        "comparator": params["comparator"],
        "threshold": float(params["threshold"]),
        "schedule": "all_generation_steps",
        "_decision_trace": decisions,
    }
    plan: dict[str, Any] = {
        "group_dimension": None,
        "items": [{"group_value": None, "plan": item}],
    }
    fingerprint_identity = {key: value for key, value in item.items() if not key.startswith("_")}
    plan["planlist_fingerprint"] = stable_digest(fingerprint_identity)
    result = common.generate_text(
        ctx,
        {
            "data": data,
            "model": runtime.handle,
            "planlist": Artifact("InterventionPlanList", plan),
        },
        {
            "strategy": params["strategy"],
            "max_new_tokens": params["max_new_tokens"],
            "stop_on_eos": True,
        },
        step_id,
    )
    generation_rows = result["generations"].payload["rows"]
    return {
        "generations": _artifact(
            "GenerationTable",
            {"rows": generation_rows},
            step_id,
            "generate_with_conditional_direction",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
        "decisions": _artifact(
            "ConditionDecisionTable",
            {"rows": decisions, "dynamic_latch": True},
            step_id,
            "generate_with_conditional_direction",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
    }
