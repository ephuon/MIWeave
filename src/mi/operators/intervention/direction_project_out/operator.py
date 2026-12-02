from __future__ import annotations

from typing import Any

from mi.core.artifacts import Artifact, stable_digest
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.derived_models import _model
from mi.operators.shared.directions import _direction_values
from mi.operators.shared.inputs import _payload
from mi.runtime.context import ExecutionContext


def direction_project_out(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    direction = _payload(inputs["direction"])
    values = _direction_values(inputs["direction"])
    if float(values.norm()) == 0:
        raise ValueError("projection direction must be nonzero")
    handle = _model(ctx, inputs)
    if direction.get("model_fingerprint") != handle.fingerprint:
        raise ValueError("direction model fingerprint does not match")
    if direction.get("tokenizer_fingerprint") != ctx.tokenizer.fingerprint:
        raise ValueError("direction tokenizer fingerprint does not match")
    layers = params["layers"]
    if layers != "all":
        if not layers or len(layers) != len(set(layers)):
            raise ValueError("projection layers must be non-empty and unique")
        runtime = shared_runtime._runtime(ctx, {"model": handle})
        if any(int(layer) < 0 or int(layer) >= runtime.num_layers for layer in layers):
            raise ValueError("projection layer is out of range")
    plan = {
        "kind": "direction_projection",
        "direction": direction,
        "target": {
            "components": list(params["components"]),
            "layers": layers,
            "tokens": "all_valid",
        },
        "schedule": params["schedule"],
        "action": "project_out",
        "is_noop": False,
    }
    payload: dict[str, Any] = {
        "group_dimension": None,
        "items": [{"group_value": None, "plan": plan}],
    }
    payload["planlist_fingerprint"] = stable_digest(payload)
    return {
        "planlist": _artifact("InterventionPlanList", payload, step_id, "direction_project_out")
    }
