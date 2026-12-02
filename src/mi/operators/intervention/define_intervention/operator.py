from __future__ import annotations

from typing import Any

from mi.core.artifacts import Artifact, stable_digest
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.inputs import _unwrap
from mi.runtime.context import ExecutionContext


def define_intervention(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    direction_artifact = inputs.get("direction")
    selection_artifact = inputs.get("selection")
    if (direction_artifact is None) == (selection_artifact is None):
        raise ValueError("provide exactly one of direction or selection")
    action = str(params.get("action", params.get("mode")))
    configured_schedule = params.get("schedule", params.get("apply_during", params.get("scope")))
    schedule = str(
        configured_schedule
        if configured_schedule is not None
        else ("prompt_only" if action == "add" else "forward")
    )
    if direction_artifact is not None:
        direction = _unwrap(direction_artifact)
        if direction["tokenizer_fingerprint"] != ctx.tokenizer.fingerprint:
            raise ValueError("direction tokenizer fingerprint does not match")
        if action != "add":
            raise ValueError("direction interventions require action=add")
        strength = float(params["strength"])
        layer = int(params.get("target_layer", direction["source_layer"]))
        component = str(params.get("target_component", direction["source_component"]))
        alignment = str(params.get("alignment", params.get("position", "front")))
        plan = {
            "kind": "direction_addition",
            "is_noop": strength == 0,
            "target": {"component": component, "layer": layer},
            "direction": direction,
            "action": "add",
            "strength": strength,
            "alignment": alignment,
            "tokens": params.get("tokens", "all_valid"),
            "schedule": schedule,
        }
        items = [{"group_value": None, "plan": plan}]
        group_dimension = None
    else:
        selection = _unwrap(selection_artifact)
        component = str(params.get("component", selection.get("component", "mlp.post_activation")))
        factor = params.get("factor", params.get("value"))
        if "groups" in selection:
            group_dimension = selection["group_dimension"]
            requested = params.get("group_values")
            group_values = list(selection["groups"]) if requested is None else list(requested)
            items = []
            for value in group_values:
                if value not in selection["groups"]:
                    raise ValueError(f"unknown selection group: {value}")
                layers = selection["groups"][value]
                items.append(
                    {
                        "group_value": value,
                        "plan": {
                            "kind": "unit",
                            "is_noop": not any(layers.values()),
                            "target": {"component": component, "layers": layers},
                            "action": action,
                            "factor": factor,
                            "tokens": params.get("tokens", "all_valid"),
                            "schedule": schedule,
                        },
                    }
                )
        else:
            group_dimension = None
            layers = selection.get("layers", selection)
            items = [
                {
                    "group_value": None,
                    "plan": {
                        "kind": "unit",
                        "is_noop": not any(layers.values()),
                        "target": {"component": component, "layers": layers},
                        "action": action,
                        "factor": factor,
                        "tokens": params.get("tokens", "all_valid"),
                        "schedule": schedule,
                    },
                }
            ]
    identity = {"group_dimension": group_dimension, "items": items}
    payload = {**identity, "planlist_fingerprint": stable_digest(identity)}
    return {"planlist": _artifact("InterventionPlanList", payload, step_id, "define_intervention")}
