from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.capture import _masked_record, _tensor
from mi.operators.shared.inputs import _paper_dataset as _dataset
from mi.operators.shared.inputs import _paper_unwrap as _unwrap
from mi.operators.shared.runtime import _model_scope
from mi.operators.shared.runtime import _paper_runtime as _runtime
from mi.runtime.context import ExecutionContext


def score_targets(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    planlist = inputs.get("planlist")
    rows = []
    with _model_scope(runtime), torch.inference_mode():
        for record in ctx.track(data.records, label="target_scoring", unit="records"):
            ids, attention_mask, mask_position, target_id = _masked_record(runtime, data, record)
            plan = _record_plan(record, planlist)
            with ExitStack() as stack:
                if plan is not None and not plan.get("is_noop", False):
                    if plan.get("kind") != "unit" or plan.get("tokens") != "prediction":
                        raise ValueError("score_targets only accepts prediction unit plans")
                    action = plan.get("action")
                    factor = plan.get("factor")
                    for layer, neurons in plan["target"]["layers"].items():
                        coordinate = ModelCoordinate(
                            ModelComponent(plan["target"]["component"]), int(layer)
                        )
                        indices = [int(value) for value in neurons]

                        action_value = str(action)
                        factor_value = float(factor if factor is not None else 1.0)

                        def intervene(
                            value: torch.Tensor,
                            indices: list[int] = indices,
                            action: str = action_value,
                            factor: float = factor_value,
                            mask_position: int = mask_position,
                        ) -> torch.Tensor:
                            candidate = value.clone()
                            if action == "zero":
                                candidate[:, mask_position, indices] = 0
                            elif action == "scale":
                                candidate[:, mask_position, indices] *= float(factor)
                            else:
                                raise ValueError("unsupported target intervention action")
                            return candidate

                        stack.enter_context(runtime.replace(coordinate, intervene))
                logits = runtime.forward(
                    _tensor(runtime, ids),
                    attention_mask=_tensor(runtime, attention_mask),
                ).logits[0, mask_position]
            log_probability = F.log_softmax(logits.float(), dim=-1)[target_id]
            row = {
                "record_id": record["id"],
                "group_values": dict(record.get("_groups", {})),
                "intervention_group_value": (
                    None
                    if planlist is None
                    else record.get("_groups", {}).get(_unwrap(planlist).get("group_dimension"))
                ),
                "intervention_applied": plan is not None and not plan.get("is_noop", False),
                "target_token_id": target_id,
            }
            if "probability" in params.get("metrics", ["probability"]):
                row["probability"] = float(log_probability.exp())
            if "log_probability" in params.get("metrics", ["probability"]):
                row["log_probability"] = float(log_probability)
            rows.append(row)
    payload = {
        "planlist_fingerprint": (
            _unwrap(planlist).get("planlist_fingerprint") if planlist is not None else None
        ),
        "group_dimensions": list(data.config.groups),
        "intervention_dimension": (
            _unwrap(planlist).get("group_dimension") if planlist is not None else None
        ),
        "metrics": params.get("metrics", ["probability"]),
        "rows": rows,
    }
    return {
        "scores": _artifact(
            "ScoreTable", payload, step_id, "score_targets", runtime=runtime, data=data
        )
    }


def _record_plan(record: dict[str, Any], planlist: Any) -> dict[str, Any] | None:
    if planlist is None:
        return None
    payload = _unwrap(planlist)
    if not isinstance(payload, dict) or "items" not in payload:
        raise ValueError("score_targets requires a structured InterventionPlanList")
    dimension = payload.get("group_dimension")
    if dimension is None:
        if len(payload["items"]) != 1:
            raise ValueError("ungrouped plan list must contain exactly one item")
        return payload["items"][0]["plan"]
    value = record.get("_groups", {}).get(dimension)
    matches = [item for item in payload["items"] if item["group_value"] == value]
    if len(matches) != 1:
        raise ValueError("each target record must match exactly one intervention plan")
    return matches[0]["plan"]
