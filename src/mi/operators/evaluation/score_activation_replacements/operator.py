from __future__ import annotations

import math
from contextlib import ExitStack
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact, stable_digest
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared import capture as shared_capture
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext


def score_activation_replacements(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), shared_runtime._runtime(ctx, inputs)
    replacements = _payload(inputs["replacements"])
    if replacements.get("model_fingerprint") not in {None, runtime.handle.fingerprint}:
        raise ValueError("replacement set model fingerprint does not match")
    targets = replacements.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("replacement set targets must be non-empty")
    if replacements.get("tokenizer_fingerprint") not in {None, ctx.tokenizer.fingerprint}:
        raise ValueError("replacement set tokenizer fingerprint does not match")
    plans = []
    target_keys: set[tuple[int, str]] = set()
    for target in targets:
        layer = int(target["layer"])
        if layer < 0 or layer >= runtime.num_layers:
            raise ValueError("replacement layer is out of range")
        selector = target["token_selector"]
        selector_key = stable_digest(selector)
        if (layer, selector_key) in target_keys:
            raise ValueError("replacement set contains duplicate targets")
        target_keys.add((layer, selector_key))
        features = target.get("features")
        if not isinstance(features, list) or not features:
            raise ValueError("replacement target features must be non-empty")
        feature_indices = [int(feature["feature_index"]) for feature in features]
        if len(feature_indices) != len(set(feature_indices)):
            raise ValueError("replacement target contains duplicate feature indices")
        hidden_size = (
            int(runtime.model.config["hidden_size"])
            if isinstance(runtime.model.config, dict)
            else int(runtime.model.config.hidden_size)
        )
        if any(index < 0 or index >= hidden_size for index in feature_indices):
            raise ValueError("replacement feature index is out of range")
        for feature in features:
            if not math.isfinite(float(feature.get("reference_value", 0.0))):
                raise ValueError("replacement reference values must be finite")
        plans.append(
            {
                "layer": layer,
                "selector": selector,
                "features": features,
            }
        )
    score_rows: list[dict[str, Any]] = []
    with shared_runtime._eval_mode(runtime):
        for record in data.records:
            layout = shared_capture._record_layout(data, record)
            ids, mask = shared_capture._layout_tensors(runtime, layout)
            coordinates = {
                plan["layer"]: ModelCoordinate(ModelComponent.LAYER_OUTPUT, plan["layer"])
                for plan in plans
            }
            originals = shared_capture._capture_many(runtime, ids, mask, list(coordinates.values()))
            resolved: list[tuple[dict[str, Any], ModelCoordinate, int]] = []
            for plan in plans:
                coordinate = coordinates[plan["layer"]]
                original = originals[coordinate]
                selector = plan["selector"]
                valid = list(layout.valid_positions)
                if selector["mode"] == "first_valid":
                    token_index = valid[0]
                elif selector["mode"] == "max_abs_token":
                    work = original[0, valid].abs()
                    token_index = valid[int(torch.argmax(work).item()) // work.shape[-1]]
                    if selector.get("skip_if_first") and token_index == valid[0]:
                        continue
                else:
                    raise ValueError("unsupported replacement token selector")
                resolved.append((plan, coordinate, token_index))
            with ExitStack() as stack:
                for plan, coordinate, token_index in resolved:

                    def replace(
                        value: torch.Tensor, *, token=token_index, features=plan["features"]
                    ) -> torch.Tensor:
                        result = value.clone()
                        for feature in features:
                            index = int(feature["feature_index"])
                            replacement = (
                                0.0
                                if params["replacement"] == "zero"
                                else float(feature["reference_value"])
                            )
                            result[:, token, index] = replacement
                        return result

                    stack.enter_context(runtime.replace(coordinate, replace))
                output = runtime.forward(ids, attention_mask=mask)
                losses = F.cross_entropy(
                    output.logits[:, :-1].float().reshape(-1, output.logits.shape[-1]),
                    ids[:, 1:].reshape(-1),
                    reduction="none",
                ).reshape(ids.shape[0], -1)
                scored = losses[mask[:, 1:].bool()]
                if scored.numel() == 0:
                    raise ValueError("replacement scoring requires a next-token target")
                mean_nll = float(scored.mean().detach())
                score_rows.append(
                    {
                        "record_id": record["id"],
                        "mean_nll": mean_nll,
                        "perplexity": math.exp(mean_nll),
                        "token_count": int(scored.numel()),
                        "groups": record.get("_groups", {}),
                    }
                )
    plan_payload = {
        "kind": "activation_replacement",
        "replacement": params["replacement"],
        "targets": plans,
        "schedule": "forward",
        "replacement_set_fingerprint": replacements.get(
            "replacement_set_fingerprint", stable_digest(replacements)
        ),
    }
    planlist: dict[str, Any] = {
        "group_dimension": None,
        "items": [{"group_value": None, "plan": plan_payload}],
    }
    planlist["planlist_fingerprint"] = stable_digest(planlist)
    return {
        "scores": _artifact(
            "ScoreTable",
            {"rows": score_rows, "planlist_fingerprint": planlist["planlist_fingerprint"]},
            step_id,
            "score_activation_replacements",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
        "planlist": _artifact(
            "InterventionPlanList",
            planlist,
            step_id,
            "score_activation_replacements",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
    }
