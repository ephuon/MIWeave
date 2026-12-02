from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any, cast

import torch
import torch.nn.functional as F

from mi.data.token_layout import TokenLayout
from mi.operators.shared.capture import _coordinate
from mi.operators.shared.inputs import _unwrap
from mi.runtime.model_runtime import ModelRuntime


def _plans(inputs: dict[str, Any]) -> list[dict[str, Any]]:
    value = inputs.get("planlist")
    if value is None:
        return []
    payload = _unwrap(value)
    if isinstance(payload, dict) and "items" in payload:
        return [dict(item["plan"]) for item in payload["items"]]
    return [dict(item) for item in payload]


def _plan_schedule_applies(schedule: str, phase: str) -> bool:
    if phase == "forward":
        return schedule == "forward"
    if phase == "prompt":
        return schedule in {"prompt_only", "all_generation_steps"}
    if phase == "decode":
        return schedule in {"decode_only", "all_generation_steps"}
    raise ValueError(f"unknown intervention phase: {phase}")


def _direction_replacement(
    plan: dict[str, Any],
    attention_mask: torch.Tensor,
) -> Callable[[torch.Tensor], torch.Tensor]:
    direction_payload = plan.get("direction")
    if isinstance(direction_payload, dict):
        direction_values = direction_payload.get("values", direction_payload.get("direction"))
    else:
        direction_values = direction_payload
    if direction_values is None:
        raise ValueError("direction intervention is missing values")
    strength = float(plan.get("strength", 1.0))
    alignment = str(plan.get("alignment", plan.get("position", "front")))

    def replace(value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 3:
            raise ValueError("direction intervention requires [batch, token, feature] activation")
        direction = torch.as_tensor(direction_values, dtype=value.dtype, device=value.device)
        scalar_direction = direction.ndim == 1
        if scalar_direction:
            direction = direction.unsqueeze(0)
        if direction.ndim != 2 or direction.shape[1] != value.shape[2]:
            raise ValueError("direction feature dimension does not match activation")
        result = value.clone()
        mask = attention_mask.to(value.device)
        if mask.shape[1] < value.shape[1]:
            mask = F.pad(mask, (0, value.shape[1] - mask.shape[1]))
        elif mask.shape[1] > value.shape[1]:
            mask = mask[:, -value.shape[1] :]
        resolved = plan.get("_resolved_token_positions")
        for row in range(value.shape[0]):
            valid = torch.nonzero(mask[row], as_tuple=False).flatten()
            if scalar_direction:
                if resolved is None:
                    selected = valid
                else:
                    selected = torch.tensor(
                        [int(position) for position in resolved if int(position) in valid.tolist()],
                        dtype=torch.long,
                        device=value.device,
                    )
                if selected.numel():
                    result[row, selected, :] += strength * direction[0]
                continue
            length = int(direction.shape[0])
            if length > len(valid):
                raise ValueError(
                    f"direction length {length} exceeds valid token count {len(valid)}"
                )
            if alignment == "front":
                selected = valid[:length]
            elif alignment == "back":
                selected = valid[-length:]
            elif alignment == "mid":
                start = (len(valid) - length) // 2
                selected = valid[start : start + length]
            else:
                raise ValueError(f"unknown direction alignment: {alignment}")
            result[row, selected, :] += strength * direction
        return result

    return replace


def _resolve_direction_plan_tokens(
    plans: list[dict[str, Any]], layout: TokenLayout | None, *, phase: str
) -> list[dict[str, Any]]:
    """Resolve explicit Core token selectors before installing backend hooks."""
    resolved_plans = []
    for source in plans:
        plan = dict(source)
        if plan.get("kind") != "direction_addition":
            resolved_plans.append(plan)
            continue
        selector = plan.get("tokens", "all_valid")
        if phase == "decode":
            plan["_resolved_token_positions"] = [0]
        elif layout is None:
            if selector is not None and selector != "all_valid":
                raise ValueError("direction token selector requires a tokenized DatasetView")
            plan["_resolved_token_positions"] = None
        else:
            valid = list(layout.valid_positions)
            if (
                selector is None
                or selector == "all_valid"
                or (isinstance(selector, dict) and selector.get("mode") == "all_valid")
            ):
                positions = valid
            elif isinstance(selector, dict) and selector.get("mode") == "from_span_start":
                spans = layout.spans.get(str(selector.get("field")), ())
                if len(spans) != 1:
                    raise ValueError("from_span_start selector must resolve exactly one span")
                positions = [position for position in valid if position >= spans[0].start]
            elif isinstance(selector, dict) and (
                selector.get("mode") == "span" or "span_field" in selector
            ):
                field = str(selector.get("field", selector.get("span_field")))
                spans = layout.spans.get(field, ())
                if len(spans) != 1:
                    raise ValueError("direction span selector must resolve exactly one span")
                positions = [
                    position
                    for position in valid
                    if spans[0].start <= position < spans[0].end
                ]
            else:
                raise ValueError(f"unsupported direction token selector: {selector}")
            if not positions:
                raise ValueError("direction token selector resolved no valid positions")
            plan["_resolved_token_positions"] = positions
        resolved_plans.append(plan)
    return resolved_plans


def _direction_projection_replacement(
    plan: dict[str, Any],
    attention_mask: torch.Tensor,
) -> Callable[[torch.Tensor], torch.Tensor]:
    direction = torch.as_tensor(
        plan["direction"].get("values", plan["direction"].get("direction")),
        dtype=torch.float64,
    )
    if direction.ndim == 2:
        direction = direction.mean(dim=0)
    if direction.ndim != 1 or not torch.isfinite(direction).all():
        raise ValueError("projection direction must be a finite vector")
    direction = direction / direction.norm().clamp_min(1e-30)

    def replace(value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 3 or value.shape[-1] != direction.numel():
            raise ValueError("projection direction feature dimension does not match")
        unit = direction.to(device=value.device, dtype=value.dtype)
        result = value.clone()
        mask = attention_mask.to(value.device)
        if mask.shape[1] != value.shape[1]:
            mask = mask[:, -value.shape[1] :]
        projection = torch.einsum("btd,d->bt", result, unit)
        selected = mask.bool().unsqueeze(-1)
        removed = projection.unsqueeze(-1) * unit
        return torch.where(selected, result - removed, result)

    return replace


def _unit_replacement(
    plan: dict[str, Any],
    attention_mask: torch.Tensor,
    neurons: list[int],
) -> Callable[[torch.Tensor], torch.Tensor]:
    action = str(plan["action"])
    raw_factor = plan.get("factor")
    factor = 1.0 if raw_factor is None else float(raw_factor)
    token_selector = plan.get("tokens", "all_valid")

    def replace(value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 3:
            raise ValueError("unit intervention requires [batch, token, neuron] activation")
        if any(index >= value.shape[-1] for index in neurons):
            raise ValueError("selected neuron index exceeds activation feature dimension")
        result = value.clone()
        mask = attention_mask.to(value.device)
        if mask.shape[1] != value.shape[1]:
            mask = mask[:, -value.shape[1] :]
        for row in range(value.shape[0]):
            valid = torch.nonzero(mask[row], as_tuple=False).flatten().tolist()
            if token_selector == "all_valid":
                positions = valid
            elif token_selector == "last":
                positions = valid[-1:]
            elif isinstance(token_selector, int):
                positions = [token_selector]
            elif isinstance(token_selector, list):
                positions = token_selector
            else:
                raise ValueError(f"unsupported runtime token selector: {token_selector}")
            if any(position not in valid for position in positions):
                raise ValueError("unit intervention selects a padded or missing token")
            if action == "zero":
                for position in positions:
                    result[row, position, neurons] = 0
            elif action == "scale":
                for position in positions:
                    result[row, position, neurons] *= factor
            else:
                raise ValueError(f"unsupported unit intervention action: {action}")
        return result

    return replace


@contextmanager
def _apply_plans(
    runtime: ModelRuntime,
    plans: list[dict[str, Any]],
    attention_mask: torch.Tensor,
    *,
    phase: str,
) -> Iterator[list[dict[str, Any]]]:
    for plan in plans:
        if plan.get("kind", "direction_addition") not in {
            "direction_addition",
            "direction_projection",
            "conditional_direction",
        }:
            continue
        directions = (
            [plan.get("condition_direction"), plan.get("behavior_direction")]
            if plan.get("kind") == "conditional_direction"
            else [plan.get("direction")]
        )
        for direction in directions:
            if not isinstance(direction, dict):
                raise ValueError("direction plan is missing its direction artifact")
            if direction.get("model_fingerprint") != runtime.handle.fingerprint:
                raise ValueError("direction model fingerprint does not match execution model")
            if direction.get("tokenizer_fingerprint") != runtime.tokenizer.fingerprint:
                raise ValueError(
                    "direction tokenizer fingerprint does not match execution tokenizer"
                )
    applicable = [
        plan
        for plan in plans
        if not plan.get("is_noop", False)
        and _plan_schedule_applies(
            str(plan.get("schedule", plan.get("scope", "forward"))),
            phase,
        )
    ]
    if runtime.handle.identity.backend == "toy":
        toy_plans = []
        for plan in applicable:
            kind = plan.get("kind", "direction_addition")
            if kind not in {
                "direction_addition",
                "direction_projection",
                "conditional_direction",
                "unit",
            }:
                raise ValueError("Toy backend does not support unit intervention hooks")
            if kind == "conditional_direction":
                conditional_state = plan.setdefault(
                    "_conditional_state",
                    {"evaluated": False, "active": False, "raw_score": None, "score": None},
                )
                toy_plans.append(
                    {
                        "mode": "conditional_direction",
                        "condition": dict(plan["condition"]),
                        "behavior": dict(plan["behavior"]),
                        "condition_direction": plan["condition_direction"].get(
                            "values", plan["condition_direction"].get("direction")
                        ),
                        "behavior_direction": plan["behavior_direction"].get(
                            "values", plan["behavior_direction"].get("direction")
                        ),
                        "strength": plan["strength"],
                        "comparator": plan["comparator"],
                        "threshold": plan["threshold"],
                        "trace": plan.get("_decision_trace"),
                        "record_id": plan.get("_record_id"),
                        "return_index": plan.get("_return_index"),
                        "forward_index": plan.get("_forward_index"),
                        "state": conditional_state,
                    }
                )
                continue
            if kind == "unit":
                target = plan["target"]
                for layer_value, neurons in target["layers"].items():
                    toy_plans.append(
                        {
                            "mode": "unit",
                            "component": target["component"],
                            "layer": int(layer_value),
                            "neurons": [int(value) for value in neurons],
                            "action": plan["action"],
                            "factor": plan.get("factor"),
                            "tokens": plan.get("tokens", "all_valid"),
                        }
                    )
                continue
            target = plan.get("target", {})
            direction = plan.get("direction")
            if isinstance(direction, dict):
                direction = direction.get("values", direction.get("direction"))
            layers = target.get("layers", target.get("layer", plan.get("layer")))
            layers = list(range(runtime.num_layers)) if layers == "all" else layers
            if not isinstance(layers, list):
                layers = [layers]
            components = target.get("components", [target.get("component", plan.get("component"))])
            for layer in layers:
                for component in components:
                    toy_plans.append(
                        {
                            "mode": "project_out" if kind == "direction_projection" else "add",
                            "component": component,
                            "layer": layer,
                            "direction": direction,
                            "strength": plan.get("strength", 1.0),
                            "positions": plan.get("_resolved_token_positions"),
                        }
                    )
        yield toy_plans
        return
    with ExitStack() as stack:
        for plan in applicable:
            kind = str(plan.get("kind", "direction_addition"))
            target = plan.get("target", {})
            if kind == "direction_addition":
                direction = plan.get("direction")
                assert isinstance(direction, dict)
                coordinate = _coordinate(
                    str(target.get("component", plan.get("component"))),
                    int(target.get("layer", plan.get("layer"))),
                )
                replacement = _direction_replacement(plan, attention_mask)
                stack.enter_context(runtime.replace(coordinate, cast(Any, replacement)))
            elif kind == "direction_projection":
                layers = target.get("layers")
                layer_values = list(range(runtime.num_layers)) if layers == "all" else list(layers)
                components = target.get("components", [target.get("component")])
                for layer in layer_values:
                    for component in components:
                        coordinate = _coordinate(str(component), int(layer))
                        replacement = _direction_projection_replacement(plan, attention_mask)
                        stack.enter_context(runtime.replace(coordinate, cast(Any, replacement)))
            elif kind == "unit":
                component = str(target["component"])
                for layer_value, neurons in target["layers"].items():
                    coordinate = _coordinate(component, int(layer_value))
                    replacement = _unit_replacement(plan, attention_mask, list(neurons))
                    stack.enter_context(runtime.replace(coordinate, cast(Any, replacement)))
            elif kind == "conditional_direction":
                condition_target = plan["condition"]
                behavior_target = plan["behavior"]
                condition_coordinate = _coordinate(
                    str(condition_target["component"]), int(condition_target["layer"])
                )
                behavior_coordinate = _coordinate(
                    str(behavior_target["component"]), int(behavior_target["layer"])
                )
                state = plan.setdefault(
                    "_conditional_state",
                    {"evaluated": False, "active": False, "raw_score": None, "score": None},
                )
                condition_values = torch.as_tensor(
                    plan["condition_direction"].get(
                        "values", plan["condition_direction"].get("direction")
                    ),
                    dtype=torch.float64,
                )
                if condition_values.ndim == 2:
                    condition_values = condition_values.mean(0)
                if (
                    condition_values.ndim != 1
                    or not torch.isfinite(condition_values).all()
                    or float(condition_values.norm()) == 0
                ):
                    raise ValueError("condition direction must be a finite nonzero vector")

                def observe(
                    value: torch.Tensor,
                    *,
                    condition_values: torch.Tensor = condition_values,
                    attention_mask: torch.Tensor = attention_mask,
                    plan: dict[str, Any] = plan,
                    state: dict[str, Any] = state,
                ) -> torch.Tensor:
                    if value.ndim != 3 or value.shape[-1] != condition_values.numel():
                        raise ValueError("condition direction feature dimension does not match")
                    mask = attention_mask.to(value.device)
                    if mask.shape[1] != value.shape[1]:
                        mask = mask[:, -value.shape[1] :]
                    threshold = float(plan["threshold"])
                    if not state["evaluated"]:
                        direction = condition_values.to(value.device, value.dtype)
                        selected = value[mask.bool()].reshape(-1, value.shape[-1]).mean(0)
                        projector = torch.outer(direction, direction) / direction.dot(direction)
                        projected = torch.tanh(projector @ selected)
                        if float(projected.norm()) == 0.0:
                            raise ValueError("condition projection produced a zero vector")
                        raw = F.cosine_similarity(selected, projected, dim=0)
                        score = float(raw.detach())
                        comparator = str(plan["comparator"])
                        state.update(
                            {
                                "evaluated": True,
                                "raw_score": score,
                                "score": score,
                                "active": {
                                    "greater_than": score > threshold,
                                    "greater_or_equal": score >= threshold,
                                    "less_than": score < threshold,
                                    "less_or_equal": score <= threshold,
                                }[comparator],
                            }
                        )
                    trace = plan.get("_decision_trace")
                    if isinstance(trace, list):
                        trace.append(
                            {
                                "record_id": plan.get("_record_id"),
                                "return_index": plan.get("_return_index"),
                                "forward_index": plan.get("_forward_index"),
                                "raw_score": state["raw_score"],
                                "score": state["score"],
                                "threshold": threshold,
                                "active": bool(state["active"]),
                            }
                        )
                    return value

                behavior_plan = {
                    "direction": plan["behavior_direction"],
                    "strength": plan["strength"],
                    "alignment": "back",
                }
                add_behavior = _direction_replacement(behavior_plan, attention_mask)

                def behave(
                    value: torch.Tensor,
                    *,
                    add_behavior: Callable[[torch.Tensor], torch.Tensor] = add_behavior,
                    state: dict[str, Any] = state,
                ) -> torch.Tensor:
                    return add_behavior(value) if state["active"] else value

                stack.enter_context(runtime.replace(condition_coordinate, cast(Any, observe)))
                stack.enter_context(runtime.replace(behavior_coordinate, cast(Any, behave)))
            else:
                raise ValueError(f"unsupported intervention kind: {kind}")
        yield []


def _forward_with_plans(
    runtime: ModelRuntime,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    plans: list[dict[str, Any]],
) -> Any:
    with _apply_plans(runtime, plans, attention_mask, phase="forward") as toy_plans:
        return runtime.forward(
            input_ids,
            attention_mask=attention_mask,
            interventions=toy_plans,
        )
