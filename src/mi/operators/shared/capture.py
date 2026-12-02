from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch

from mi.data.token_layout import PositionSelector, TokenLayout
from mi.models.coordinates import ModelComponent, ModelCoordinate
from mi.operators.shared.runtime import _eval_mode as _eval_mode
from mi.operators.shared.runtime import _runtime as _runtime
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime
from mi.runtime.toy import DatasetResource


def _coordinate(component: str, layer: int | None) -> ModelCoordinate:
    normalized = "layer.input" if component == "residual.pre" else component
    return ModelCoordinate(ModelComponent(normalized), layer)


def _record_layout(
    data: DatasetResource,
    record: dict[str, Any],
    *,
    member: str | None = None,
) -> TokenLayout:
    value = data.layouts[record["id"]]
    if isinstance(value, dict):
        if member is None or member not in value:
            raise ValueError("paired input requires an explicit valid input_member")
        value = value[member]
    if not isinstance(value, tuple) or len(value) != 1:
        raise ValueError("this operator requires exactly one tokenized chunk per record")
    layout = value[0]
    if not isinstance(layout, TokenLayout):
        raise TypeError("dataset layout is not a TokenLayout")
    return layout


def _layout_tensors(
    runtime: ModelRuntime,
    layout: TokenLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.tensor([layout.input_ids], dtype=torch.long, device=runtime.device)
    mask = torch.tensor([layout.attention_mask], dtype=torch.long, device=runtime.device)
    return ids, mask


def _capture_many(
    runtime: ModelRuntime,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    coordinates: list[ModelCoordinate],
) -> dict[ModelCoordinate, torch.Tensor]:
    if runtime.handle.identity.backend == "toy":
        result = runtime.forward(
            input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        activations = result.hidden_states
        captured: dict[ModelCoordinate, torch.Tensor] = {}
        for coordinate in coordinates:
            key = (coordinate.component.value, coordinate.layer)
            if key not in activations:
                raise ValueError(f"toy backend did not capture coordinate {coordinate}")
            captured[coordinate] = activations[key].detach().clone()
        return captured
    with ExitStack() as stack:
        slots = {
            coordinate: stack.enter_context(runtime.capture(coordinate))
            for coordinate in coordinates
        }
        runtime.forward(input_ids, attention_mask=attention_mask)
        captured = {}
        for coordinate, values in slots.items():
            if len(values) != 1:
                raise ValueError(
                    f"coordinate {coordinate} produced {len(values)} activation captures"
                )
            captured[coordinate] = values[0]
        return captured


def _layers(runtime: Any, raw: Any) -> list[int]:
    values = list(range(runtime.num_layers)) if raw == "all" else [int(v) for v in raw]
    if not values or len(values) != len(set(values)):
        raise ValueError("layers must be non-empty and unique")
    if min(values) < 0 or max(values) >= runtime.num_layers:
        raise ValueError("layer is outside the model depth")
    return sorted(values)


def _capture_vectors(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    data: DatasetResource,
    component: str,
    layers: list[int],
    *,
    member: str | None = None,
    positions_from_end: list[int] | None = None,
    selector: Any | None = None,
    native_token_mean: bool = False,
) -> list[dict[str, Any]]:
    runtime = _runtime(ctx, inputs)
    coordinates = [ModelCoordinate(ModelComponent(component), layer) for layer in layers]
    rows: list[dict[str, Any]] = []
    with _eval_mode(runtime), torch.inference_mode():
        for record in data.records:
            layout = _record_layout(data, record, member=member)
            ids, mask = _layout_tensors(runtime, layout)
            captures = _capture_many(runtime, ids, mask, coordinates)
            valid = list(layout.valid_positions)
            if positions_from_end is not None:
                positions = []
                for offset in positions_from_end:
                    if offset < 0:
                        if abs(offset) > len(valid):
                            raise ValueError("token offset exceeds valid prompt length")
                        positions.append(valid[offset])
                        continue
                    if offset >= len(valid):
                        raise ValueError("token offset exceeds valid prompt length")
                    positions.append(valid[-1 - offset])
            else:
                normalized = selector or "last"
                if isinstance(normalized, dict):
                    mode = normalized.get("mode")
                    if not isinstance(mode, str):
                        raise ValueError("unsupported activation token selector")
                    allowed = {
                        "last": {"mode"},
                        "last_valid": {"mode"},
                        "all_valid": {"mode"},
                        "mean_valid": {"mode"},
                        "offset_from_end": {"mode", "offset"},
                        "span": {"mode", "field", "span_field"},
                        "span_end": {"mode", "field", "span_field"},
                    }.get(mode)
                    if allowed is None or set(normalized) - allowed:
                        raise ValueError("unsupported activation token selector")
                if isinstance(normalized, str) and normalized in {"last", "last_valid"}:
                    positions = valid[-1:]
                elif normalized == "all_valid" or (
                    isinstance(normalized, dict)
                    and normalized in ({"mode": "all_valid"}, {"mode": "mean_valid"})
                ):
                    positions = valid
                elif isinstance(normalized, dict) and normalized.get("mode") in {
                    "last",
                    "last_valid",
                }:
                    positions = valid[-1:]
                elif isinstance(normalized, dict) and normalized.get("mode") == "offset_from_end":
                    selector_offset = normalized.get("offset")
                    if (
                        not isinstance(selector_offset, int)
                        or isinstance(selector_offset, bool)
                        or selector_offset >= 0
                    ):
                        raise ValueError("offset_from_end requires a negative integer offset")
                    if abs(selector_offset) > len(valid):
                        raise ValueError("token offset exceeds valid prompt length")
                    positions = [valid[selector_offset]]
                elif isinstance(normalized, dict) and normalized.get("mode") == "span_end":
                    field = str(normalized.get("field", normalized.get("span_field", "")))
                    spans = layout.spans.get(field, ())
                    if len(spans) != 1:
                        raise ValueError(f"token span {field!r} must resolve exactly once")
                    positions = [spans[0].end - 1] if spans[0].end - 1 in valid else []
                elif isinstance(normalized, dict) and normalized.get("mode") == "span":
                    field = str(normalized.get("field", normalized.get("span_field", "")))
                    spans = layout.spans.get(field, ())
                    if len(spans) != 1:
                        raise ValueError(f"token span {field!r} must resolve exactly once")
                    positions = [
                        position
                        for position in range(spans[0].start, spans[0].end)
                        if position in set(valid)
                    ]
                elif isinstance(normalized, str) and normalized in layout.spans:
                    spans = layout.spans[normalized]
                    if len(spans) != 1:
                        raise ValueError(f"token span {normalized!r} must resolve exactly once")
                    positions = list(range(spans[0].start, spans[0].end))
                else:
                    raise ValueError("unsupported activation token selector")
                if not positions:
                    raise ValueError("activation token selector resolved to no valid positions")
            for coordinate in coordinates:
                tensor = captures[coordinate]
                if tensor.ndim != 3 or not torch.isfinite(tensor).all():
                    raise ValueError(f"invalid activation at {coordinate}")
                selected = tensor[0, positions]
                vectors = (
                    selected.mean(0, keepdim=True).detach().cpu()
                    if native_token_mean
                    else selected.detach().float().cpu()
                )
                rows.append(
                    {
                        "record_id": record["id"],
                        "layer": coordinate.layer,
                        "component": component,
                        "positions": positions,
                        "vectors": vectors,
                        "groups": dict(record.get("_groups", {})),
                        "record": record,
                    }
                )
    return rows


def _tensor(runtime: ModelRuntime, ids: list[int]) -> torch.Tensor:
    return torch.tensor([ids], dtype=torch.long, device=runtime.device)


def _masked_record(
    runtime: ModelRuntime,
    data: DatasetResource,
    record: dict[str, Any],
) -> tuple[list[int], list[int], int, int]:
    layouts = data.layouts.get(record["id"])
    if not isinstance(layouts, tuple) or len(layouts) != 1:
        raise ValueError("masked-target input requires exactly one tokenized chunk")
    layout = layouts[0]
    if not isinstance(layout, TokenLayout):
        raise TypeError("masked-target dataset layout is not a TokenLayout")
    ids = list(layout.input_ids)
    attention_mask = list(layout.attention_mask)
    mask_id = runtime.tokenizer.mask_token_id
    mask_positions = [
        index
        for index, (token_id, attended) in enumerate(zip(ids, attention_mask, strict=True))
        if attended and token_id == mask_id
    ]
    if mask_id is None or len(mask_positions) != 1:
        raise ValueError("masked-target input must contain exactly one mask token")
    target_ids = runtime.tokenizer.encode(str(record["target"]), add_special_tokens=False)
    if len(target_ids) != 1:
        raise ValueError("masked-target target must encode to exactly one token")
    return ids, attention_mask, mask_positions[0], target_ids[0]


def _continuation_ids(
    runtime: ModelRuntime, prompt: str, continuation: str
) -> tuple[list[int], list[int]]:
    prefix = runtime.tokenizer.encode(prompt)
    joint = runtime.tokenizer.encode(prompt + continuation)
    if len(joint) <= len(prefix) or joint[: len(prefix)] != prefix:
        raise ValueError("prompt encoding is not a strict prefix of prompt+continuation")
    return prefix, joint[len(prefix) :]


def _subject_position(runtime: ModelRuntime, text: str, subject: Any) -> int:
    if not isinstance(subject, str) or not subject or text.count(subject) != 1:
        raise ValueError("subject must be a non-empty string appearing exactly once")
    layout = runtime.tokenizer.layout(text, subject=subject)
    return PositionSelector("subject_last").select(layout)[0]


def _capture(runtime: ModelRuntime, ids: list[int], coordinate: ModelCoordinate) -> torch.Tensor:
    with runtime.capture(coordinate) as captured:
        runtime.forward(_tensor(runtime, ids))
    if len(captured) != 1:
        raise RuntimeError(f"capture produced {len(captured)} tensors for {coordinate}")
    return captured[0]
