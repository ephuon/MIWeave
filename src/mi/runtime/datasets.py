from __future__ import annotations

from typing import Any

from mi.core.references import EnvironmentReference, StepReference, parse_reference
from mi.core.schema import DatasetConfig, ExperimentConfig, TokenizerConfig
from mi.data.token_layout import TokenLayout, TokenSpan
from mi.runtime.tokenizer import TokenizerHandle


def explicit_span_fields(config: ExperimentConfig) -> dict[str, frozenset[str]]:
    """Resolve spans explicitly named by a step or its intervention-plan producer."""
    steps = {step.id: step for step in config.steps}

    def fields(step_id: str, visited: frozenset[str]) -> set[str]:
        if step_id in visited:
            return set()
        step = steps[step_id]
        result = {
            value
            for key in ("span_field", "score_span_field")
            if isinstance(value := step.params.get(key), str) and value
        }
        for key in ("tokens", "token_selector", "prefill_tokens"):
            selector = step.params.get(key)
            if not isinstance(selector, dict):
                continue
            if selector.get("mode") in {"span", "from_span_start"}:
                value = selector.get("field")
            else:
                value = selector.get("span_field")
            if isinstance(value, str) and value:
                result.add(value)
        plan = step.inputs.get("planlist")
        if isinstance(plan, str):
            reference = parse_reference(plan)
            if isinstance(reference, StepReference) and reference.step_id in steps:
                result.update(fields(reference.step_id, visited | {step_id}))
        return result

    result: dict[str, set[str]] = {}
    for step in config.steps:
        data = step.inputs.get("data")
        if not isinstance(data, str):
            continue
        reference = parse_reference(data)
        if (
            isinstance(reference, EnvironmentReference)
            and reference.kind == "data"
            and reference.name is not None
        ):
            result.setdefault(reference.name, set()).update(fields(step.id, frozenset()))
    return {name: frozenset(values) for name, values in result.items()}


def _integer_list(record: dict[str, Any], field: str) -> list[int] | None:
    value = record.get(field)
    if value is None:
        return None
    if not isinstance(value, list) or any(
        not isinstance(item, int) or isinstance(item, bool) for item in value
    ):
        raise ValueError(f"pretokenized {field} must be a list of integers")
    return [int(item) for item in value]


def _pretokenized_layout(
    record: dict[str, Any],
    *,
    tokenizer_config: TokenizerConfig,
    tokenizer: TokenizerHandle,
    span_fields: frozenset[str] = frozenset(),
    member: str | None = None,
) -> tuple[TokenLayout, ...] | None:
    ids = _integer_list(record, "input_ids")
    mask = _integer_list(record, "attention_mask")
    if ids is None and mask is None:
        return None
    if ids is None:
        raise ValueError("pretokenized attention_mask requires input_ids")
    if not ids:
        raise ValueError("pretokenized input_ids must not be empty")
    if any(value < 0 for value in ids):
        raise ValueError("pretokenized input_ids must be non-negative")
    if mask is None:
        mask = [1] * len(ids)
    if len(mask) != len(ids):
        raise ValueError("pretokenized attention_mask length must match input_ids")
    if any(value not in {0, 1} for value in mask):
        raise ValueError("pretokenized attention_mask must be binary")
    if not any(mask):
        raise ValueError("pretokenized input must contain at least one valid token")
    max_length = tokenizer_config.max_length
    if max_length is not None and len(ids) > max_length:
        raise ValueError(f"pretokenized input length {len(ids)} exceeds max_length {max_length}")
    special = _integer_list(record, "special_token_mask")
    if special is None:
        special = [0] * len(ids)
    if len(special) != len(ids) or any(value not in {0, 1} for value in special):
        raise ValueError("pretokenized special_token_mask must be binary and match input_ids")
    converter = getattr(tokenizer, "_tokens", None)
    tokens = tuple(converter(ids)) if callable(converter) else tuple(str(value) for value in ids)
    return (
        TokenLayout(
            input_ids=tuple(ids),
            attention_mask=tuple(mask),
            tokens=tokens,
            special_token_mask=tuple(special),
            padding_mask=tuple(1 - value for value in mask),
            prompt_length=len(ids),
            original_length=sum(mask),
            member=member,
            spans={
                role: tuple(TokenSpan(start, end, role) for start, end in intervals)
                for role, intervals in logical_spans(record, span_fields=span_fields).items()
            },
        ),
    )


def logical_spans(
    record: dict[str, Any], *, span_fields: frozenset[str] = frozenset()
) -> dict[str, list[tuple[int, int]]]:
    missing = span_fields - record.keys()
    if missing:
        raise ValueError(
            f"record {record.get('id')!r} is missing required span fields: {sorted(missing)}"
        )
    result: dict[str, list[tuple[int, int]]] = {}
    for field, value in record.items():
        if not field.endswith("_span") and field not in span_fields:
            continue
        if (
            isinstance(value, list | tuple)
            and len(value) == 2
            and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
        ):
            result[field] = [(int(value[0]), int(value[1]))]
        elif (
            isinstance(value, dict)
            and isinstance(value.get("start"), int)
            and isinstance(value.get("end"), int)
            and not isinstance(value["start"], bool)
            and not isinstance(value["end"], bool)
        ):
            result[field] = [(int(value["start"]), int(value["end"]))]
        elif field in span_fields:
            raise ValueError(f"record {record.get('id')!r} has an invalid required span: {field}")
        if field in result and field in span_fields:
            start, end = result[field][0]
            if not 0 <= start < end:
                raise ValueError(
                    f"record {record.get('id')!r} has an invalid required span: {field}"
                )
    return result


def materialize_dataset_layouts(
    records: list[dict[str, Any]],
    *,
    dataset_config: DatasetConfig,
    tokenizer_config: TokenizerConfig,
    tokenizer: TokenizerHandle,
    span_fields: frozenset[str] = frozenset(),
) -> dict[str | int, Any]:
    layouts: dict[str | int, Any] = {}
    for record in records:
        input_value = record.get("input")
        if isinstance(input_value, dict):
            if any(
                record.get(field) is not None
                for field in ("input_ids", "attention_mask", "special_token_mask")
            ):
                raise ValueError(
                    f"record {record['id']!r}: paired input requires IDs/masks inside each "
                    "member, not at record top level"
                )
            member_layouts: dict[str, tuple[TokenLayout, ...]] = {}
            for name, value in input_value.items():
                try:
                    if isinstance(value, list | dict):
                        encoded = {"input_ids": value} if isinstance(value, list) else value
                        if encoded.get("input_ids") is None:
                            raise ValueError("pretokenized member requires input_ids")
                        member_record = {
                            key: span
                            for key, span in record.items()
                            if key.endswith("_span") or key in span_fields
                        }
                        member_record.update(encoded)
                        member_record["id"] = record["id"]
                        layout = _pretokenized_layout(
                            member_record,
                            tokenizer_config=tokenizer_config,
                            tokenizer=tokenizer,
                            span_fields=span_fields,
                            member=name,
                        )
                        assert layout is not None
                        member_layouts[name] = layout
                    elif isinstance(value, str):
                        member_layouts[name] = tokenizer.materialize(
                            value,
                            logical_spans=logical_spans(record, span_fields=span_fields),
                            member=name,
                            add_special_tokens=(
                                dataset_config.tokenization.special_tokens == "tokenizer_default"
                            ),
                            max_length=tokenizer_config.max_length,
                            padding=dataset_config.tokenization.padding,
                            overflow_mode=dataset_config.tokenization.overflow.mode,
                            overlap_tokens=dataset_config.tokenization.overflow.overlap_tokens,
                        )
                    else:
                        raise ValueError("member must be text, an ID list, or an input_ids object")
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"record {record['id']!r}, paired member {name!r}: {error}"
                    ) from error
            layouts[record["id"]] = member_layouts
            continue
        pretokenized = _pretokenized_layout(
            record,
            tokenizer_config=tokenizer_config,
            tokenizer=tokenizer,
            span_fields=span_fields,
        )
        if pretokenized is not None:
            layouts[record["id"]] = pretokenized
            continue
        spans = logical_spans(record, span_fields=span_fields)
        input_value = record["input"]
        add_special_tokens = dataset_config.tokenization.special_tokens == "tokenizer_default"
        max_length = tokenizer_config.max_length
        padding = dataset_config.tokenization.padding
        overflow_mode = dataset_config.tokenization.overflow.mode
        overlap_tokens = dataset_config.tokenization.overflow.overlap_tokens
        layouts[record["id"]] = tokenizer.materialize(
            str(input_value),
            logical_spans=spans,
            add_special_tokens=add_special_tokens,
            max_length=max_length,
            padding=padding,
            overflow_mode=overflow_mode,
            overlap_tokens=overlap_tokens,
        )
    return layouts
