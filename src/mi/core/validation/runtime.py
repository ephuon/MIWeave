from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from mi.core.errors import ValidationIssue, ValidationPhase
from mi.core.schema import ExperimentConfig
from mi.runtime.assets import load_asset
from mi.runtime.datasets import explicit_span_fields, materialize_dataset_layouts
from mi.runtime.loading import environment_for_model, load_model_runtime
from mi.runtime.model_runtime import ModelRuntime

from .dataset import _environment_dataset_name
from .types import _step_issue

try:
    from transformers.utils import is_torch_npu_available as _transformers_npu_available
except ImportError:  # Transformers 4.28 used by the locked DoLa reproduction

    def is_torch_npu_available() -> bool:
        try:
            __import__("torch_npu")
        except ImportError:
            return False
        npu = getattr(torch, "npu", None)
        return npu is not None and bool(npu.is_available())
else:
    is_torch_npu_available = _transformers_npu_available


def _operator_runtime_issues(
    config: ExperimentConfig,
    datasets: dict[str, list[dict[str, Any]]],
    tokenizer: Any,
    *,
    config_path: Path,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    def continuation_is_strict(prompt: str, continuation: str) -> bool:
        prefix = tokenizer.encode(prompt)
        joint = tokenizer.encode(prompt + continuation)
        return len(joint) > len(prefix) and joint[: len(prefix)] == prefix

    for step in config.steps:
        dataset_name = _environment_dataset_name(step.inputs.get("data"))
        if dataset_name is None or dataset_name not in datasets:
            continue
        records = datasets[dataset_name]
        for record in records:
            record_id = record.get("id")
            if step.operator in {"attribute_units", "score_targets"}:
                ids = tokenizer.encode(str(record.get("input", "")), add_special_tokens=False)
                target_ids = tokenizer.encode(
                    str(record.get("target", "")), add_special_tokens=False
                )
                mask_id = tokenizer.mask_token_id
                if mask_id is None or ids.count(mask_id) != 1:
                    issues.append(
                        _step_issue(
                            "MI-RUNTIME-010",
                            ValidationPhase.RUNTIME,
                            "masked-target input must contain exactly one mask token",
                            config_path=config_path,
                            step=step,
                            record_id=record_id,
                            observed=ids.count(mask_id) if mask_id is not None else None,
                        )
                    )
                if len(target_ids) != 1:
                    issues.append(
                        _step_issue(
                            "MI-RUNTIME-011",
                            ValidationPhase.RUNTIME,
                            "masked-target target must encode to exactly one token",
                            config_path=config_path,
                            step=step,
                            record_id=record_id,
                            expected=1,
                            observed=len(target_ids),
                        )
                    )
            if step.operator in {"rome.compute_update", "memit.compute_updates"}:
                prompt = str(record.get("input", ""))
                target = str(record.get("target", ""))
                if not continuation_is_strict(prompt, target):
                    issues.append(
                        _step_issue(
                            "MI-RUNTIME-012",
                            ValidationPhase.RUNTIME,
                            "edit target is not a strict token continuation of the prompt",
                            config_path=config_path,
                            step=step,
                            record_id=record_id,
                            observed={"input": prompt, "target": target},
                        )
                    )
            if step.operator == "causal_tracing.run":
                target_ids = tokenizer.encode(
                    str(record.get("target", "")), add_special_tokens=False
                )
                subject = record.get("subject")
                prompt = str(record.get("input", ""))
                if len(target_ids) != 1:
                    issues.append(
                        _step_issue(
                            "MI-RUNTIME-013",
                            ValidationPhase.RUNTIME,
                            "causal tracing target must encode to exactly one token",
                            config_path=config_path,
                            step=step,
                            record_id=record_id,
                            expected=1,
                            observed=len(target_ids),
                        )
                    )
                if not isinstance(subject, str) or not subject or prompt.count(subject) != 1:
                    issues.append(
                        _step_issue(
                            "MI-RUNTIME-014",
                            ValidationPhase.RUNTIME,
                            "causal tracing subject must appear exactly once",
                            config_path=config_path,
                            step=step,
                            record_id=record_id,
                            observed=subject,
                        )
                    )
            if step.operator == "dola.decode" and step.params.get("task") == "score_candidates":
                prompt = str(record.get("input", ""))
                for candidate in record.get("candidates", []):
                    if not continuation_is_strict(prompt, candidate):
                        issues.append(
                            _step_issue(
                                "MI-RUNTIME-015",
                                ValidationPhase.RUNTIME,
                                "DoLa candidate is not a strict token continuation",
                                config_path=config_path,
                                step=step,
                                record_id=record_id,
                                observed=candidate,
                            )
                        )
            if step.operator == "acdc.discover_circuit":
                value = record.get("input")
                if not isinstance(value, dict):
                    continue
                clean_member = step.params.get("clean_member")
                corrupted_member = step.params.get("corrupted_member")
                clean_ids = tokenizer.encode(str(value.get(clean_member, "")))
                if step.params.get("patch_source", "corrupted") == "corrupted":
                    corrupted_ids = tokenizer.encode(str(value.get(corrupted_member, "")))
                    if len(clean_ids) != len(corrupted_ids):
                        issues.append(
                            _step_issue(
                                "MI-RUNTIME-016",
                                ValidationPhase.RUNTIME,
                                "ACDC clean/corrupted token sequences must align",
                                config_path=config_path,
                                step=step,
                                record_id=record_id,
                                expected=len(clean_ids),
                                observed=len(corrupted_ids),
                            )
                        )
                metric_tokens = step.params.get("metric_tokens", "last")
                positions = (
                    [metric_tokens]
                    if isinstance(metric_tokens, int)
                    else metric_tokens
                    if isinstance(metric_tokens, list)
                    else []
                )
                invalid = [position for position in positions if position >= len(clean_ids)]
                if invalid:
                    issues.append(
                        _step_issue(
                            "MI-RUNTIME-017",
                            ValidationPhase.RUNTIME,
                            "ACDC metric token position is out of range",
                            config_path=config_path,
                            step=step,
                            record_id=record_id,
                            expected=f"[0, {len(clean_ids)})",
                            observed=invalid,
                        )
                    )
    return issues


def runtime_validate(
    config: ExperimentConfig,
    datasets: dict[str, list[dict[str, Any]]],
    *,
    config_path: Path,
    resolved: dict[str, Any] | None = None,
) -> tuple[list[ValidationIssue], ModelRuntime | None, dict[str, ModelRuntime]]:
    issues: list[ValidationIssue] = []
    runtime = config.environment.runtime
    device = runtime.device
    valid_device = (
        device in {"auto", "cpu", "mps"}
        or device == "cuda"
        or (device.startswith("cuda:") and device.removeprefix("cuda:").isdigit())
        or device == "xpu"
        or (device.startswith("xpu:") and device.removeprefix("xpu:").isdigit())
        or device == "npu"
        or (device.startswith("npu:") and device.removeprefix("npu:").isdigit())
    )
    if not valid_device:
        issues.append(
            ValidationIssue(
                "MI-RUNTIME-001",
                ValidationPhase.RUNTIME,
                f"invalid runtime device: {device}",
                config_path=str(config_path),
                field_path="environment.runtime.device",
                observed=device,
            )
        )
    elif device.startswith("cuda") and not torch.cuda.is_available():
        issues.append(
            ValidationIssue(
                "MI-RUNTIME-002",
                ValidationPhase.RUNTIME,
                "CUDA was requested but is not available",
                config_path=str(config_path),
                field_path="environment.runtime.device",
                observed=device,
            )
        )
    elif device == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        issues.append(
            ValidationIssue(
                "MI-RUNTIME-002",
                ValidationPhase.RUNTIME,
                "MPS was requested but is not available",
                config_path=str(config_path),
                field_path="environment.runtime.device",
                observed=device,
            )
        )
    elif device.startswith("xpu") and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        issues.append(
            ValidationIssue(
                "MI-RUNTIME-002",
                ValidationPhase.RUNTIME,
                "XPU was requested but is not available",
                config_path=str(config_path),
                field_path="environment.runtime.device",
                observed=device,
            )
        )
    elif device.startswith("npu") and not is_torch_npu_available():
        issues.append(
            ValidationIssue(
                "MI-RUNTIME-002",
                ValidationPhase.RUNTIME,
                "Ascend NPU was requested but torch_npu or an NPU device is not available",
                config_path=str(config_path),
                field_path="environment.runtime.device",
                observed=device,
            )
        )
    parallel = runtime.parallel
    if parallel is not None:
        if parallel.device_type == "cuda":
            available = torch.cuda.device_count()
            requested = [int(value.split(":", maxsplit=1)[1]) for value in parallel.devices]
            if not torch.cuda.is_available() or any(index >= available for index in requested):
                issues.append(
                    ValidationIssue(
                        "MI-RUNTIME-018",
                        ValidationPhase.RUNTIME,
                        "configured CUDA parallel devices are not all available",
                        config_path=str(config_path),
                        field_path="environment.runtime.parallel.devices",
                        expected=f"indices below {available}",
                        observed=parallel.devices,
                    )
                )
        elif parallel.device_type == "npu":
            npu = getattr(torch, "npu", None)
            available = npu.device_count() if npu is not None and npu.is_available() else 0
            requested = [int(value.split(":", maxsplit=1)[1]) for value in parallel.devices]
            if any(index >= available for index in requested):
                issues.append(
                    ValidationIssue(
                        "MI-RUNTIME-018",
                        ValidationPhase.RUNTIME,
                        "configured NPU parallel devices are not all available",
                        config_path=str(config_path),
                        field_path="environment.runtime.parallel.devices",
                        expected=f"indices below {available}",
                        observed=parallel.devices,
                    )
                )
    if issues:
        return issues, None, {}
    for name, asset_config in config.environment.assets.items():
        try:
            asset = load_asset(name, asset_config, asset_config.source)
            if resolved is not None:
                resolved["_resolved_paths"][f"environment.assets.{name}.source"][
                    "content_digest"
                ] = asset.checksum or f"sha256:{asset.content_digest}"
        except (OSError, TypeError, ValueError) as error:
            issues.append(
                ValidationIssue(
                    "MI-CHECKSUM-003",
                    ValidationPhase.RUNTIME,
                    f"asset validation failed: {error}",
                    config_path=str(config_path),
                    field_path=f"environment.assets.{name}",
                    observed=asset_config.checksum,
                )
            )
    if issues:
        return issues, None, {}
    try:
        model_runtime = load_model_runtime(config.environment)
        model_runtimes = {}
        for name, model in config.environment.models.items():
            named_runtime = load_model_runtime(environment_for_model(config.environment, model))
            if named_runtime.tokenizer.fingerprint != model_runtime.tokenizer.fingerprint:
                raise ValueError(
                    f"named model {name!r} does not resolve to the shared tokenizer "
                    "fingerprint; set environment.tokenizer.source and revision explicitly"
                )
            model_runtimes[name] = named_runtime
    except Exception as error:
        issues.append(
            ValidationIssue(
                "MI-RUNTIME-003",
                ValidationPhase.RUNTIME,
                f"failed to initialize model/tokenizer: {error}",
                config_path=str(config_path),
                field_path="environment.model",
            )
        )
        return issues, None, {}
    tokenizer = model_runtime.tokenizer
    issues.extend(
        _operator_runtime_issues(
            config,
            datasets,
            tokenizer,
            config_path=config_path,
        )
    )
    try:
        max_length = config.environment.tokenizer.max_length
        span_fields: dict[str, list[tuple[str, str | None, str, str]]] = {}
        for step in config.steps:
            if step.operator != "capture_activations":
                continue
            dataset_name = _environment_dataset_name(step.inputs.get("data"))
            selector = step.params.get("tokens") or step.params.get("token_selector")
            if (
                dataset_name is not None
                and isinstance(selector, dict)
                and selector.get("mode") == "span"
                and isinstance(selector.get("field"), str)
            ):
                span_fields.setdefault(dataset_name, []).append(
                    (
                        selector["field"],
                        step.params.get("input_member"),
                        step.id,
                        step.operator,
                    )
                )
        for name, records in datasets.items():
            dataset_config = config.environment.data[name]
            for record in records:
                inputs = record.get("input")
                values = list(inputs.values()) if isinstance(inputs, dict) else [inputs]
                lengths = [
                    len(tokenizer.encode(value)) for value in values if isinstance(value, str)
                ]
                if max_length is not None:
                    for length in lengths:
                        if length <= max_length:
                            continue
                        mode = dataset_config.tokenization.overflow.mode
                        if mode == "error":
                            issues.append(
                                ValidationIssue(
                                    "MI-SPAN-002",
                                    ValidationPhase.RUNTIME,
                                    "tokenized input exceeds tokenizer max_length",
                                    config_path=str(config_path),
                                    field_path=f"environment.data.{name}.tokenization.overflow",
                                    record_id=record.get("id"),
                                    expected=f"length <= {max_length}",
                                    observed=length,
                                )
                            )
                for field, input_member, step_id, operator in span_fields.get(name, []):
                    span = record.get(field)
                    if isinstance(span, dict):
                        start, end = span.get("start"), span.get("end")
                    elif isinstance(span, list | tuple) and len(span) == 2:
                        start, end = span
                    else:
                        continue
                    if not isinstance(start, int) or not isinstance(end, int):
                        continue
                    selected_input = inputs
                    if isinstance(inputs, dict):
                        selected_input = (
                            inputs.get(input_member)
                            if isinstance(input_member, str)
                            else next(iter(inputs.values()), None)
                        )
                    if not isinstance(selected_input, str):
                        continue
                    length = len(tokenizer.encode(selected_input))
                    if end > length:
                        issues.append(
                            ValidationIssue(
                                "MI-SPAN-003",
                                ValidationPhase.RUNTIME,
                                "required span exceeds the tokenized input",
                                config_path=str(config_path),
                                field_path=f"environment.data.{name}.{field}",
                                step_id=step_id,
                                operator=operator,
                                record_id=record.get("id"),
                                expected=f"end <= {length}",
                                observed=[start, end],
                            )
                        )
                        continue
                    if (
                        max_length is not None
                        and length > max_length
                        and dataset_config.tokenization.overflow.mode == "truncate"
                    ):
                        truncation_side = config.environment.tokenizer.truncation_side
                        destroyed = (
                            end > max_length
                            if truncation_side == "right"
                            else start < length - max_length
                        )
                        if destroyed:
                            issues.append(
                                ValidationIssue(
                                    "MI-SPAN-004",
                                    ValidationPhase.RUNTIME,
                                    "truncation destroys a span required by an operator",
                                    config_path=str(config_path),
                                    field_path=f"environment.data.{name}.{field}",
                                    step_id=step_id,
                                    operator=operator,
                                    record_id=record.get("id"),
                                    expected="required span survives truncation",
                                    observed={
                                        "span": [start, end],
                                        "length": length,
                                        "max_length": max_length,
                                        "truncation_side": truncation_side,
                                    },
                                )
                            )
        if not issues:
            required_spans = explicit_span_fields(config)
            for name, records in datasets.items():
                spans = required_spans.get(name, frozenset())
                field_path = (
                    f"environment.data.{name}"
                    if any(not field.endswith("_span") for field in spans)
                    else "environment.tokenizer"
                )
                for record in records:
                    try:
                        materialize_dataset_layouts(
                            [record],
                            dataset_config=config.environment.data[name],
                            tokenizer_config=config.environment.tokenizer,
                            tokenizer=tokenizer,
                            span_fields=spans,
                        )
                    except (TypeError, ValueError) as error:
                        issues.append(
                            ValidationIssue(
                                "MI-RUNTIME-004",
                                ValidationPhase.RUNTIME,
                                f"token layout materialization failed: {error}",
                                config_path=str(config_path),
                                field_path=field_path,
                                record_id=record.get("id"),
                            )
                        )
    except (TypeError, ValueError) as error:
        issues.append(
            ValidationIssue(
                "MI-RUNTIME-004",
                ValidationPhase.RUNTIME,
                f"token layout materialization failed: {error}",
                config_path=str(config_path),
                field_path="environment.tokenizer",
            )
        )
    return issues, model_runtime, model_runtimes
