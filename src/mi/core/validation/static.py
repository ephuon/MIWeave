from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import ValidationError

from mi.core.errors import ValidationIssue, ValidationPhase
from mi.core.references import EnvironmentReference, StepReference, parse_reference
from mi.core.schema import ExperimentConfig
from mi.operators.registry import OperatorRegistry


def _env_type(reference: EnvironmentReference) -> str:
    return {
        "model": "ModelHandle",
        "models": "ModelHandle",
        "tokenizer": "Tokenizer",
        "data": "DatasetView",
        "assets": "Asset",
    }[reference.kind]


def _compatible(
    actual: str,
    expected: str,
    accepted_types: frozenset[str] = frozenset(),
) -> bool:
    aliases = {
        "Selection": {
            "Selection",
            "StyleNeuronSelection",
            "NeuronSelection",
            "RecordNeuronSelection",
        },
        "Asset": {"Asset"},
    }
    return actual == expected or actual in accepted_types or actual in aliases.get(expected, set())


def static_validate(
    config: ExperimentConfig,
    registry: OperatorRegistry,
    *,
    config_path: Path | None = None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    prior: dict[str, Any] = {}
    for step in config.steps:
        definition = registry.get(step.operator)
        if definition is None:
            issues.append(
                ValidationIssue(
                    "MI-OP-001",
                    ValidationPhase.STATIC,
                    f"unknown operator: {step.operator}",
                    config_path=str(config_path) if config_path else None,
                    step_id=step.id,
                    operator=step.operator,
                )
            )
            prior[step.id] = None
            continue
        if config.environment.runtime.parallel is not None and definition.parallel_strategy is None:
            issues.append(
                ValidationIssue(
                    "MI-PARALLEL-001",
                    ValidationPhase.STATIC,
                    f"operator has no declared data-parallel strategy: {step.operator}",
                    config_path=str(config_path) if config_path else None,
                    field_path=f"steps.{step.id}.operator",
                    step_id=step.id,
                    operator=step.operator,
                )
            )
        try:
            definition.params_model.model_validate(step.params, strict=True)
        except ValidationError as error:
            for item in error.errors():
                error_type = item["type"]
                if error_type == "extra_forbidden":
                    code = "MI-PARAM-001"
                elif error_type == "missing":
                    code = "MI-PARAM-002"
                else:
                    code = "MI-PARAM-003"
                location = ".".join(str(part) for part in item["loc"])
                suffix = f".{location}" if location else ""
                issues.append(
                    ValidationIssue(
                        code,
                        ValidationPhase.STATIC,
                        item["msg"],
                        config_path=str(config_path) if config_path else None,
                        field_path=f"steps.{step.id}.params{suffix}",
                        step_id=step.id,
                        operator=step.operator,
                        observed=item.get("input"),
                    )
                )
        unknown_ports = sorted(set(step.inputs) - set(definition.inputs))
        for port in unknown_ports:
            issues.append(
                ValidationIssue(
                    "MI-PORT-001",
                    ValidationPhase.STATIC,
                    f"unknown input port {port!r} for {step.operator}",
                    step_id=step.id,
                    operator=step.operator,
                )
            )
        for port, port_def in definition.inputs.items():
            if port_def.required and port not in step.inputs:
                issues.append(
                    ValidationIssue(
                        "MI-PORT-002",
                        ValidationPhase.STATIC,
                        f"missing required input port {port!r}",
                        step_id=step.id,
                        operator=step.operator,
                    )
                )
        for port, raw_values in step.inputs.items():
            requested_port_def = definition.inputs.get(port)
            if requested_port_def is None:
                continue
            values = raw_values if isinstance(raw_values, list) else [raw_values]
            if isinstance(raw_values, list) and not requested_port_def.accepts_many:
                issues.append(
                    ValidationIssue(
                        "MI-TYPE-002",
                        ValidationPhase.STATIC,
                        f"input port {port!r} does not accept a reference list",
                        step_id=step.id,
                        operator=step.operator,
                    )
                )
            for value in values:
                try:
                    reference = parse_reference(value)
                except ValueError as error:
                    issues.append(
                        ValidationIssue(
                            "MI-REF-001",
                            ValidationPhase.STATIC,
                            str(error),
                            step_id=step.id,
                            operator=step.operator,
                            observed=value,
                        )
                    )
                    continue
                actual_type: str | None = None
                if isinstance(reference, EnvironmentReference):
                    if reference.kind == "data" and reference.name not in config.environment.data:
                        issues.append(
                            ValidationIssue(
                                "MI-REF-003",
                                ValidationPhase.STATIC,
                                f"unknown dataset: {reference.name}",
                                step_id=step.id,
                            )
                        )
                        continue
                    if (
                        reference.kind == "models"
                        and reference.name not in config.environment.models
                    ):
                        issues.append(
                            ValidationIssue(
                                "MI-REF-003",
                                ValidationPhase.STATIC,
                                f"unknown named model: {reference.name}",
                                step_id=step.id,
                            )
                        )
                        continue
                    if (
                        reference.kind == "assets"
                        and reference.name not in config.environment.assets
                    ):
                        issues.append(
                            ValidationIssue(
                                "MI-REF-003",
                                ValidationPhase.STATIC,
                                f"unknown asset: {reference.name}",
                                step_id=step.id,
                            )
                        )
                        continue
                    if reference.kind == "assets":
                        assert reference.name is not None
                        asset_kind = config.environment.assets[reference.name].kind
                        actual_type = (
                            "Asset" if requested_port_def.type_name == "Asset" else asset_kind
                        )
                    else:
                        actual_type = _env_type(reference)
                elif reference.step_id not in prior:
                    issues.append(
                        ValidationIssue(
                            "MI-REF-002",
                            ValidationPhase.STATIC,
                            f"step reference is missing or forward: {reference.raw}",
                            step_id=step.id,
                            operator=step.operator,
                        )
                    )
                    continue
                else:
                    source = prior[reference.step_id]
                    if source is None or reference.output_port not in source.outputs:
                        issues.append(
                            ValidationIssue(
                                "MI-PORT-003",
                                ValidationPhase.STATIC,
                                f"unknown output port: {reference.raw}",
                                step_id=step.id,
                            )
                        )
                        continue
                    actual_type = source.outputs[reference.output_port].type_name
                if actual_type and not _compatible(
                    actual_type,
                    requested_port_def.type_name,
                    requested_port_def.accepted_types,
                ):
                    issues.append(
                        ValidationIssue(
                            "MI-TYPE-001",
                            ValidationPhase.STATIC,
                            f"{value} has type {actual_type}, "
                            f"expected {requested_port_def.type_name}",
                            step_id=step.id,
                            operator=step.operator,
                        )
                    )
        prior[step.id] = definition

    for output_index, raw in enumerate(config.outputs):
        field_path = f"outputs.{output_index}"
        try:
            reference = parse_reference(raw)
        except ValueError as error:
            issues.append(
                ValidationIssue(
                    "MI-REF-001",
                    ValidationPhase.STATIC,
                    str(error),
                    config_path=str(config_path) if config_path else None,
                    field_path=field_path,
                    observed=raw,
                )
            )
            continue
        if not isinstance(reference, StepReference):
            issues.append(
                ValidationIssue(
                    "MI-OUTPUT-001",
                    ValidationPhase.STATIC,
                    "top-level outputs must reference step outputs",
                    config_path=str(config_path) if config_path else None,
                    field_path=field_path,
                    observed=raw,
                )
            )
            continue
        source = prior.get(reference.step_id)
        if source is None or reference.output_port not in source.outputs:
            issues.append(
                ValidationIssue(
                    "MI-OUTPUT-002",
                    ValidationPhase.STATIC,
                    f"unknown top-level output: {raw}",
                    config_path=str(config_path) if config_path else None,
                    field_path=field_path,
                )
            )
    return issues
