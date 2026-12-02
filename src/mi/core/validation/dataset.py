from __future__ import annotations

from pathlib import Path
from typing import Any

from mi.core.errors import ValidationIssue, ValidationPhase
from mi.core.references import EnvironmentReference, parse_reference
from mi.core.schema import ExperimentConfig
from mi.data.loading import validate_and_normalize_dataset
from mi.runtime.checksums import validate_file_checksum

from .types import _step_issue

_REQUIRED_DATA_FIELDS: dict[str, tuple[str, ...]] = {
    "capture_activations": ("input",),
    "generate_text": ("input",),
    "select_activation_change_units": ("input",),
    "generate_with_unit_patch": ("input",),
    "evaluate_generations": ("reference",),
    "build_direction": ("input",),
    "score_model": ("input",),
    "score_continuations": ("input",),
    "evaluate_generation_quality": ("input", "reference"),
    "compute_activation_second_moment": ("input",),
    "rome.compute_update": ("input", "target"),
    "memit.compute_updates": ("input", "target"),
    "attribute_units": ("input", "target"),
    "score_targets": ("input", "target"),
    "dola.decode": ("input",),
    "acdc.discover_circuit": ("input",),
    "causal_tracing.run": ("input", "subject", "target"),
    "compute_activation_frequency": ("input",),
    "style_neurons.steer_decode": ("input",),
}


def _environment_dataset_name(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    try:
        reference = parse_reference(raw)
    except ValueError:
        return None
    if isinstance(reference, EnvironmentReference) and reference.kind == "data":
        return reference.name
    return None


def _operator_dataset_issues(
    step: Any,
    records: list[dict[str, Any]],
    *,
    config_path: Path,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if step.operator == "rome.compute_update" and len(records) != 1:
        issues.append(
            _step_issue(
                "MI-DATA-020",
                ValidationPhase.DATASET,
                "ROME requires exactly one edit record",
                config_path=config_path,
                step=step,
                expected=1,
                observed=len(records),
            )
        )
    if step.operator in {"rome.compute_update", "memit.compute_updates"}:
        prompts: set[str] = set()
        edit_coordinates: set[tuple[str, str]] = set()
        for record in records:
            subject = record.get("subject")
            prompt = record.get("input")
            if (
                isinstance(prompt, str)
                and isinstance(subject, str)
                and subject
                and prompt.count(subject) != 1
            ):
                issues.append(
                    _step_issue(
                        "MI-DATA-021",
                        ValidationPhase.DATASET,
                        "subject must appear exactly once in the edit prompt",
                        config_path=config_path,
                        step=step,
                        record_id=record.get("id"),
                        observed=subject,
                    )
                )
            if step.operator == "memit.compute_updates":
                edit_key = record.get("edit_key")
                coordinate = (str(subject or ""), str(edit_key or ""))
                if (
                    not all(coordinate)
                    or coordinate in edit_coordinates
                    or not isinstance(prompt, str)
                    or prompt in prompts
                ):
                    issues.append(
                        _step_issue(
                            "MI-DATA-022",
                            ValidationPhase.DATASET,
                            "MEMIT prompts and (subject, edit_key) coordinates must be unique",
                            config_path=config_path,
                            step=step,
                            record_id=record.get("id"),
                            observed={"subject": subject, "edit_key": edit_key, "input": prompt},
                        )
                    )
                edit_coordinates.add(coordinate)
                if isinstance(prompt, str):
                    prompts.add(prompt)
    if step.operator == "dola.decode" and step.params.get("task") == "score_candidates":
        for record in records:
            candidates = record.get("candidates")
            if (
                not isinstance(candidates, list)
                or not candidates
                or any(not isinstance(value, str) or not value for value in candidates)
            ):
                issues.append(
                    _step_issue(
                        "MI-DATA-023",
                        ValidationPhase.DATASET,
                        "DoLa candidate scoring requires a non-empty string candidate list",
                        config_path=config_path,
                        step=step,
                        record_id=record.get("id"),
                        observed=candidates,
                    )
                )
    if step.operator == "acdc.discover_circuit":
        clean = step.params.get("clean_member")
        corrupted = step.params.get("corrupted_member")
        for record in records:
            value = record.get("input")
            required_members = [clean]
            if step.params.get("patch_source", "corrupted") == "corrupted":
                required_members.append(corrupted)
            if not isinstance(value, dict) or any(
                not isinstance(member, str) or not isinstance(value.get(member), str)
                for member in required_members
            ):
                issues.append(
                    _step_issue(
                        "MI-DATA-024",
                        ValidationPhase.DATASET,
                        "ACDC input does not contain the declared paired members",
                        config_path=config_path,
                        step=step,
                        record_id=record.get("id"),
                        observed=value,
                    )
                )
    if step.operator == "compute_activation_frequency":
        group = step.params.get("group_by")
        for record in records:
            if record.get("_groups", {}).get(group) is None:
                issues.append(
                    _step_issue(
                        "MI-DATA-025",
                        ValidationPhase.DATASET,
                        "activation-frequency record has no declared group value",
                        config_path=config_path,
                        step=step,
                        record_id=record.get("id"),
                        observed=group,
                    )
                )
    return issues


def dataset_validate(
    config: ExperimentConfig,
    resolved: dict[str, Any],
    *,
    config_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], list[ValidationIssue]]:
    datasets: dict[str, list[dict[str, Any]]] = {}
    issues: list[ValidationIssue] = []
    for name, dataset_config in config.environment.data.items():
        source = Path(resolved["environment"]["data"][name]["source"])
        try:
            content_digest = validate_file_checksum(source, dataset_config.checksum)
            resolved["_resolved_paths"][f"environment.data.{name}.source"]["content_digest"] = (
                content_digest
            )
        except (OSError, ValueError) as error:
            issues.append(
                ValidationIssue(
                    "MI-CHECKSUM-002",
                    ValidationPhase.DATASET,
                    str(error),
                    config_path=str(config_path),
                    field_path=f"environment.data.{name}.checksum",
                    observed=dataset_config.checksum,
                )
            )
            continue
        records, dataset_issues = validate_and_normalize_dataset(
            name=name,
            config=dataset_config,
            source=source,
            config_path=config_path,
        )
        datasets[name] = records
        issues.extend(dataset_issues)
    if issues:
        return datasets, issues

    for step in config.steps:
        dataset_name = _environment_dataset_name(step.inputs.get("data"))
        if dataset_name is None or dataset_name not in datasets:
            continue
        records = datasets[dataset_name]
        required = list(_REQUIRED_DATA_FIELDS.get(step.operator, ()))
        definition = step.operator
        params = step.params
        if definition == "train_probe":
            required.append(str(params.get("label_field", "label")))
        if definition == "dola.decode" and params.get("task") == "score_candidates":
            required.append("candidates")
        if definition in {"rome.compute_update", "memit.compute_updates"}:
            required.append("subject")
        if definition == "memit.compute_updates":
            required.append("edit_key")
        if definition == "capture_activations":
            selector = params.get("tokens") or params.get("token_selector")
            if isinstance(selector, dict) and selector.get("mode") == "span":
                field = selector.get("field")
                if isinstance(field, str):
                    required.append(field)
            required.extend(
                field for field in params.get("token_annotations", []) if isinstance(field, str)
            )
        dataset_config = config.environment.data[dataset_name]
        group_fields: list[str] = []
        group_by = params.get("group_by")
        if isinstance(group_by, str):
            group_fields.append(group_by)
        elif isinstance(group_by, list):
            group_fields.extend(item for item in group_by if isinstance(item, str))
        for group in group_fields:
            if group not in dataset_config.groups:
                issues.append(
                    ValidationIssue(
                        "MI-DATA-011",
                        ValidationPhase.DATASET,
                        f"operator group is not declared by dataset: {group}",
                        config_path=str(config_path),
                        field_path=f"steps.{step.id}.params.group_by",
                        step_id=step.id,
                        operator=step.operator,
                        expected=sorted(dataset_config.groups),
                        observed=group,
                    )
                )
        for record in records:
            record_id = record.get("id")
            for field in required:
                if field not in record:
                    issues.append(
                        ValidationIssue(
                            "MI-DATA-012",
                            ValidationPhase.DATASET,
                            f"record is missing field required by {step.operator}: {field}",
                            config_path=str(config_path),
                            field_path=f"environment.data.{dataset_name}.{field}",
                            step_id=step.id,
                            operator=step.operator,
                            record_id=record_id,
                        )
                    )
            selector = params.get("tokens")
            if (
                step.operator == "capture_activations"
                and isinstance(selector, dict)
                and selector.get("mode") == "span"
                and isinstance(selector.get("field"), str)
            ):
                span = record.get(selector["field"])
                valid_span = (
                    isinstance(span, list | tuple)
                    and len(span) == 2
                    and all(isinstance(item, int) and not isinstance(item, bool) for item in span)
                    and 0 <= span[0] < span[1]
                ) or (
                    isinstance(span, dict)
                    and isinstance(span.get("start"), int)
                    and isinstance(span.get("end"), int)
                    and 0 <= span["start"] < span["end"]
                )
                if span is not None and not valid_span:
                    issues.append(
                        ValidationIssue(
                            "MI-SPAN-001",
                            ValidationPhase.DATASET,
                            "span must be a non-empty half-open [start, end) interval",
                            config_path=str(config_path),
                            field_path=f"environment.data.{dataset_name}.{selector['field']}",
                            step_id=step.id,
                            operator=step.operator,
                            record_id=record_id,
                            observed=span,
                        )
                    )
        issues.extend(_operator_dataset_issues(step, records, config_path=config_path))
    return datasets, issues
