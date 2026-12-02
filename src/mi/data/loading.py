from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mi.core.artifacts import stable_digest
from mi.core.errors import ValidationIssue, ValidationPhase
from mi.core.schema import DatasetConfig

SUPPORTED_LOADERS = frozenset({"json", "jsonl"})


def load_records(path: Path, loader: str) -> list[Any]:
    if loader == "jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if loader == "json":
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else [value]
    raise ValueError(f"unsupported dataset loader: {loader}")


def normalize_record(raw: dict[str, Any], config: DatasetConfig) -> dict[str, Any]:
    fields = config.fields
    normalized = dict(raw) if fields is None else {}
    if fields is not None:
        for alias, source in fields.items():
            if source not in raw:
                raise ValueError(f"source field {source!r} is missing")
            normalized[alias] = raw[source]
    if config.pairing and config.pairing.mode == "paired":
        assert config.pairing.fields is not None
        normalized["input"] = {name: normalized[name] for name in config.pairing.fields}
    for group, source in config.groups.items():
        if source not in raw:
            raise ValueError(f"group field {source!r} is missing")
        normalized.setdefault("_groups", {})[group] = raw[source]
    normalized.setdefault("id", raw.get("id", stable_digest(raw)[:12]))
    return normalized


def validate_and_normalize_dataset(
    *,
    name: str,
    config: DatasetConfig,
    source: Path,
    config_path: Path,
) -> tuple[list[dict[str, Any]], list[ValidationIssue]]:
    field_prefix = f"environment.data.{name}"
    if config.loader not in SUPPORTED_LOADERS:
        return [], [
            ValidationIssue(
                "MI-DATA-001",
                ValidationPhase.DATASET,
                f"unsupported dataset loader: {config.loader}",
                config_path=str(config_path),
                field_path=f"{field_prefix}.loader",
                expected=sorted(SUPPORTED_LOADERS),
                observed=config.loader,
            )
        ]
    try:
        raw_records = load_records(source, config.loader)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        return [], [
            ValidationIssue(
                "MI-DATA-002",
                ValidationPhase.DATASET,
                f"cannot load dataset {name!r}: {error}",
                config_path=str(config_path),
                field_path=f"{field_prefix}.source",
                observed=str(source),
            )
        ]
    if not raw_records:
        return [], [
            ValidationIssue(
                "MI-DATA-003",
                ValidationPhase.DATASET,
                f"dataset {name!r} must contain at least one record",
                config_path=str(config_path),
                field_path=field_prefix,
                expected="non-empty dataset",
                observed=0,
            )
        ]

    issues: list[ValidationIssue] = []
    records: list[dict[str, Any]] = []
    seen_ids: set[str | int] = set()
    for index, raw in enumerate(raw_records):
        record_id: str | int = index
        if not isinstance(raw, dict):
            issues.append(
                ValidationIssue(
                    "MI-DATA-004",
                    ValidationPhase.DATASET,
                    "dataset records must be objects",
                    config_path=str(config_path),
                    field_path=f"{field_prefix}[{index}]",
                    record_id=index,
                    expected="object",
                    observed=type(raw).__name__,
                )
            )
            continue
        candidate_id = raw.get((config.fields or {}).get("id", "id"))
        if candidate_id is None:
            candidate_id = stable_digest(raw)[:12]
        if isinstance(candidate_id, bool) or not isinstance(candidate_id, str | int):
            issues.append(
                ValidationIssue(
                    "MI-DATA-005",
                    ValidationPhase.DATASET,
                    "record id must be a string or integer",
                    config_path=str(config_path),
                    field_path=f"{field_prefix}[{index}].id",
                    record_id=index,
                    expected="string or integer",
                    observed=candidate_id,
                )
            )
            continue
        if isinstance(candidate_id, str) and not candidate_id:
            issues.append(
                ValidationIssue(
                    "MI-DATA-005",
                    ValidationPhase.DATASET,
                    "record id must not be empty",
                    config_path=str(config_path),
                    field_path=f"{field_prefix}[{index}].id",
                    record_id=index,
                )
            )
            continue
        record_id = candidate_id
        if record_id in seen_ids:
            issues.append(
                ValidationIssue(
                    "MI-DATA-006",
                    ValidationPhase.DATASET,
                    f"duplicate record id: {record_id!r}",
                    config_path=str(config_path),
                    field_path=f"{field_prefix}[{index}].id",
                    record_id=record_id,
                )
            )
            continue
        seen_ids.add(record_id)
        try:
            normalized = normalize_record(raw, config)
        except (KeyError, ValueError) as error:
            issues.append(
                ValidationIssue(
                    "MI-DATA-007",
                    ValidationPhase.DATASET,
                    str(error),
                    config_path=str(config_path),
                    field_path=f"{field_prefix}[{index}]",
                    record_id=record_id,
                )
            )
            continue
        if "input" not in normalized:
            issues.append(
                ValidationIssue(
                    "MI-DATA-008",
                    ValidationPhase.DATASET,
                    "normalized record is missing input",
                    config_path=str(config_path),
                    field_path=f"{field_prefix}[{index}].input",
                    record_id=record_id,
                )
            )
        if config.pairing and config.pairing.mode == "paired":
            assert config.pairing.fields is not None
            for member in config.pairing.fields:
                if member not in normalized:
                    issues.append(
                        ValidationIssue(
                            "MI-DATA-009",
                            ValidationPhase.DATASET,
                            f"paired member is missing: {member}",
                            config_path=str(config_path),
                            field_path=f"{field_prefix}[{index}].{member}",
                            record_id=record_id,
                        )
                    )
        for group in config.groups:
            value = normalized.get("_groups", {}).get(group)
            if isinstance(value, bool) or isinstance(value, str | int):
                continue
            issues.append(
                ValidationIssue(
                    "MI-DATA-010",
                    ValidationPhase.DATASET,
                    f"group {group!r} must be a string, integer, or boolean",
                    config_path=str(config_path),
                    field_path=f"{field_prefix}[{index}].groups.{group}",
                    record_id=record_id,
                    observed=value,
                )
            )
        records.append(normalized)
    return records, issues
