from __future__ import annotations

from pathlib import Path

import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError

from mi.core.errors import ValidationIssue, ValidationPhase
from mi.core.schema import ExperimentConfig


def load_config(path: Path) -> tuple[ExperimentConfig | None, list[ValidationIssue]]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        return None, [
            ValidationIssue(
                code="MI-PARSE-001",
                phase=ValidationPhase.PARSE,
                message=str(error),
                config_path=str(path),
            )
        ]
    try:
        return ExperimentConfig.model_validate(raw, strict=True), []
    except ValidationError as error:
        issues = []
        for item in error.errors():
            issues.append(
                ValidationIssue(
                    code="MI-SCHEMA-001",
                    phase=ValidationPhase.PARSE,
                    message=item["msg"],
                    config_path=str(path),
                    field_path=".".join(str(part) for part in item["loc"]),
                    observed=item.get("input"),
                )
            )
        return None, issues
