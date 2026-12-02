from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mi.core.errors import ValidationIssue, ValidationPhase
from mi.runtime.model_runtime import ModelRuntime


@dataclass
class PreflightResult:
    issues: list[ValidationIssue]
    resolved: dict[str, Any] | None = None
    datasets: dict[str, list[dict[str, Any]]] | None = None
    model_runtime: ModelRuntime | None = None
    model_runtimes: dict[str, ModelRuntime] | None = None


def _step_issue(
    code: str,
    phase: ValidationPhase,
    message: str,
    *,
    config_path: Path,
    step: Any,
    record_id: Any = None,
    field_path: str | None = None,
    expected: Any = None,
    observed: Any = None,
) -> ValidationIssue:
    return ValidationIssue(
        code,
        phase,
        message,
        config_path=str(config_path),
        field_path=field_path,
        step_id=step.id,
        operator=step.operator,
        record_id=record_id,
        expected=expected,
        observed=observed,
    )
