from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class ValidationPhase(StrEnum):
    PARSE = "parse"
    STATIC = "static"
    RESOLVE = "resolve"
    CAPABILITY = "capability"
    DATASET = "dataset"
    RUNTIME = "runtime"
    OUTPUT = "output"


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    phase: ValidationPhase
    message: str
    config_path: str | None = None
    field_path: str | None = None
    step_id: str | None = None
    operator: str | None = None
    record_id: str | int | None = None
    expected: Any = None
    observed: Any = None
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["phase"] = self.phase.value
        return value


class MIError(RuntimeError):
    def __init__(self, issues: list[ValidationIssue]):
        self.issues = issues
        super().__init__("; ".join(issue.message for issue in issues))
