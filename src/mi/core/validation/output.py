from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mi.core.errors import ValidationIssue, ValidationPhase


def output_validate(
    resolved: dict[str, Any],
    *,
    config_path: Path,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for field in ("cache_dir", "output_dir"):
        path = Path(resolved["environment"]["runtime"][field])
        if path.exists() and not path.is_dir():
            issues.append(
                ValidationIssue(
                    "MI-OUTPUT-005",
                    ValidationPhase.OUTPUT,
                    f"{field} exists but is not a directory",
                    config_path=str(config_path),
                    field_path=f"environment.runtime.{field}",
                    expected="directory path",
                    observed=str(path),
                )
            )
            continue
        ancestor = path
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        if not ancestor.is_dir() or not os.access(ancestor, os.W_OK):
            issues.append(
                ValidationIssue(
                    "MI-OUTPUT-006",
                    ValidationPhase.OUTPUT,
                    f"{field} has no writable existing ancestor",
                    config_path=str(config_path),
                    field_path=f"environment.runtime.{field}",
                    observed=str(path),
                )
            )
    return issues
