from __future__ import annotations

from pydantic import Field

from mi.operators.shared.params import (
    StrictParams,
)


class ClassifyGenerationsParams(StrictParams):
    target_label: str
    group_by: list[str] = Field(default_factory=list)
