from __future__ import annotations

from typing import Any, Literal

from mi.operators.shared.params import (
    StrictParams,
)


class EAPDiscoverCircuitParams(StrictParams):
    clean_member: str
    corrupted_member: str
    objective: Literal["scorer"] = "scorer"
    metric_tokens: Any = "last"
    graph: Any
    score_reduction: Literal["mean_absolute"] = "mean_absolute"
    selection: Any
