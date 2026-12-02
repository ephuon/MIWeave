from __future__ import annotations

from typing import Literal

from mi.operators.shared.params import (
    GroupValue,
    StrictParams,
)


class SelectProbeRankedCandidatesParams(StrictParams):
    group_by: str
    positive_label: GroupValue
    candidate_id_field: str
    eligibility_field: str | None = None
    tie_break: Literal["candidate_id_ascending", "candidate_order"] = "candidate_order"
