from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from mi.operators.shared.params import (
    StrictParams,
)


class SelectUnitScoreContrastParams(StrictParams):
    operation: Literal["left_minus_right"] = "left_minus_right"
    threshold_ratio: Annotated[float, Field(gt=0, le=1)] = 0.2
