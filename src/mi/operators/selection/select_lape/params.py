from __future__ import annotations

from typing import Annotated

from pydantic import Field

from mi.operators.shared.params import (
    StrictParams,
)


class SelectLapeParams(StrictParams):
    filter_rate: Annotated[float, Field(ge=0, lt=1)] = 0.95
    top_rate: Annotated[float, Field(gt=0, le=1)] = 0.01
    activation_bar_ratio: Annotated[float, Field(ge=0, lt=1)] = 0.95
