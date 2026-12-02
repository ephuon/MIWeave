from __future__ import annotations

from typing import Annotated

from pydantic import Field

from mi.operators.attribution.attribute_units.params import AttributeUnitsParams


class AttributeSelectUnitsParams(AttributeUnitsParams):
    threshold_ratio: Annotated[float, Field(gt=0, le=1)]
