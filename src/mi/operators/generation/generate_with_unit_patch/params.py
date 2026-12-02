from __future__ import annotations

from typing import Literal

from mi.operators.shared.params import (
    PositiveInt,
    StrictParams,
)


class GenerateWithUnitPatchParams(StrictParams):
    component: Literal["mlp.post_activation"] = "mlp.post_activation"
    source: Literal["live_guide_model"] = "live_guide_model"
    schedule: Literal["prefill_and_decode"] = "prefill_and_decode"
    strategy: Literal["greedy"] = "greedy"
    max_new_tokens: PositiveInt = 128
    max_total_tokens: PositiveInt | None = None
    stop_on_eos: bool = True
