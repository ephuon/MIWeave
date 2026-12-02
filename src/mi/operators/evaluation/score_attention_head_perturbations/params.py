from __future__ import annotations

from typing import Literal

from mi.operators.shared.params import (
    LayerList,
    NonNegativeInt,
    PositiveFloat,
    StrictParams,
)


class ScoreAttentionHeadPerturbationsParams(StrictParams):
    layers: LayerList
    heads: Literal["all"] | list[NonNegativeInt]
    stage: Literal["q_pre_rope", "k_pre_rope", "value_head_output"]
    mode: Literal["zero", "scale"]
    scale_factor: float = 0.0
    metric: Literal["next_token_kl", "forward_kl", "score_delta"]
    epsilon: PositiveFloat = 1e-12
