from __future__ import annotations

from mi.core.artifacts import Artifact
from tests.expansion_helpers import (
    artifact,
)


def _direction(context, values: list[float] | None = None, *, layer: int = 0) -> Artifact:
    config = context.model.model.config
    if isinstance(config, dict):
        hidden_size = int(config["hidden_size"])
    else:
        configured_size = getattr(config, "hidden_size", None)
        hidden_size = int(configured_size if configured_size is not None else config.n_embd)
    values = values or [1.0] * hidden_size
    return artifact(
        "ResidualDirection",
        {
            "values": values,
            "direction": values,
            "source_component": "layer.output",
            "source_layer": layer,
            "layer": layer,
            "model_fingerprint": context.model.fingerprint,
            "tokenizer_fingerprint": context.tokenizer.fingerprint,
        },
        model_fingerprint=context.model.fingerprint,
        tokenizer_fingerprint=context.tokenizer.fingerprint,
    )


def _direction_set(context) -> Artifact:
    direction = _direction(context).payload
    return artifact(
        "ResidualDirectionSet",
        {"directions": [direction], "model_fingerprint": context.model.fingerprint},
        model_fingerprint=context.model.fingerprint,
    )


def _conditional_params(**overrides):
    return {
        "condition_layer": 0,
        "condition_component": "layer.input",
        "condition_reduction": "mean_valid",
        "score_transform": "tanh_projection_cosine",
        "comparator": "greater_than",
        "threshold": -1.0,
        "behavior_layer": 1,
        "behavior_component": "layer.input",
        "strength": 4.0,
        "schedule": "prefill_and_decode",
        "strategy": "greedy",
        "max_new_tokens": 4,
        **overrides,
    }
