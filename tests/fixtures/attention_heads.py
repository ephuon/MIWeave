from __future__ import annotations

from tests.expansion_helpers import (
    artifact,
    dataset,
)


def _head_params(**overrides):
    return {
        "layers": [0, 1],
        "heads": "all",
        "stage": "value_head_output",
        "mode": "zero",
        "scale_factor": 0.0,
        "metric": "next_token_kl",
        "epsilon": 1e-12,
        **overrides,
    }


def _sahara_data(context):
    return dataset(
        context,
        [{"id": "a", "input": "abc"}, {"id": "b", "input": "xyz"}, {"id": "c", "input": "def"}],
    )


def _sahara_params(**overrides):
    return {
        "search_steps": 1,
        "layers": [0, 1],
        "heads": "all",
        "stage": "value_head_output",
        "mode": "zero",
        "scale_factor": 0.0,
        "representation": "model_final_norm",
        "subspace_rank": 1,
        "comparison": "original_baseline",
        "score": "principal_angle_degrees",
        **overrides,
    }


def _head_set(context, heads=None):
    return artifact(
        "AttentionHeadSet",
        {
            "heads": heads or [{"layer": 0, "head": 0}],
            "stage": "value_head_output",
            "model_fingerprint": context.model.fingerprint,
        },
    )
