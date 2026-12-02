from importlib import import_module

from mi.operators import expansion
from mi.operators.directions.select_contrastive_direction import operator as selection_operator
from mi.operators.intervention.direction_project_out import operator as projection_operator
from mi.operators.shared.directions import _direction_payload, _direction_values


def test_direction_helpers_are_unique_across_migrated_and_remaining_consumers():
    assert selection_operator._direction_payload is _direction_payload
    assert expansion.select_contrastive_direction.__globals__["_direction_payload"] is (
        _direction_payload
    )
    for name in (
        "build_contrastive_mean_direction",
        "fit_contrastive_pca_direction",
        "fit_persona_directions",
        "fit_contrastive_centroid_directions",
    ):
        module = import_module(f"mi.operators.directions.{name}.operator")
        assert module._direction_payload is _direction_payload
    module = import_module("mi.operators.evaluation.score_direction_projection.operator")
    assert module._direction_values is projection_operator._direction_values is _direction_values
