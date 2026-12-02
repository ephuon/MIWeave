from __future__ import annotations

import torch

from mi.operators.shared.interventions import (
    _unit_replacement,
)


def test_zero_unit_intervention_does_not_require_a_scale_factor() -> None:
    values = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    replacement = _unit_replacement(
        {"action": "zero", "factor": None, "tokens": "all_valid"},
        torch.ones((1, 2), dtype=torch.long),
        [1],
    )

    observed = replacement(values)

    assert torch.equal(observed, torch.tensor([[[1.0, 0.0], [3.0, 0.0]]]))


def test_migrated_intervention_helpers_are_shared_by_generation_and_scoring():
    from mi.operators.evaluation.score_model import operator as scoring
    from mi.operators.generation.generate_text import operator as generation
    from mi.operators.generation.generate_with_unit_intervention import operator as unit_generation
    from mi.operators.shared import interventions

    assert generation._plans is scoring._plans is interventions._plans
    assert generation._apply_plans is interventions._apply_plans
    assert scoring._forward_with_plans is interventions._forward_with_plans
    assert unit_generation.common.generate_text is generation.generate_text


def test_masked_helpers_and_generation_parameter_inheritance_keep_identity():
    from mi.operators import params
    from mi.operators.attribution.attribute_units import operator as attribution
    from mi.operators.evaluation.score_targets import operator as targets
    from mi.operators.generation.dola import operator as decoding
    from mi.operators.generation.generate_with_unit_intervention.params import (
        UnitInterventionGenerationParams,
    )
    from mi.operators.shared import capture
    from mi.operators.shared.params import _score_metrics

    assert attribution._masked_record is targets._masked_record is capture._masked_record
    assert decoding._tensor is targets._tensor is capture._tensor
    assert params.GenerateWithBoundedDirectionParams.__bases__ == (
        UnitInterventionGenerationParams,
    )
    assert params.ScoreActivationReplacementsParams.model_fields["metrics"].default_factory is (
        _score_metrics
    )
