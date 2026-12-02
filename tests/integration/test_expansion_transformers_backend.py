from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

from mi.operators.evaluation.score_activation_outliers.operator import score_activation_outliers
from mi.operators.observation.capture_attention_maps.operator import capture_attention_maps
from mi.operators.shared import interventions
from tests.expansion_helpers import toy_context
from tests.fixtures import attention_heads as head_fixtures
from tests.fixtures import transformers_context as advanced
from tests.fixtures.transformers_context import (
    _tiny_transformers_context as _tiny_transformers_context,
)
from tests.integration import test_expansion_observation as observation
from tests.integration.operators.attribution import test_compute_cett_contributions as cett
from tests.integration.operators.directions import (
    test_build_contrastive_mean_direction as build_contrastive_mean_direction_tests,
)
from tests.integration.operators.directions import (
    test_fit_contrastive_pca_direction as fit_contrastive_pca_direction_tests,
)
from tests.integration.operators.directions import (
    test_fit_persona_directions as fit_persona_directions_tests,
)
from tests.integration.operators.directions import (
    test_select_contrastive_direction as contrastive_tests,
)
from tests.integration.operators.evaluation import test_grokking as grokking_tests
from tests.integration.operators.evaluation import test_project_vocabulary as vocabulary
from tests.integration.operators.evaluation import (
    test_score_activation_replacements as replacement_tests,
)
from tests.integration.operators.evaluation import (
    test_score_direction_projection as score_direction_projection_tests,
)
from tests.integration.operators.evaluation import test_score_weight_outliers as weight_outliers
from tests.integration.operators.generation import (
    test_activation_sharpness_decode as sharpness_tests,
)
from tests.integration.operators.generation import (
    test_generate_with_bounded_direction as bounded_tests,
)
from tests.integration.operators.generation import (
    test_generate_with_conditional_direction as conditional_tests,
)
from tests.integration.operators.generation import (
    test_generate_with_unit_intervention as unit_generation,
)
from tests.integration.operators.intervention import (
    test_orthogonalize_residual_writers as writer_tests,
)
from tests.integration.operators.selection import test_select_safety_heads_sahara as sahara_tests
from tests.integration.operators.training import test_reft as reft_tests


@pytest.fixture
def context(tmp_path: Path):
    return toy_context(tmp_path)


def _activation_outliers(context: Any) -> None:
    rows = score_activation_outliers(
        context,
        {"data": context.datasets["records"]},
        {
            "component": "layer.output",
            "layers": [0],
            "relative_baseline": "median",
            "relative_multiplier": 0.01,
            "absolute_threshold": 0.0,
            "top_k": 2,
            "max_outliers_per_record_layer": 2,
        },
        "transformers-activation-outliers",
    )["outliers"].payload["rows"]
    assert rows and all(row["layer"] == 0 for row in rows)


def _attention_maps(context: Any) -> None:
    context = advanced._tiny_llama_context(context)
    context.model_runtime.model.train()
    original_attention = context.model_runtime.model.config._attn_implementation
    rows = capture_attention_maps(
        context,
        {"data": context.datasets["records"]},
        {"layers": [0], "quantity": "probabilities", "head_reduction": "none"},
        "transformers-attention-maps",
    )["maps"].payload["rows"]
    assert rows and len(rows[0]["values"]) == 4
    assert context.model_runtime.model.training is True
    assert context.model_runtime.model.config._attn_implementation == original_attention


def _bounded_direction(context: Any) -> None:
    # Token 3 is deliberately not EOS (1). Forward-budget coverage must not be
    # shortened by the randomly initialized tiny model ending generation early.
    with patch("mi.operators.generation.generate_text.operator._sample_token", return_value=3):
        bounded_tests.test_bounded_direction_applies_exact_forward_budget(
            context, 3, [True, True, True, False]
        )


OBSERVATION_CASES: list[tuple[str, Callable[[Any], None]]] = [
    ("score_activation_outliers", _activation_outliers),
    ("capture_attention_maps", _attention_maps),
    ("project_vocabulary", vocabulary.test_project_vocabulary_returns_sorted_probabilities),
    ("score_weight_outliers", weight_outliers.test_score_weight_outliers_matches_public_weight),
    (
        "compute_cett_contributions",
        cett.test_compute_cett_contributions_normalizes_each_token,
    ),
    (
        "build_contrastive_mean_direction",
        build_contrastive_mean_direction_tests.test_build_contrastive_mean_direction_returns_unit_vector,
    ),
    (
        "fit_contrastive_pca_direction",
        fit_contrastive_pca_direction_tests.test_fit_contrastive_pca_direction_outputs_diagnostics,
    ),
    (
        "fit_persona_directions",
        fit_persona_directions_tests.test_fit_persona_directions_uses_declared_spans,
    ),
    ("fit_and_score_centroid", observation.test_centroid_fit_and_score_round_trip),
    (
        "score_direction_projection",
        score_direction_projection_tests.test_score_direction_projection_uses_span_mean,
    ),
    (
        "select_contrastive_direction",
        contrastive_tests.test_select_contrastive_direction_orthogonalizes_nuisance,
    ),
]


@pytest.mark.parametrize(
    "_name, case", OBSERVATION_CASES, ids=[name for name, _ in OBSERVATION_CASES]
)
def test_declared_transformers_observation_backend(
    context: Any, _name: str, case: Callable[[Any], None]
) -> None:
    del _name
    case(_tiny_transformers_context(context))


GENERATION_CASES: list[tuple[str, Callable[[Any], None]]] = [
    (
        "score_activation_replacements",
        lambda context: replacement_tests.test_score_activation_replacements_scores_and_cleans_up(
            context, "zero"
        ),
    ),
    (
        "generate_with_unit_intervention",
        unit_generation.test_generate_with_unit_intervention_success_restores_model_state,
    ),
    (
        "generate_with_conditional_direction",
        conditional_tests.test_conditional_direction_records_dynamic_prefill_and_decode_latch,
    ),
    (
        "generate_with_bounded_direction",
        _bounded_direction,
    ),
    (
        "activation_sharpness_decode",
        sharpness_tests.test_activation_sharpness_generate_returns_finite_diagnostics,
    ),
]


@pytest.mark.parametrize(
    "_name, case", GENERATION_CASES, ids=[name for name, _ in GENERATION_CASES]
)
def test_declared_transformers_generation_backend(
    context: Any, _name: str, case: Callable[[Any], None]
) -> None:
    del _name
    case(_tiny_transformers_context(context))


def test_reft_declared_transformers_backend(context: Any) -> None:
    context = _tiny_transformers_context(context)
    reft_tests.test_reft_reports_finite_loss_and_frozen_base(context)


def test_checkpoint_declared_transformers_backend(context: Any, tmp_path: Path) -> None:
    context = _tiny_transformers_context(context)
    grokking_tests.test_checkpoint_series_loads_real_states_and_restores_base(context, tmp_path)


def test_residual_writer_orthogonalization_declared_transformers_backend(context: Any) -> None:
    context = _tiny_transformers_context(context)
    writer_tests.test_orthogonalize_uses_adapter_writer_inventory_and_preserves_base(context)


def test_sahara_declared_transformers_backend(context: Any) -> None:
    context = _tiny_transformers_context(context)
    result = sahara_tests.select_safety_heads_sahara(
        context,
        {"data": head_fixtures._sahara_data(context)},
        head_fixtures._sahara_params(layers=[0], heads=[0]),
        "transformers-sahara",
    )
    assert result["heads"].payload["heads"] == [{"layer": 0, "head": 0}]


def test_multiple_conditional_plans_keep_independent_state(context: Any) -> None:
    context = _tiny_transformers_context(context)
    runtime = context.model_runtime
    direction = {
        "values": [1.0] * 16,
        "model_fingerprint": runtime.handle.fingerprint,
        "tokenizer_fingerprint": runtime.tokenizer.fingerprint,
    }
    traces: list[list[dict[str, Any]]] = [[], []]
    plans = []
    for index, comparator in enumerate(("greater_than", "less_than")):
        plans.append(
            {
                "kind": "conditional_direction",
                "schedule": "prompt_only",
                "condition": {"component": "layer.input", "layer": 0},
                "behavior": {"component": "layer.input", "layer": 1},
                "condition_direction": direction,
                "behavior_direction": direction,
                "strength": 1.0,
                "comparator": comparator,
                "threshold": -1.0,
                "_decision_trace": traces[index],
                "_record_id": f"plan-{index}",
                "_return_index": 0,
                "_forward_index": 0,
            }
        )
    input_ids = torch.tensor([[2, 3, 4]], device=runtime.device)
    attention_mask = torch.ones_like(input_ids)
    with interventions._apply_plans(runtime, plans, attention_mask, phase="prompt"):
        with torch.no_grad():
            runtime.forward(input_ids, attention_mask=attention_mask)
    assert [trace[0]["record_id"] for trace in traces] == ["plan-0", "plan-1"]
    assert traces[0][0]["active"] is True
    assert traces[1][0]["active"] is False
