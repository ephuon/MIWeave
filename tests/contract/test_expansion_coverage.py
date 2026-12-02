from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from mi.operators.registry import build_default_registry
from tests.expansion_helpers import (
    EXPANSION_OPERATORS,
    STATEFUL_EXPANSION_OPERATORS,
    TRANSFORMER_LENS_BACKEND_EXECUTED_OPERATORS,
    TRANSFORMERS_BACKEND_EXECUTED_OPERATORS,
)
from tests.helpers.documentation import LANGUAGES, document_path, heading
from tests.helpers.expansion_coverage import expansion_test_functions
from tests.operator_audit_matrix import AUDIT_MATRIX

ROOT = Path(__file__).resolve().parents[2]

ALIASES = {
    "ablate_attention_projection_heads": (
        r"attention_projection_ablation|transformers_projection_ablation"
    ),
    "activation_sharpness_decode": r"activation_sharpness",
    "analyze_binned_outcomes": r"analyze_binned_outcomes",
    "build_contrastive_mean_direction": r"build_contrastive_mean_direction",
    "capture_attention_maps": r"capture_attention_maps",
    "classify_generations": r"classify_generations",
    "compare_direction_geometry": r"compare_direction_geometry",
    "compute_cett_contributions": r"compute_cett_contributions",
    "direction_project_out": r"direction_project_out",
    "eap.discover_circuit": r"test_eap_",
    "finetune_with_direction_intervention": r"direction_finetune",
    "fit_contrastive_centroid_directions": r"centroid_fit|centroid_direction_orientation",
    "fit_contrastive_pca_direction": r"fit_contrastive_pca_direction",
    "fit_persona_directions": r"fit_persona_directions",
    "generate_with_bounded_direction": r"bounded_direction",
    "generate_with_conditional_direction": r"conditional_direction",
    "generate_with_unit_intervention": r"generate_with_unit_intervention",
    "grokking.measure_checkpoint_series": r"checkpoint_series",
    "orthogonalize_residual_writers": r"orthogonalize_",
    "project_vocabulary": r"project_vocabulary",
    "reft.train_intervention": r"test_reft_",
    "score_activation_outliers": r"score_activation_outliers",
    "score_activation_replacements": r"score_activation_replacements",
    "score_attention_head_perturbations": (
        r"attention_head_(?:all|forward|rejects|failure)|"
        r"transformers_(?:gpt2_all_heads|llama_gqa)"
    ),
    "score_attention_outliers": r"score_attention_outliers",
    "score_centroid_contrast": r"centroid_(?:fit_and_score|score_)",
    "score_direction_projection": r"score_direction_projection",
    "score_weight_outliers": r"score_weight_outliers",
    "select_contrastive_direction": r"select_contrastive_direction",
    "select_direction_layer": r"select_direction_layer",
    "select_probe_ranked_candidates": r"select_probe_ranked_candidates",
    "select_safety_heads_sahara": r"sahara_",
    "select_sparse_probe_units": r"select_sparse_probe_units",
    "select_unit_score_contrast": r"select_unit_score_contrast",
}

NEGATIVE_WORDS = re.compile(
    r"reject|failure|bad_|errors_on|invalid|mismatch|missing|zero_direction|wrong_"
)

CLEANUP_TESTS = {
    "ablate_attention_projection_heads": (
        "test_attention_projection_ablation_edits_only_derived_copy",
        "test_attention_projection_ablation_failure_keeps_base_atomic",
    ),
    "eap.discover_circuit": (
        "test_eap_uses_corrupted_minus_clean_and_one_dataset_reduction",
        "test_eap_failure_restores_mode_hooks_and_gradients",
    ),
    "finetune_with_direction_intervention": (
        "test_direction_finetune_trains_lora_and_bundle_reloads",
        "test_direction_finetune_failure_keeps_base_atomic",
    ),
    "generate_with_bounded_direction": (
        "test_bounded_direction_applies_exact_forward_budget",
        "test_bounded_direction_decode_failure_restores_model",
    ),
    "generate_with_conditional_direction": (
        "test_conditional_direction_records_dynamic_prefill_and_decode_latch",
        "test_conditional_direction_failure_cleans_dynamic_latch_and_model",
    ),
    "generate_with_unit_intervention": (
        "test_generate_with_unit_intervention_success_restores_model_state",
        "test_generate_with_unit_intervention_decode_failure_removes_state",
    ),
    "grokking.measure_checkpoint_series": (
        "test_checkpoint_series_loads_real_states_and_restores_base",
        "test_checkpoint_series_bad_state_shape_restores_atomically",
    ),
    "orthogonalize_residual_writers": (
        "test_orthogonalize_uses_adapter_writer_inventory_and_preserves_base",
        "test_orthogonalize_inventory_failure_keeps_base_atomic",
    ),
    "reft.train_intervention": (
        "test_reft_reports_finite_loss_and_frozen_base",
        "test_reft_failure_does_not_mutate_base",
    ),
    "score_activation_replacements": (
        "test_score_activation_replacements_scores_and_cleans_up",
        "test_score_activation_replacements_failure_removes_hooks",
    ),
    "score_attention_head_perturbations": (
        "test_attention_head_all_enumerates_adapter_inventory",
        "test_attention_head_failure_cleans_hook",
    ),
    "select_safety_heads_sahara": (
        "test_sahara_selects_by_cumulative_principal_angle",
        "test_sahara_candidate_failure_removes_all_hooks",
    ),
}


def _scenario_count(function: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    count = 1
    for decorator in function.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue
        name = decorator.func.attr if isinstance(decorator.func, ast.Attribute) else ""
        if name != "parametrize" or len(decorator.args) < 2:
            continue
        values = decorator.args[1]
        if isinstance(values, ast.List | ast.Tuple):
            count *= len(values.elts)
    return count


def _tests() -> dict[str, int]:
    return {name: _scenario_count(node) for name, node in expansion_test_functions().items()}


def test_every_expansion_operator_has_two_positive_and_two_negative_scenarios() -> None:
    assert set(ALIASES) == EXPANSION_OPERATORS
    tests = _tests()
    failures = []
    for operator, pattern in ALIASES.items():
        matched = {name: count for name, count in tests.items() if re.search(pattern, name)}
        positive = sum(count for name, count in matched.items() if not NEGATIVE_WORDS.search(name))
        negative = sum(count for name, count in matched.items() if NEGATIVE_WORDS.search(name))
        if positive < 2 or negative < 2:
            failures.append(
                f"{operator}: positive={positive}, negative={negative}, tests={sorted(matched)}"
            )
    assert not failures, "\n".join(failures)


def test_every_stateful_expansion_operator_has_success_and_failure_cleanup_tests() -> None:
    assert set(CLEANUP_TESTS) == STATEFUL_EXPANSION_OPERATORS
    tests = _tests()
    missing = {
        operator: [name for name in names if name not in tests]
        for operator, names in CLEANUP_TESTS.items()
        if any(name not in tests for name in names)
    }
    assert not missing


def test_eap_backend_contract_is_toy_and_transformer_lens_only() -> None:
    definition = build_default_registry().get("eap.discover_circuit")
    assert definition is not None
    assert definition.supported_backends == frozenset({"toy", "transformer_lens"})


def test_tiny_backend_execution_matrix_matches_every_model_dependent_declaration() -> None:
    registry = build_default_registry()
    declared_transformers = {
        operator
        for operator in EXPANSION_OPERATORS
        if (definition := registry.get(operator)) is not None
        and "model" in definition.inputs
        and "transformers" in definition.supported_backends
    }
    declared_transformer_lens = {
        operator
        for operator in EXPANSION_OPERATORS
        if (definition := registry.get(operator)) is not None
        and "model" in definition.inputs
        and "transformer_lens" in definition.supported_backends
    }
    assert declared_transformers == TRANSFORMERS_BACKEND_EXECUTED_OPERATORS
    assert declared_transformer_lens == TRANSFORMER_LENS_BACKEND_EXECUTED_OPERATORS


@pytest.mark.parametrize("operator", sorted(EXPANSION_OPERATORS))
@pytest.mark.parametrize("language", LANGUAGES)
def test_expansion_operator_public_document_has_complete_contract(
    operator: str, language: str,
) -> None:
    path = document_path(AUDIT_MATRIX[operator].documentation_evidence, language)
    document = path.read_text(encoding="utf-8")
    sections = [
        ("## Minimal Usage", "## 最小用法"),
        ("## Inputs and Outputs", "## 输入与输出"),
        ("## Model Effects", "## 模型影响"),
        ("## Common Parameters", "## 常用参数"),
        ("## Advanced Usage (Usually Not Needed)", "## 高级用法（一般情况不需要）"),
        ("### Execution Rules and Combination Constraints", "### 执行规则与组合约束"),
        ("### Source Locations", "### 源码位置"),
    ]
    for english, chinese in sections:
        title = heading(language, english, chinese)
        assert title in document
        level = len(title) - len(title.lstrip("#"))
        content = re.split(rf"\n#{{1,{level}}} ", document.split(title, 1)[1], maxsplit=1)[0]
        assert content.strip(), f"empty contract section: {title}"
    assert f"`{operator}`" in document
    assert "<!-- operator-example -->\n```yaml" in document
