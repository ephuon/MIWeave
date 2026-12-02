"""Authoritative, machine-checkable audit classification for every operator.

This is deliberately explicit: a newly registered operator must be reviewed and
added to exactly one class before the contract suite can pass.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

MODEL_NPU_OPERATORS = frozenset(
    {
        "h_neurons.measure_identification",
        "cooccurrence.measure_factual_cooccurrence",
        "ablate_attention_projection_heads",
        "acdc.discover_circuit",
        "activation_sharpness_decode",
        "apply_weight_updates",
        "attribute_select_units",
        "attribute_units",
        "build_contrastive_mean_direction",
        "build_direction",
        "capture_activations",
        "capture_attention_maps",
        "causal_tracing.run",
        "compute_activation_frequency",
        "compute_activation_second_moment",
        "compute_cett_contributions",
        "dola.decode",
        "eap.discover_circuit",
        "finetune_with_direction_intervention",
        "fit_contrastive_centroid_directions",
        "fit_contrastive_pca_direction",
        "fit_persona_directions",
        "generate_text",
        "generate_with_bounded_direction",
        "generate_with_conditional_direction",
        "generate_with_unit_intervention",
        "generate_with_unit_patch",
        "grokking.measure_checkpoint_series",
        "memit.compute_updates",
        "orthogonalize_residual_writers",
        "project_vocabulary",
        "reft.train_intervention",
        "rome.compute_update",
        "score_activation_outliers",
        "score_activation_replacements",
        "score_attention_head_perturbations",
        "score_centroid_contrast",
        "score_continuations",
        "score_direction_projection",
        "score_model",
        "score_targets",
        "score_weight_outliers",
        "select_activation_change_units",
        "select_contrastive_direction",
        "select_safety_heads_sahara",
        "style_neurons.steer_decode",
    }
)

HOST_OPERATORS = frozenset(
    {
        "analyze_binned_outcomes",
        "classify_generations",
        "compare_direction_geometry",
        "compute_v_information",
        "define_intervention",
        "direction_project_out",
        "evaluate_generation_quality",
        "evaluate_generations",
        "knowledge_neurons.refine",
        "score_attention_outliers",
        "select_direction_layer",
        "select_lape",
        "select_probe_ranked_candidates",
        "select_sparse_probe_units",
        "select_unit_score_contrast",
        "select_units",
        "style_neurons.select_source_only",
        "train_probe",
    }
)

# Each value names the tiny, offline scenario responsible for producing real NPU
# evidence. Several operators intentionally share one end-to-end DAG scenario.
NPU_SCENARIOS = {
    "h_neurons.measure_identification": "transformers:h-neurons-fixed-source",
    "cooccurrence.measure_factual_cooccurrence": "transformers:cooccurrence-fixed-source",
    "ablate_attention_projection_heads": "transformers:attention-ablation",
    "acdc.discover_circuit": "transformer_lens:acdc",
    "activation_sharpness_decode": "transformers:activation-sharpness",
    "apply_weight_updates": "golden:rome_transformers",
    "attribute_select_units": "golden:knowledge_neurons-fused",
    "attribute_units": "golden:knowledge_neurons",
    "build_contrastive_mean_direction": "transformers:contrastive-mean",
    "build_direction": "golden:actadd_transformers",
    "capture_activations": "golden:context_transformers",
    "capture_attention_maps": "transformers:attention-maps",
    "causal_tracing.run": "golden:causal_tracing",
    "compute_activation_frequency": "golden:sneuron",
    "compute_activation_second_moment": "golden:rome_transformers",
    "compute_cett_contributions": "transformers:cett",
    "dola.decode": "golden:dola",
    "eap.discover_circuit": "transformer_lens:eap",
    "finetune_with_direction_intervention": "transformers:lora-finetune",
    "fit_contrastive_centroid_directions": "transformers:centroid-fit",
    "fit_contrastive_pca_direction": "transformers:pca-fit",
    "fit_persona_directions": "transformers:persona-fit",
    "generate_text": "golden:actadd_transformers",
    "generate_with_bounded_direction": "transformers:bounded-generation",
    "generate_with_conditional_direction": "transformers:conditional-generation",
    "generate_with_unit_intervention": "transformers:unit-generation",
    "generate_with_unit_patch": "toy:safety-neuron",
    "grokking.measure_checkpoint_series": "transformer_lens:checkpoint-series",
    "memit.compute_updates": "golden:memit",
    "orthogonalize_residual_writers": "transformers:orthogonalize",
    "project_vocabulary": "transformers:vocabulary-projection",
    "reft.train_intervention": "transformers:reft",
    "rome.compute_update": "golden:rome_transformers",
    "score_activation_outliers": "transformers:activation-outliers",
    "score_activation_replacements": "transformers:activation-replacements",
    "score_attention_head_perturbations": "transformers:head-perturbations",
    "score_centroid_contrast": "transformers:centroid-score",
    "score_continuations": "golden:rome_transformers",
    "score_direction_projection": "transformers:direction-projection",
    "score_model": "golden:actadd_transformers",
    "score_targets": "golden:knowledge_neurons",
    "score_weight_outliers": "transformers:weight-outliers",
    "select_activation_change_units": "toy:safety-neuron",
    "select_contrastive_direction": "transformers:contrastive-select",
    "select_safety_heads_sahara": "transformers:sahara",
    "style_neurons.steer_decode": "golden:sneuron",
}


@dataclass(frozen=True)
class OperatorAudit:
    execution_class: str
    parameter_evidence: str
    implementation_evidence: str
    documentation_evidence: str
    positive_evidence: str
    negative_evidence: str
    state_cleanup_evidence: str
    backend_evidence: str
    npu_evidence: str


def _operator_document(name: str) -> str:
    root = Path(__file__).resolve().parents[1]
    matches = list((root / "docs/operators").glob(f"*/{name.replace('.', '_')}.md"))
    if len(matches) != 1:
        raise ValueError(f"missing or ambiguous operator documentation: {name}")
    return matches[0].relative_to(root).as_posix()


AUDIT_MATRIX = {
    name: OperatorAudit(
        execution_class="model_npu" if name in MODEL_NPU_OPERATORS else "host",
        parameter_evidence="tests/contract/test_operator_params.py",
        implementation_evidence="tests/contract/test_operator_params.py",
        documentation_evidence=_operator_document(name),
        positive_evidence=(
            "tests/contract/test_expansion_coverage.py"
            if name in NPU_SCENARIOS
            and name
            not in {
                "apply_weight_updates",
                "attribute_select_units",
                "attribute_units",
                "build_direction",
                "capture_activations",
                "causal_tracing.run",
                "compute_activation_frequency",
                "compute_activation_second_moment",
                "dola.decode",
                "generate_text",
                "generate_with_unit_patch",
                "memit.compute_updates",
                "rome.compute_update",
                "score_continuations",
                "score_model",
                "score_targets",
                "select_activation_change_units",
                "style_neurons.steer_decode",
            }
            else "tests/golden/test_slices.py"
        ),
        negative_evidence="tests/contract/test_operator_audit.py",
        state_cleanup_evidence="tests/contract/test_expansion_coverage.py",
        backend_evidence="tests/integration/test_operator_npu.py",
        npu_evidence=NPU_SCENARIOS.get(name, "host:mixed-runtime-dag"),
    )
    for name in MODEL_NPU_OPERATORS | HOST_OPERATORS
}

# Stage-two batch 1 now exercises the registered implementation at its new location.
_BATCH1_BEHAVIOR_TESTS = {
    "evaluate_generations": "tests/unit/operators/evaluation/test_evaluate_generations.py",
    "evaluate_generation_quality": (
        "tests/unit/operators/evaluation/test_evaluate_generation_quality.py"
    ),
    "analyze_binned_outcomes": (
        "tests/integration/operators/evaluation/test_analyze_binned_outcomes.py"
    ),
    "compare_direction_geometry": (
        "tests/integration/operators/evaluation/test_compare_direction_geometry.py"
    ),
    "select_direction_layer": (
        "tests/integration/operators/directions/test_select_direction_layer.py"
    ),
    "select_units": "tests/unit/operators/selection/test_select_units.py",
    "select_lape": "tests/unit/operators/selection/test_select_lape.py",
    "style_neurons.select_source_only": (
        "tests/unit/operators/selection/test_style_neurons_select_source_only.py"
    ),
}
for _name, _path in _BATCH1_BEHAVIOR_TESTS.items():
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch1.py",
        positive_evidence=_path,
        negative_evidence=_path,
    )


# Stage-two batch 2: implementation, behavior and capture cleanup evidence.
_BATCH2_BEHAVIOR_TESTS = {
    "compute_cett_contributions": (
        "tests/integration/operators/attribution/test_compute_cett_contributions.py"
    ),
    "project_vocabulary": ("tests/integration/operators/evaluation/test_project_vocabulary.py"),
    "capture_activations": ("tests/integration/operators/observation/test_capture_activations.py"),
    "capture_attention_maps": (
        "tests/integration/operators/observation/test_capture_attention_maps.py"
    ),
    "compute_activation_frequency": (
        "tests/integration/operators/observation/test_compute_activation_frequency.py"
    ),
    "compute_activation_second_moment": (
        "tests/integration/operators/observation/test_compute_activation_second_moment.py"
    ),
}
for _name, _path in _BATCH2_BEHAVIOR_TESTS.items():
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch2.py",
        positive_evidence=_path,
        negative_evidence=_path,
        state_cleanup_evidence="tests/integration/operators/test_capture_lifecycle.py",
    )


# Stage-two batch 3: scoring and classification at their new locations.
_BATCH3_BEHAVIOR_TESTS = {
    "classify_generations": ("tests/integration/operators/evaluation/test_classify_generations.py"),
    "score_activation_outliers": (
        "tests/integration/operators/evaluation/test_score_activation_outliers.py"
    ),
    "score_attention_outliers": (
        "tests/integration/operators/evaluation/test_score_attention_outliers.py"
    ),
    "score_weight_outliers": (
        "tests/integration/operators/evaluation/test_score_weight_outliers.py"
    ),
    "select_unit_score_contrast": (
        "tests/integration/operators/selection/test_select_unit_score_contrast.py"
    ),
}
for _name, _path in _BATCH3_BEHAVIOR_TESTS.items():
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch3.py",
        positive_evidence=_path,
        negative_evidence=_path,
        state_cleanup_evidence=(
            "tests/integration/operators/evaluation/test_outlier_state.py"
            if _name in {"score_activation_outliers", "score_weight_outliers"}
            else _path
        ),
    )


# Stage-two batch 4: probing implementation and behavior evidence.
_BATCH4_BEHAVIOR_TESTS = {
    "compute_v_information": "tests/unit/operators/probing/test_compute_v_information.py",
    "select_probe_ranked_candidates": (
        "tests/integration/operators/probing/test_select_probe_ranked_candidates.py"
    ),
    "select_sparse_probe_units": (
        "tests/integration/operators/probing/test_select_sparse_probe_units.py"
    ),
    "train_probe": "tests/unit/operators/probing/test_train_probe.py",
}
for _name, _path in _BATCH4_BEHAVIOR_TESTS.items():
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch4.py",
        positive_evidence=_path,
        negative_evidence=_path,
        state_cleanup_evidence=(
            "tests/integration/operators/probing/test_probe_state.py"
            if _name == "train_probe"
            else _path
        ),
    )


# Stage-two batch 5: direction construction and scoring evidence.
_BATCH5_BEHAVIOR_TESTS = {
    "build_contrastive_mean_direction": (
        "tests/integration/operators/directions/test_build_contrastive_mean_direction.py"
    ),
    "build_direction": ("tests/integration/operators/directions/test_direction_state.py"),
    "fit_contrastive_centroid_directions": (
        "tests/integration/operators/directions/test_fit_contrastive_centroid_directions.py"
    ),
    "fit_contrastive_pca_direction": (
        "tests/integration/operators/directions/test_fit_contrastive_pca_direction.py"
    ),
    "fit_persona_directions": (
        "tests/integration/operators/directions/test_fit_persona_directions.py"
    ),
    "score_centroid_contrast": ("tests/integration/test_expansion_observation.py"),
    "score_direction_projection": (
        "tests/integration/operators/evaluation/test_score_direction_projection.py"
    ),
}
for _name, _path in _BATCH5_BEHAVIOR_TESTS.items():
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch5.py",
        positive_evidence=_path,
        negative_evidence=_path,
        state_cleanup_evidence="tests/integration/operators/directions/test_direction_state.py",
    )


# Stage-two batch 6: intervention, generation and scoring evidence.
_BATCH6_BEHAVIOR_TESTS = {
    "score_continuations": ("tests/integration/operators/evaluation/test_score_continuations.py"),
    "score_model": ("tests/integration/operators/evaluation/test_score_model.py"),
    "score_targets": ("tests/integration/operators/evaluation/test_score_targets.py"),
    "generate_text": ("tests/integration/operators/generation/test_generate_text.py"),
    "generate_with_unit_intervention": (
        "tests/integration/operators/generation/test_generate_with_unit_intervention.py"
    ),
    "define_intervention": ("tests/integration/operators/intervention/test_define_intervention.py"),
}
for _name, _path in _BATCH6_BEHAVIOR_TESTS.items():
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch6.py",
        positive_evidence=_path,
        negative_evidence=(
            _path
            if _name
            in {"define_intervention", "score_continuations", "generate_with_unit_intervention"}
            else "tests/integration/operators/test_generation_scoring_state.py"
        ),
        state_cleanup_evidence=(
            _path
            if _name == "define_intervention"
            else "tests/integration/operators/test_generation_scoring_state.py"
        ),
    )


# Stage-two batch 7: attribution and causal localization evidence.
_BATCH7_BEHAVIOR_TESTS = {
    "attribute_units": "tests/integration/operators/attribution/test_attribute_units.py",
    "attribute_select_units": (
        "tests/integration/operators/attribution/test_attribute_select_units.py"
    ),
    "causal_tracing.run": "tests/integration/operators/attribution/test_causal_tracing.py",
    "knowledge_neurons.refine": ("tests/unit/operators/selection/test_knowledge_neurons_refine.py"),
}
for _name, _path in _BATCH7_BEHAVIOR_TESTS.items():
    _cleanup = (
        "tests/integration/operators/attribution/test_attribution_state.py"
        if _name in {"attribute_units", "attribute_select_units"}
        else _path
    )
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch7.py",
        positive_evidence=_path,
        negative_evidence=_cleanup,
        state_cleanup_evidence=_cleanup,
    )


# Stage-two batch 8: cross-model activation and replacement evidence.
for _name, _path in {
    "select_activation_change_units": (
        "tests/integration/operators/selection/test_select_activation_change_units.py"
    ),
    "generate_with_unit_patch": (
        "tests/integration/operators/generation/test_generate_with_unit_patch.py"
    ),
    "score_activation_replacements": (
        "tests/integration/operators/evaluation/test_score_activation_replacements.py"
    ),
}.items():
    _cleanup = (
        _path
        if _name == "score_activation_replacements"
        else "tests/integration/operators/test_cross_model_state.py"
    )
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch8.py",
        positive_evidence=_path,
        negative_evidence=_cleanup,
        state_cleanup_evidence=_cleanup,
    )


# Stage-two batch 9: causal direction selection and intervention evidence.
for _name, _path in {
    "select_contrastive_direction": (
        "tests/integration/operators/directions/test_select_contrastive_direction.py"
    ),
    "direction_project_out": (
        "tests/integration/operators/intervention/test_direction_project_out.py"
    ),
    "orthogonalize_residual_writers": (
        "tests/integration/operators/intervention/test_orthogonalize_residual_writers.py"
    ),
    "generate_with_conditional_direction": (
        "tests/integration/operators/generation/test_generate_with_conditional_direction.py"
    ),
    "generate_with_bounded_direction": (
        "tests/integration/operators/generation/test_generate_with_bounded_direction.py"
    ),
}.items():
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch9.py",
        positive_evidence=_path,
        negative_evidence=_path,
        state_cleanup_evidence=(
            "tests/integration/operators/generation/test_direction_generation_state.py"
            if _name.startswith("generate_with_")
            else _path
        ),
    )


# Stage two batch 10: migrated head interventions and their original test coverage.
for _name, _path in {
    "score_attention_head_perturbations": (
        "tests/integration/operators/evaluation/test_score_attention_head_perturbations.py"
    ),
    "ablate_attention_projection_heads": (
        "tests/integration/operators/intervention/test_ablate_attention_projection_heads.py"
    ),
    "select_safety_heads_sahara": (
        "tests/integration/operators/selection/test_select_safety_heads_sahara.py"
    ),
}.items():
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch10.py",
        positive_evidence=_path,
        negative_evidence=_path,
        state_cleanup_evidence="tests/integration/operators/test_attention_head_state.py",
    )


# Stage two batch 11: contrastive decoding and numerical regression coverage.
for _name in ("dola.decode", "style_neurons.steer_decode", "activation_sharpness_decode"):
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch11.py",
        positive_evidence="tests/integration/operators/generation/test_contrastive_decode_state.py",
        negative_evidence="tests/integration/operators/generation/test_contrastive_decode_state.py",
        state_cleanup_evidence="tests/integration/operators/generation/test_contrastive_decode_state.py",
    )


# Stage two batch 12: migrated editing implementations and state cleanup.
for _name in ("apply_weight_updates", "rome.compute_update", "memit.compute_updates"):
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch12.py",
        negative_evidence="tests/integration/operators/editing/test_editing_state.py",
        state_cleanup_evidence="tests/integration/operators/editing/test_editing_state.py",
    )


# Stage two batch 13: circuit discovery and TransformerLens state restoration.
for _name in ("acdc.discover_circuit", "eap.discover_circuit"):
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch13.py",
        positive_evidence="tests/integration/operators/circuits/test_circuit_state.py",
        negative_evidence="tests/integration/operators/circuits/test_circuit_state.py",
        state_cleanup_evidence="tests/integration/operators/circuits/test_circuit_state.py",
    )


# Stage two batch 14: isolated training and base-model state restoration.
for _name in ("reft.train_intervention", "finetune_with_direction_intervention"):
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/contract/test_stage2_batch14.py",
        positive_evidence="tests/integration/operators/training/test_training_state.py",
        negative_evidence="tests/integration/operators/training/test_training_state.py",
        state_cleanup_evidence="tests/integration/operators/training/test_training_state.py",
    )


# Stage two batch 15: checkpoint restoration and Fourier numerical checks.
AUDIT_MATRIX["grokking.measure_checkpoint_series"] = replace(
    AUDIT_MATRIX["grokking.measure_checkpoint_series"],
    implementation_evidence="tests/contract/test_stage2_batch15.py",
    positive_evidence="tests/integration/operators/evaluation/test_checkpoint_state.py",
    negative_evidence="tests/integration/operators/evaluation/test_checkpoint_state.py",
    state_cleanup_evidence="tests/integration/operators/evaluation/test_checkpoint_state.py",
)

for _name in ("h_neurons.measure_identification", "cooccurrence.measure_factual_cooccurrence"):
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        implementation_evidence="tests/integration/test_fixed_source_l3.py",
        positive_evidence="tests/integration/test_fixed_source_l3.py",
        negative_evidence="tests/integration/test_fixed_source_l3.py",
        state_cleanup_evidence="tests/integration/test_fixed_source_l3.py",
    )

# ADR-0044 protects canonical CAA and LLMsKnow data domains through complete DAGs.
for _name in ("generate_text", "score_model", "train_probe", "select_probe_ranked_candidates"):
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        positive_evidence="tests/integration/test_l3_data_contract_repairs.py",
        negative_evidence="tests/integration/test_l3_data_contract_repairs.py",
    )

# ADR-0045 preserves source precision from attention capture through offline scoring.
for _name in ("capture_attention_maps", "score_attention_outliers"):
    AUDIT_MATRIX[_name] = replace(
        AUDIT_MATRIX[_name],
        positive_evidence="tests/integration/test_attention_precision_repairs.py",
        negative_evidence="tests/unit/operators/evaluation/test_attention_probability_precision.py",
        state_cleanup_evidence=(
            "tests/integration/operators/test_capture_lifecycle.py"
            if _name == "capture_attention_maps"
            else "tests/integration/test_attention_precision_repairs.py"
        ),
    )
