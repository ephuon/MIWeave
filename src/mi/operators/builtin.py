from __future__ import annotations

from mi.operators.attribution.attribute_select_units import spec as attribute_select_units_spec
from mi.operators.attribution.attribute_units import spec as attribute_units_spec
from mi.operators.attribution.causal_tracing import spec as causal_tracing_run_spec
from mi.operators.attribution.compute_cett_contributions import (
    spec as compute_cett_contributions_spec,
)
from mi.operators.circuits.acdc import spec as acdc_discover_circuit_spec
from mi.operators.circuits.acdc.toy import acdc_discover_circuit as acdc_discover_circuit
from mi.operators.circuits.eap import spec as eap_discover_circuit_spec
from mi.operators.directions.build_contrastive_mean_direction import (
    spec as build_contrastive_mean_direction_spec,
)
from mi.operators.directions.build_direction import spec as build_direction_spec
from mi.operators.directions.fit_contrastive_centroid_directions import (
    spec as fit_contrastive_centroid_directions_spec,
)
from mi.operators.directions.fit_contrastive_pca_direction import (
    spec as fit_contrastive_pca_direction_spec,
)
from mi.operators.directions.fit_persona_directions import spec as fit_persona_directions_spec
from mi.operators.directions.select_contrastive_direction import (
    spec as select_contrastive_direction_spec,
)
from mi.operators.directions.select_direction_layer import spec as select_direction_layer_spec
from mi.operators.editing.apply_weight_updates import spec as apply_weight_updates_spec
from mi.operators.editing.memit import spec as memit_compute_updates_spec
from mi.operators.editing.rome import spec as rome_compute_update_spec
from mi.operators.evaluation.analyze_binned_outcomes import spec as analyze_binned_outcomes_spec
from mi.operators.evaluation.classify_generations import spec as classify_generations_spec
from mi.operators.evaluation.compare_direction_geometry import (
    spec as compare_direction_geometry_spec,
)
from mi.operators.evaluation.cooccurrence import spec as cooccurrence_spec
from mi.operators.evaluation.evaluate_generation_quality import (
    spec as evaluate_generation_quality_spec,
)
from mi.operators.evaluation.evaluate_generations import spec as evaluate_generations_spec
from mi.operators.evaluation.grokking import spec as measure_checkpoint_series_spec
from mi.operators.evaluation.h_neurons import spec as h_neurons_spec
from mi.operators.evaluation.project_vocabulary import spec as project_vocabulary_spec
from mi.operators.evaluation.score_activation_outliers import spec as score_activation_outliers_spec
from mi.operators.evaluation.score_activation_replacements import (
    spec as score_activation_replacements_spec,
)
from mi.operators.evaluation.score_attention_head_perturbations import (
    spec as score_attention_head_perturbations_spec,
)
from mi.operators.evaluation.score_attention_outliers import spec as score_attention_outliers_spec
from mi.operators.evaluation.score_centroid_contrast import spec as score_centroid_contrast_spec
from mi.operators.evaluation.score_continuations import spec as score_continuations_spec
from mi.operators.evaluation.score_direction_projection import (
    spec as score_direction_projection_spec,
)
from mi.operators.evaluation.score_model import spec as score_model_spec
from mi.operators.evaluation.score_targets import spec as score_targets_spec
from mi.operators.evaluation.score_weight_outliers import spec as score_weight_outliers_spec
from mi.operators.generation.activation_sharpness_decode import (
    spec as activation_sharpness_decode_spec,
)
from mi.operators.generation.dola import spec as dola_decode_spec
from mi.operators.generation.generate_text import spec as generate_text_spec
from mi.operators.generation.generate_with_bounded_direction import (
    spec as generate_with_bounded_direction_spec,
)
from mi.operators.generation.generate_with_conditional_direction import (
    spec as generate_with_conditional_direction_spec,
)
from mi.operators.generation.generate_with_unit_intervention import (
    spec as generate_with_unit_intervention_spec,
)
from mi.operators.generation.generate_with_unit_patch import spec as generate_with_unit_patch_spec
from mi.operators.generation.style_neurons_steer_decode import (
    spec as style_neurons_steer_decode_spec,
)
from mi.operators.intervention.ablate_attention_projection_heads import (
    spec as ablate_attention_projection_heads_spec,
)
from mi.operators.intervention.define_intervention import spec as define_intervention_spec
from mi.operators.intervention.direction_project_out import spec as direction_project_out_spec
from mi.operators.intervention.orthogonalize_residual_writers import (
    spec as orthogonalize_residual_writers_spec,
)
from mi.operators.observation.capture_activations import spec as capture_activations_spec
from mi.operators.observation.capture_attention_maps import spec as capture_attention_maps_spec
from mi.operators.observation.compute_activation_frequency import (
    spec as compute_activation_frequency_spec,
)
from mi.operators.observation.compute_activation_second_moment import (
    spec as compute_activation_second_moment_spec,
)
from mi.operators.probing.compute_v_information import spec as compute_v_information_spec
from mi.operators.probing.select_probe_ranked_candidates import (
    spec as select_probe_ranked_candidates_spec,
)
from mi.operators.probing.select_sparse_probe_units import spec as select_sparse_probe_units_spec
from mi.operators.probing.train_probe import spec as train_probe_spec
from mi.operators.registry import OperatorRegistry
from mi.operators.selection.knowledge_neurons_refine import spec as knowledge_neurons_refine_spec
from mi.operators.selection.select_activation_change_units import (
    spec as select_activation_change_units_spec,
)
from mi.operators.selection.select_lape import spec as select_lape_spec
from mi.operators.selection.select_safety_heads_sahara import (
    spec as select_safety_heads_sahara_spec,
)
from mi.operators.selection.select_unit_score_contrast import (
    spec as select_unit_score_contrast_spec,
)
from mi.operators.selection.select_units import spec as select_units_spec
from mi.operators.selection.style_neurons_select_source_only import (
    spec as style_neurons_select_source_only_spec,
)
from mi.operators.shared.legacy_toy import OperatorFunction as OperatorFunction
from mi.operators.shared.legacy_toy import apply_weight_updates as apply_weight_updates
from mi.operators.shared.legacy_toy import build_direction as build_direction
from mi.operators.shared.legacy_toy import capture_activations as capture_activations
from mi.operators.shared.legacy_toy import (
    compute_activation_second_moment as compute_activation_second_moment,
)
from mi.operators.shared.legacy_toy import compute_v_information as compute_v_information
from mi.operators.shared.legacy_toy import define_intervention as define_intervention
from mi.operators.shared.legacy_toy import (
    evaluate_generation_quality as evaluate_generation_quality,
)
from mi.operators.shared.legacy_toy import evaluate_generations as evaluate_generations
from mi.operators.shared.legacy_toy import generate_text as generate_text
from mi.operators.shared.legacy_toy import rome_compute_update as rome_compute_update
from mi.operators.shared.legacy_toy import score_continuations as score_continuations
from mi.operators.shared.legacy_toy import score_model as score_model
from mi.operators.shared.legacy_toy import train_probe as train_probe
from mi.operators.training.finetune_with_direction_intervention import (
    spec as finetune_with_direction_intervention_spec,
)
from mi.operators.training.reft import spec as reft_train_intervention_spec

IMPLEMENTATIONS: dict[str, OperatorFunction] = {
    "h_neurons.measure_identification": h_neurons_spec.IMPLEMENTATION,
    "cooccurrence.measure_factual_cooccurrence": cooccurrence_spec.IMPLEMENTATION,
    "capture_activations": capture_activations_spec.IMPLEMENTATION,
    "train_probe": train_probe_spec.IMPLEMENTATION,
    "compute_v_information": compute_v_information_spec.IMPLEMENTATION,
    "build_direction": build_direction_spec.IMPLEMENTATION,
    "define_intervention": define_intervention_spec.IMPLEMENTATION,
    "generate_text": generate_text_spec.IMPLEMENTATION,
    "score_model": score_model_spec.IMPLEMENTATION,
    "evaluate_generations": evaluate_generations_spec.IMPLEMENTATION,
    "evaluate_generation_quality": evaluate_generation_quality_spec.IMPLEMENTATION,
    "compute_activation_second_moment": compute_activation_second_moment_spec.IMPLEMENTATION,
    "rome.compute_update": rome_compute_update_spec.IMPLEMENTATION,
    "memit.compute_updates": memit_compute_updates_spec.IMPLEMENTATION,
    "causal_tracing.run": causal_tracing_run_spec.IMPLEMENTATION,
    "dola.decode": dola_decode_spec.IMPLEMENTATION,
    "attribute_units": attribute_units_spec.IMPLEMENTATION,
    "attribute_select_units": attribute_select_units_spec.IMPLEMENTATION,
    "select_units": select_units_spec.IMPLEMENTATION,
    "select_activation_change_units": select_activation_change_units_spec.IMPLEMENTATION,
    "generate_with_unit_patch": generate_with_unit_patch_spec.IMPLEMENTATION,
    "knowledge_neurons.refine": knowledge_neurons_refine_spec.IMPLEMENTATION,
    "score_targets": score_targets_spec.IMPLEMENTATION,
    "compute_activation_frequency": compute_activation_frequency_spec.IMPLEMENTATION,
    "select_lape": select_lape_spec.IMPLEMENTATION,
    "style_neurons.select_source_only": style_neurons_select_source_only_spec.IMPLEMENTATION,
    "style_neurons.steer_decode": style_neurons_steer_decode_spec.IMPLEMENTATION,
    "apply_weight_updates": apply_weight_updates_spec.IMPLEMENTATION,
    "score_continuations": score_continuations_spec.IMPLEMENTATION,
    "acdc.discover_circuit": acdc_discover_circuit_spec.IMPLEMENTATION,
    "score_activation_outliers": score_activation_outliers_spec.IMPLEMENTATION,
    "score_activation_replacements": score_activation_replacements_spec.IMPLEMENTATION,
    "capture_attention_maps": capture_attention_maps_spec.IMPLEMENTATION,
    "select_contrastive_direction": select_contrastive_direction_spec.IMPLEMENTATION,
    "direction_project_out": direction_project_out_spec.IMPLEMENTATION,
    "orthogonalize_residual_writers": orthogonalize_residual_writers_spec.IMPLEMENTATION,
    "classify_generations": classify_generations_spec.IMPLEMENTATION,
    "select_unit_score_contrast": select_unit_score_contrast_spec.IMPLEMENTATION,
    "build_contrastive_mean_direction": build_contrastive_mean_direction_spec.IMPLEMENTATION,
    "project_vocabulary": project_vocabulary_spec.IMPLEMENTATION,
    "eap.discover_circuit": eap_discover_circuit_spec.IMPLEMENTATION,
    "reft.train_intervention": reft_train_intervention_spec.IMPLEMENTATION,
    "fit_contrastive_pca_direction": fit_contrastive_pca_direction_spec.IMPLEMENTATION,
    "generate_with_conditional_direction": generate_with_conditional_direction_spec.IMPLEMENTATION,
    "select_probe_ranked_candidates": select_probe_ranked_candidates_spec.IMPLEMENTATION,
    "grokking.measure_checkpoint_series": measure_checkpoint_series_spec.IMPLEMENTATION,
    "analyze_binned_outcomes": analyze_binned_outcomes_spec.IMPLEMENTATION,
    "compute_cett_contributions": compute_cett_contributions_spec.IMPLEMENTATION,
    "select_sparse_probe_units": select_sparse_probe_units_spec.IMPLEMENTATION,
    "generate_with_unit_intervention": generate_with_unit_intervention_spec.IMPLEMENTATION,
    "fit_persona_directions": fit_persona_directions_spec.IMPLEMENTATION,
    "select_direction_layer": select_direction_layer_spec.IMPLEMENTATION,
    "score_direction_projection": score_direction_projection_spec.IMPLEMENTATION,
    "finetune_with_direction_intervention": (
        finetune_with_direction_intervention_spec.IMPLEMENTATION
    ),
    "fit_contrastive_centroid_directions": fit_contrastive_centroid_directions_spec.IMPLEMENTATION,
    "score_centroid_contrast": score_centroid_contrast_spec.IMPLEMENTATION,
    "compare_direction_geometry": compare_direction_geometry_spec.IMPLEMENTATION,
    "generate_with_bounded_direction": generate_with_bounded_direction_spec.IMPLEMENTATION,
    "score_weight_outliers": score_weight_outliers_spec.IMPLEMENTATION,
    "score_attention_outliers": score_attention_outliers_spec.IMPLEMENTATION,
    "activation_sharpness_decode": activation_sharpness_decode_spec.IMPLEMENTATION,
    "score_attention_head_perturbations": score_attention_head_perturbations_spec.IMPLEMENTATION,
    "select_safety_heads_sahara": select_safety_heads_sahara_spec.IMPLEMENTATION,
    "ablate_attention_projection_heads": ablate_attention_projection_heads_spec.IMPLEMENTATION,
}

# Explicit cache identity: moving an implementation must not change its version.
IMPLEMENTATION_VERSIONS: dict[str, str] = {
    "h_neurons.measure_identification": h_neurons_spec.IMPLEMENTATION_VERSION,
    "cooccurrence.measure_factual_cooccurrence": cooccurrence_spec.IMPLEMENTATION_VERSION,
    "ablate_attention_projection_heads": (
        ablate_attention_projection_heads_spec.IMPLEMENTATION_VERSION
    ),
    "acdc.discover_circuit": acdc_discover_circuit_spec.IMPLEMENTATION_VERSION,
    "activation_sharpness_decode": activation_sharpness_decode_spec.IMPLEMENTATION_VERSION,
    "analyze_binned_outcomes": analyze_binned_outcomes_spec.IMPLEMENTATION_VERSION,
    "apply_weight_updates": apply_weight_updates_spec.IMPLEMENTATION_VERSION,
    "attribute_select_units": attribute_select_units_spec.IMPLEMENTATION_VERSION,
    "attribute_units": attribute_units_spec.IMPLEMENTATION_VERSION,
    "build_contrastive_mean_direction": (
        build_contrastive_mean_direction_spec.IMPLEMENTATION_VERSION
    ),
    "build_direction": build_direction_spec.IMPLEMENTATION_VERSION,
    "capture_activations": capture_activations_spec.IMPLEMENTATION_VERSION,
    "capture_attention_maps": capture_attention_maps_spec.IMPLEMENTATION_VERSION,
    "causal_tracing.run": causal_tracing_run_spec.IMPLEMENTATION_VERSION,
    "classify_generations": classify_generations_spec.IMPLEMENTATION_VERSION,
    "compare_direction_geometry": compare_direction_geometry_spec.IMPLEMENTATION_VERSION,
    "compute_activation_frequency": compute_activation_frequency_spec.IMPLEMENTATION_VERSION,
    "compute_activation_second_moment": (
        compute_activation_second_moment_spec.IMPLEMENTATION_VERSION
    ),
    "compute_cett_contributions": compute_cett_contributions_spec.IMPLEMENTATION_VERSION,
    "compute_v_information": compute_v_information_spec.IMPLEMENTATION_VERSION,
    "define_intervention": define_intervention_spec.IMPLEMENTATION_VERSION,
    "direction_project_out": direction_project_out_spec.IMPLEMENTATION_VERSION,
    "dola.decode": dola_decode_spec.IMPLEMENTATION_VERSION,
    "eap.discover_circuit": eap_discover_circuit_spec.IMPLEMENTATION_VERSION,
    "evaluate_generation_quality": evaluate_generation_quality_spec.IMPLEMENTATION_VERSION,
    "evaluate_generations": evaluate_generations_spec.IMPLEMENTATION_VERSION,
    "finetune_with_direction_intervention": (
        finetune_with_direction_intervention_spec.IMPLEMENTATION_VERSION
    ),
    "fit_contrastive_centroid_directions": (
        fit_contrastive_centroid_directions_spec.IMPLEMENTATION_VERSION
    ),
    "fit_contrastive_pca_direction": fit_contrastive_pca_direction_spec.IMPLEMENTATION_VERSION,
    "fit_persona_directions": fit_persona_directions_spec.IMPLEMENTATION_VERSION,
    "generate_text": generate_text_spec.IMPLEMENTATION_VERSION,
    "generate_with_bounded_direction": generate_with_bounded_direction_spec.IMPLEMENTATION_VERSION,
    "generate_with_conditional_direction": (
        generate_with_conditional_direction_spec.IMPLEMENTATION_VERSION
    ),
    "generate_with_unit_intervention": generate_with_unit_intervention_spec.IMPLEMENTATION_VERSION,
    "generate_with_unit_patch": generate_with_unit_patch_spec.IMPLEMENTATION_VERSION,
    "grokking.measure_checkpoint_series": measure_checkpoint_series_spec.IMPLEMENTATION_VERSION,
    "knowledge_neurons.refine": knowledge_neurons_refine_spec.IMPLEMENTATION_VERSION,
    "memit.compute_updates": memit_compute_updates_spec.IMPLEMENTATION_VERSION,
    "orthogonalize_residual_writers": orthogonalize_residual_writers_spec.IMPLEMENTATION_VERSION,
    "project_vocabulary": project_vocabulary_spec.IMPLEMENTATION_VERSION,
    "reft.train_intervention": reft_train_intervention_spec.IMPLEMENTATION_VERSION,
    "rome.compute_update": rome_compute_update_spec.IMPLEMENTATION_VERSION,
    "score_activation_outliers": score_activation_outliers_spec.IMPLEMENTATION_VERSION,
    "score_activation_replacements": score_activation_replacements_spec.IMPLEMENTATION_VERSION,
    "score_attention_head_perturbations": (
        score_attention_head_perturbations_spec.IMPLEMENTATION_VERSION
    ),
    "score_attention_outliers": score_attention_outliers_spec.IMPLEMENTATION_VERSION,
    "score_centroid_contrast": score_centroid_contrast_spec.IMPLEMENTATION_VERSION,
    "score_continuations": score_continuations_spec.IMPLEMENTATION_VERSION,
    "score_direction_projection": score_direction_projection_spec.IMPLEMENTATION_VERSION,
    "score_model": score_model_spec.IMPLEMENTATION_VERSION,
    "score_targets": score_targets_spec.IMPLEMENTATION_VERSION,
    "score_weight_outliers": score_weight_outliers_spec.IMPLEMENTATION_VERSION,
    "select_activation_change_units": select_activation_change_units_spec.IMPLEMENTATION_VERSION,
    "select_contrastive_direction": select_contrastive_direction_spec.IMPLEMENTATION_VERSION,
    "select_direction_layer": select_direction_layer_spec.IMPLEMENTATION_VERSION,
    "select_lape": select_lape_spec.IMPLEMENTATION_VERSION,
    "select_probe_ranked_candidates": select_probe_ranked_candidates_spec.IMPLEMENTATION_VERSION,
    "select_safety_heads_sahara": select_safety_heads_sahara_spec.IMPLEMENTATION_VERSION,
    "select_sparse_probe_units": select_sparse_probe_units_spec.IMPLEMENTATION_VERSION,
    "select_unit_score_contrast": select_unit_score_contrast_spec.IMPLEMENTATION_VERSION,
    "select_units": select_units_spec.IMPLEMENTATION_VERSION,
    "style_neurons.select_source_only": (
        style_neurons_select_source_only_spec.IMPLEMENTATION_VERSION
    ),
    "style_neurons.steer_decode": style_neurons_steer_decode_spec.IMPLEMENTATION_VERSION,
    "train_probe": train_probe_spec.IMPLEMENTATION_VERSION,
}


def install_builtin_implementations(registry: OperatorRegistry) -> None:
    for name in registry.names():
        definition = registry.get(name)
        assert definition is not None
        implementation = IMPLEMENTATIONS.get(name)
        if implementation is not None:
            definition.implementation = implementation
            definition.implementation_available = True
            definition.implementation_version = IMPLEMENTATION_VERSIONS[name]
