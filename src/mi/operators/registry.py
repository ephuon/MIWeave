from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from mi.operators.params import EmptyParams, StrictParams


@dataclass(frozen=True)
class PortDefinition:
    type_name: str
    required: bool = True
    accepts_many: bool = False
    accepted_types: frozenset[str] = field(default_factory=frozenset)

    def accepts(self, actual: str) -> bool:
        return actual == self.type_name or actual in self.accepted_types


class ModelOperation(StrEnum):
    CAUSAL_LM = "causal_lm"
    MASKED_LM = "masked_lm"
    ACTIVATION_CAPTURE = "activation_capture"
    ACTIVATION_REPLACEMENT = "activation_replacement"
    KV_CACHE_INTERVENTION = "kv_cache_intervention"
    INTERMEDIATE_LOGITS = "intermediate_logits"
    WEIGHT_UPDATE = "weight_update"
    PUBLIC_PARAMETER = "public_parameter"
    TRANSFORMER_LENS_GRAPH = "transformer_lens_graph"
    ATTENTION_CAPTURE = "attention_capture"
    RESIDUAL_INTERVENTION = "residual_intervention"
    RESIDUAL_WRITER_INVENTORY = "residual_writer_inventory"
    OUTPUT_PROJECTION = "output_projection"
    ATTENTION_HEAD_INTERVENTION = "attention_head_intervention"
    CHECKPOINT_RESTORE = "checkpoint_restore"
    REPRESENTATION_TRAINING = "representation_training"


class ParallelStrategy(StrEnum):
    RECORD_MAP = "record_map"
    GATHER_THEN_FINALIZE = "gather_then_finalize"
    ASSOCIATIVE_REDUCE = "associative_reduce"
    RANK0_ONLY = "rank0_only"
    REPLICATED_STATE_CHANGE = "replicated_state_change"
    CUSTOM_SYNCHRONIZED = "custom_synchronized"


@dataclass
class OperatorDefinition:
    name: str
    inputs: dict[str, PortDefinition]
    outputs: dict[str, PortDefinition]
    allowed_params: frozenset[str] = field(default_factory=frozenset)
    required_params: frozenset[str] = field(default_factory=frozenset)
    params_model: type[StrictParams] = EmptyParams
    schema_available: bool = True
    implementation_available: bool = False
    implementation: Any = None
    implementation_version: str = "schema-v1"
    supported_backends: frozenset[str] = field(default_factory=lambda: frozenset({"toy"}))
    required_operations: frozenset[ModelOperation] = field(default_factory=frozenset)
    allows_multiple_models: bool = False
    parallel_strategy: ParallelStrategy | None = None
    parallel_version: str = "parallel-v1"


class OperatorRegistry:
    def __init__(self) -> None:
        self._definitions: dict[str, OperatorDefinition] = {}

    def register(self, definition: OperatorDefinition) -> None:
        if definition.name in self._definitions:
            raise ValueError(f"operator already registered: {definition.name}")
        self._definitions[definition.name] = definition

    def get(self, name: str) -> OperatorDefinition | None:
        return self._definitions.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._definitions))


def build_default_registry() -> OperatorRegistry:
    from mi.operators.attribution.attribute_select_units.spec import (
        build_definition as attribute_select_units_definition,
    )
    from mi.operators.attribution.attribute_units.spec import (
        build_definition as attribute_units_definition,
    )
    from mi.operators.attribution.causal_tracing.spec import (
        build_definition as causal_tracing_run_definition,
    )
    from mi.operators.attribution.compute_cett_contributions.spec import (
        build_definition as compute_cett_contributions_definition,
    )
    from mi.operators.circuits.acdc.spec import (
        build_definition as acdc_discover_circuit_definition,
    )
    from mi.operators.circuits.eap.spec import (
        build_definition as eap_discover_circuit_definition,
    )
    from mi.operators.directions.build_contrastive_mean_direction.spec import (
        build_definition as build_contrastive_mean_direction_definition,
    )
    from mi.operators.directions.build_direction.spec import (
        build_definition as build_direction_definition,
    )
    from mi.operators.directions.fit_contrastive_centroid_directions.spec import (
        build_definition as fit_contrastive_centroid_directions_definition,
    )
    from mi.operators.directions.fit_contrastive_pca_direction.spec import (
        build_definition as fit_contrastive_pca_direction_definition,
    )
    from mi.operators.directions.fit_persona_directions.spec import (
        build_definition as fit_persona_directions_definition,
    )
    from mi.operators.directions.select_contrastive_direction.spec import (
        build_definition as select_contrastive_direction_definition,
    )
    from mi.operators.directions.select_direction_layer.spec import (
        build_definition as select_direction_layer_definition,
    )
    from mi.operators.editing.apply_weight_updates.spec import (
        build_definition as apply_weight_updates_definition,
    )
    from mi.operators.editing.memit.spec import (
        build_definition as memit_compute_updates_definition,
    )
    from mi.operators.editing.rome.spec import (
        build_definition as rome_compute_update_definition,
    )
    from mi.operators.evaluation.analyze_binned_outcomes.spec import (
        build_definition as analyze_binned_outcomes_definition,
    )
    from mi.operators.evaluation.classify_generations.spec import (
        build_definition as classify_generations_definition,
    )
    from mi.operators.evaluation.compare_direction_geometry.spec import (
        build_definition as compare_direction_geometry_definition,
    )
    from mi.operators.evaluation.cooccurrence.spec import (
        build_definition as cooccurrence_definition,
    )
    from mi.operators.evaluation.evaluate_generation_quality.spec import (
        build_definition as evaluate_generation_quality_definition,
    )
    from mi.operators.evaluation.evaluate_generations.spec import (
        build_definition as evaluate_generations_definition,
    )
    from mi.operators.evaluation.grokking.spec import (
        build_definition as grokking_measure_checkpoint_series_definition,
    )
    from mi.operators.evaluation.h_neurons.spec import build_definition as h_neurons_definition
    from mi.operators.evaluation.project_vocabulary.spec import (
        build_definition as project_vocabulary_definition,
    )
    from mi.operators.evaluation.score_activation_outliers.spec import (
        build_definition as score_activation_outliers_definition,
    )
    from mi.operators.evaluation.score_activation_replacements.spec import (
        build_definition as score_activation_replacements_definition,
    )
    from mi.operators.evaluation.score_attention_head_perturbations.spec import (
        build_definition as score_attention_head_perturbations_definition,
    )
    from mi.operators.evaluation.score_attention_outliers.spec import (
        build_definition as score_attention_outliers_definition,
    )
    from mi.operators.evaluation.score_centroid_contrast.spec import (
        build_definition as score_centroid_contrast_definition,
    )
    from mi.operators.evaluation.score_continuations.spec import (
        build_definition as score_continuations_definition,
    )
    from mi.operators.evaluation.score_direction_projection.spec import (
        build_definition as score_direction_projection_definition,
    )
    from mi.operators.evaluation.score_model.spec import (
        build_definition as score_model_definition,
    )
    from mi.operators.evaluation.score_targets.spec import (
        build_definition as score_targets_definition,
    )
    from mi.operators.evaluation.score_weight_outliers.spec import (
        build_definition as score_weight_outliers_definition,
    )
    from mi.operators.generation.activation_sharpness_decode.spec import (
        build_definition as activation_sharpness_decode_definition,
    )
    from mi.operators.generation.dola.spec import (
        build_definition as dola_decode_definition,
    )
    from mi.operators.generation.generate_text.spec import (
        build_definition as generate_text_definition,
    )
    from mi.operators.generation.generate_with_bounded_direction.spec import (
        build_definition as generate_with_bounded_direction_definition,
    )
    from mi.operators.generation.generate_with_conditional_direction.spec import (
        build_definition as generate_with_conditional_direction_definition,
    )
    from mi.operators.generation.generate_with_unit_intervention.spec import (
        build_definition as generate_with_unit_intervention_definition,
    )
    from mi.operators.generation.generate_with_unit_patch.spec import (
        build_definition as generate_with_unit_patch_definition,
    )
    from mi.operators.generation.style_neurons_steer_decode.spec import (
        build_definition as style_neurons_steer_decode_definition,
    )
    from mi.operators.intervention.ablate_attention_projection_heads.spec import (
        build_definition as ablate_attention_projection_heads_definition,
    )
    from mi.operators.intervention.define_intervention.spec import (
        build_definition as define_intervention_definition,
    )
    from mi.operators.intervention.direction_project_out.spec import (
        build_definition as direction_project_out_definition,
    )
    from mi.operators.intervention.orthogonalize_residual_writers.spec import (
        build_definition as orthogonalize_residual_writers_definition,
    )
    from mi.operators.observation.capture_activations.spec import (
        build_definition as capture_activations_definition,
    )
    from mi.operators.observation.capture_attention_maps.spec import (
        build_definition as capture_attention_maps_definition,
    )
    from mi.operators.observation.compute_activation_frequency.spec import (
        build_definition as compute_activation_frequency_definition,
    )
    from mi.operators.observation.compute_activation_second_moment.spec import (
        build_definition as compute_activation_second_moment_definition,
    )
    from mi.operators.probing.compute_v_information.spec import (
        build_definition as compute_v_information_definition,
    )
    from mi.operators.probing.select_probe_ranked_candidates.spec import (
        build_definition as select_probe_ranked_candidates_definition,
    )
    from mi.operators.probing.select_sparse_probe_units.spec import (
        build_definition as select_sparse_probe_units_definition,
    )
    from mi.operators.probing.train_probe.spec import (
        build_definition as train_probe_definition,
    )
    from mi.operators.selection.knowledge_neurons_refine.spec import (
        build_definition as knowledge_neurons_refine_definition,
    )
    from mi.operators.selection.select_activation_change_units.spec import (
        build_definition as select_activation_change_units_definition,
    )
    from mi.operators.selection.select_lape.spec import (
        build_definition as select_lape_definition,
    )
    from mi.operators.selection.select_safety_heads_sahara.spec import (
        build_definition as select_safety_heads_sahara_definition,
    )
    from mi.operators.selection.select_unit_score_contrast.spec import (
        build_definition as select_unit_score_contrast_definition,
    )
    from mi.operators.selection.select_units.spec import (
        build_definition as select_units_definition,
    )
    from mi.operators.selection.style_neurons_select_source_only.spec import (
        build_definition as style_neurons_select_source_only_definition,
    )
    from mi.operators.training.finetune_with_direction_intervention.spec import (
        build_definition as finetune_with_direction_intervention_definition,
    )
    from mi.operators.training.reft.spec import (
        build_definition as reft_train_intervention_definition,
    )

    registry = OperatorRegistry()
    for build_definition in (
        h_neurons_definition,
        cooccurrence_definition,
        grokking_measure_checkpoint_series_definition,
        finetune_with_direction_intervention_definition,
        reft_train_intervention_definition,
        acdc_discover_circuit_definition,
        eap_discover_circuit_definition,
        apply_weight_updates_definition,
        memit_compute_updates_definition,
        rome_compute_update_definition,
        activation_sharpness_decode_definition,
        dola_decode_definition,
        style_neurons_steer_decode_definition,
        score_attention_head_perturbations_definition,
        ablate_attention_projection_heads_definition,
        select_safety_heads_sahara_definition,
        select_contrastive_direction_definition,
        generate_with_bounded_direction_definition,
        generate_with_conditional_direction_definition,
        direction_project_out_definition,
        orthogonalize_residual_writers_definition,
        score_activation_replacements_definition,
        generate_with_unit_patch_definition,
        select_activation_change_units_definition,
        attribute_select_units_definition,
        attribute_units_definition,
        causal_tracing_run_definition,
        knowledge_neurons_refine_definition,
        score_continuations_definition,
        score_model_definition,
        score_targets_definition,
        generate_text_definition,
        generate_with_unit_intervention_definition,
        define_intervention_definition,
        build_contrastive_mean_direction_definition,
        build_direction_definition,
        fit_contrastive_centroid_directions_definition,
        fit_contrastive_pca_direction_definition,
        fit_persona_directions_definition,
        score_centroid_contrast_definition,
        score_direction_projection_definition,
        compute_v_information_definition,
        select_probe_ranked_candidates_definition,
        select_sparse_probe_units_definition,
        train_probe_definition,
        classify_generations_definition,
        score_activation_outliers_definition,
        score_attention_outliers_definition,
        score_weight_outliers_definition,
        select_unit_score_contrast_definition,
        compute_cett_contributions_definition,
        project_vocabulary_definition,
        capture_activations_definition,
        capture_attention_maps_definition,
        compute_activation_frequency_definition,
        compute_activation_second_moment_definition,
        select_direction_layer_definition,
        analyze_binned_outcomes_definition,
        compare_direction_geometry_definition,
        evaluate_generation_quality_definition,
        evaluate_generations_definition,
        select_lape_definition,
        select_units_definition,
        style_neurons_select_source_only_definition,
    ):
        registry.register(build_definition())
    return registry
