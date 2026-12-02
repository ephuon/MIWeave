from __future__ import annotations

from mi.operators.attribution.attribute_select_units.params import (
    AttributeSelectUnitsParams as AttributeSelectUnitsParams,
)
from mi.operators.attribution.attribute_units.params import (
    AttributeUnitsParams as AttributeUnitsParams,
)
from mi.operators.attribution.causal_tracing.params import (
    CausalTracingNoiseParams as CausalTracingNoiseParams,
)
from mi.operators.attribution.causal_tracing.params import (
    CausalTracingParams as CausalTracingParams,
)
from mi.operators.attribution.compute_cett_contributions.params import (
    ComputeCETTContributionsParams as ComputeCETTContributionsParams,
)
from mi.operators.circuits.acdc.params import ACDCDiscoverCircuitParams as ACDCDiscoverCircuitParams
from mi.operators.circuits.acdc.params import ACDCGraphParams as ACDCGraphParams
from mi.operators.circuits.acdc.params import ACDCParentOrderParams as ACDCParentOrderParams
from mi.operators.circuits.eap.params import EAPDiscoverCircuitParams as EAPDiscoverCircuitParams
from mi.operators.directions.build_contrastive_mean_direction.params import (
    BuildContrastiveMeanDirectionParams as BuildContrastiveMeanDirectionParams,
)
from mi.operators.directions.build_direction.params import (
    BuildDirectionParams as BuildDirectionParams,
)
from mi.operators.directions.fit_contrastive_centroid_directions.params import (
    FitContrastiveCentroidDirectionsParams as FitContrastiveCentroidDirectionsParams,
)
from mi.operators.directions.fit_contrastive_pca_direction.params import (
    FitContrastivePCADirectionParams as FitContrastivePCADirectionParams,
)
from mi.operators.directions.fit_persona_directions.params import (
    FitPersonaDirectionsParams as FitPersonaDirectionsParams,
)
from mi.operators.directions.select_contrastive_direction.params import (
    SelectContrastiveDirectionParams as SelectContrastiveDirectionParams,
)
from mi.operators.directions.select_direction_layer.params import (
    SelectDirectionLayerParams as SelectDirectionLayerParams,
)
from mi.operators.editing._params import OptimizationCompatParams as OptimizationCompatParams
from mi.operators.editing.memit.params import MemitComputeUpdatesParams as MemitComputeUpdatesParams
from mi.operators.editing.rome.params import RomeComputeUpdateParams as RomeComputeUpdateParams
from mi.operators.evaluation.analyze_binned_outcomes.params import (
    AnalyzeBinnedOutcomesParams as AnalyzeBinnedOutcomesParams,
)
from mi.operators.evaluation.classify_generations.params import (
    ClassifyGenerationsParams as ClassifyGenerationsParams,
)
from mi.operators.evaluation.compare_direction_geometry.params import (
    CompareDirectionGeometryParams as CompareDirectionGeometryParams,
)
from mi.operators.evaluation.cooccurrence.params import (
    MeasureFactualCooccurrenceParams as MeasureFactualCooccurrenceParams,
)
from mi.operators.evaluation.evaluate_generation_quality.params import (
    EvaluateGenerationQualityParams as EvaluateGenerationQualityParams,
)
from mi.operators.evaluation.evaluate_generations.params import (
    EvaluateGenerationsParams as EvaluateGenerationsParams,
)
from mi.operators.evaluation.grokking.params import (
    MeasureCheckpointSeriesParams as MeasureCheckpointSeriesParams,
)
from mi.operators.evaluation.h_neurons.params import (
    MeasureHNeuronIdentificationParams as MeasureHNeuronIdentificationParams,
)
from mi.operators.evaluation.project_vocabulary.params import (
    ProjectVocabularyParams as ProjectVocabularyParams,
)
from mi.operators.evaluation.score_activation_outliers.params import (
    ScoreActivationOutliersParams as ScoreActivationOutliersParams,
)
from mi.operators.evaluation.score_activation_replacements.params import (
    ScoreActivationReplacementsParams as ScoreActivationReplacementsParams,
)
from mi.operators.evaluation.score_attention_head_perturbations.params import (
    ScoreAttentionHeadPerturbationsParams as ScoreAttentionHeadPerturbationsParams,
)
from mi.operators.evaluation.score_attention_outliers.params import (
    ScoreAttentionOutliersParams as ScoreAttentionOutliersParams,
)
from mi.operators.evaluation.score_centroid_contrast.params import (
    ScoreCentroidContrastParams as ScoreCentroidContrastParams,
)
from mi.operators.evaluation.score_continuations.params import (
    ScoreContinuationsParams as ScoreContinuationsParams,
)
from mi.operators.evaluation.score_direction_projection.params import (
    ScoreDirectionProjectionParams as ScoreDirectionProjectionParams,
)
from mi.operators.evaluation.score_model.params import ScoreModelParams as ScoreModelParams
from mi.operators.evaluation.score_targets.params import ScoreTargetsParams as ScoreTargetsParams
from mi.operators.evaluation.score_weight_outliers.params import (
    ScoreWeightOutliersParams as ScoreWeightOutliersParams,
)
from mi.operators.generation.activation_sharpness_decode.params import (
    ActivationSharpnessDecodeParams as ActivationSharpnessDecodeParams,
)
from mi.operators.generation.dola.params import DolaDecodeParams as DolaDecodeParams
from mi.operators.generation.dola.params import DolaGenerationParams as DolaGenerationParams
from mi.operators.generation.dola.params import DolaScoringParams as DolaScoringParams
from mi.operators.generation.generate_text.params import GenerateTextParams as GenerateTextParams
from mi.operators.generation.generate_with_bounded_direction.params import (
    GenerateWithBoundedDirectionParams as GenerateWithBoundedDirectionParams,
)
from mi.operators.generation.generate_with_conditional_direction.params import (
    GenerateWithConditionalDirectionParams as GenerateWithConditionalDirectionParams,
)
from mi.operators.generation.generate_with_unit_intervention.params import (
    UnitInterventionGenerationParams as UnitInterventionGenerationParams,
)
from mi.operators.generation.generate_with_unit_patch.params import (
    GenerateWithUnitPatchParams as GenerateWithUnitPatchParams,
)
from mi.operators.generation.style_neurons_steer_decode.params import (
    StyleContrastParams as StyleContrastParams,
)
from mi.operators.generation.style_neurons_steer_decode.params import (
    StyleGenerationParams as StyleGenerationParams,
)
from mi.operators.generation.style_neurons_steer_decode.params import (
    StyleNeuronDecodeParams as StyleNeuronDecodeParams,
)
from mi.operators.intervention.ablate_attention_projection_heads.params import (
    AblateAttentionProjectionHeadsParams as AblateAttentionProjectionHeadsParams,
)
from mi.operators.intervention.define_intervention.params import (
    DefineInterventionParams as DefineInterventionParams,
)
from mi.operators.intervention.direction_project_out.params import (
    DirectionProjectOutParams as DirectionProjectOutParams,
)
from mi.operators.observation.capture_activations.params import (
    CaptureActivationsParams as CaptureActivationsParams,
)
from mi.operators.observation.capture_attention_maps.params import (
    CaptureAttentionMapsParams as CaptureAttentionMapsParams,
)
from mi.operators.observation.compute_activation_frequency.params import (
    ActivationConditionParams as ActivationConditionParams,
)
from mi.operators.observation.compute_activation_frequency.params import (
    ComputeActivationFrequencyParams as ComputeActivationFrequencyParams,
)
from mi.operators.observation.compute_activation_second_moment.params import (
    ComputeActivationSecondMomentParams as ComputeActivationSecondMomentParams,
)
from mi.operators.probing.compute_v_information.params import (
    ComputeVInformationParams as ComputeVInformationParams,
)
from mi.operators.probing.select_probe_ranked_candidates.params import (
    SelectProbeRankedCandidatesParams as SelectProbeRankedCandidatesParams,
)
from mi.operators.probing.select_sparse_probe_units.params import (
    SelectSparseProbeUnitsParams as SelectSparseProbeUnitsParams,
)
from mi.operators.probing.train_probe.params import TrainProbeParams as TrainProbeParams
from mi.operators.selection.knowledge_neurons_refine.params import (
    KnowledgeNeuronsRefineParams as KnowledgeNeuronsRefineParams,
)
from mi.operators.selection.select_activation_change_units.params import (
    SelectActivationChangeUnitsParams as SelectActivationChangeUnitsParams,
)
from mi.operators.selection.select_activation_change_units.params import (
    TopFractionUnitChangeSelectionParams as TopFractionUnitChangeSelectionParams,
)
from mi.operators.selection.select_activation_change_units.params import (
    TopKUnitChangeSelectionParams as TopKUnitChangeSelectionParams,
)
from mi.operators.selection.select_activation_change_units.params import (
    UnitChangeSelectionParams as UnitChangeSelectionParams,
)
from mi.operators.selection.select_lape.params import SelectLapeParams as SelectLapeParams
from mi.operators.selection.select_safety_heads_sahara.params import (
    SelectSafetyHeadsSaharaParams as SelectSafetyHeadsSaharaParams,
)
from mi.operators.selection.select_unit_score_contrast.params import (
    SelectUnitScoreContrastParams as SelectUnitScoreContrastParams,
)
from mi.operators.selection.select_units.params import SelectUnitsParams as SelectUnitsParams
from mi.operators.selection.style_neurons_select_source_only.params import (
    SelectSourceOnlyParams as SelectSourceOnlyParams,
)

# Compatibility exports share the original objects with migrated parameter models.
from mi.operators.shared.params import (  # noqa: F401
    EmptyParams,
    GroupValue,
    LayerList,
    LayerSelection,
    NonNegativeFloat,
    NonNegativeInt,
    OpenUnitFloat,
    PositiveFloat,
    PositiveInt,
    StrictParams,
    UnitFloat,
)
from mi.operators.shared.params import TokenSelectorParams as TokenSelectorParams
from mi.operators.training.finetune_with_direction_intervention.params import (
    DirectionAdapterParams as DirectionAdapterParams,
)
from mi.operators.training.finetune_with_direction_intervention.params import (
    FinetuneWithDirectionInterventionParams as FinetuneWithDirectionInterventionParams,
)
from mi.operators.training.reft.params import ReFTPositionsParams as ReFTPositionsParams
from mi.operators.training.reft.params import (
    ReFTTrainInterventionParams as ReFTTrainInterventionParams,
)

# Compatibility names map to the unique parameter classes owned by operator modules.
PARAM_MODELS: dict[str, type[StrictParams]] = {
    "h_neurons.measure_identification": MeasureHNeuronIdentificationParams,
    "cooccurrence.measure_factual_cooccurrence": MeasureFactualCooccurrenceParams,
    "capture_activations": CaptureActivationsParams,
    "train_probe": TrainProbeParams,
    "compute_v_information": ComputeVInformationParams,
    "generate_text": GenerateTextParams,
    "evaluate_generations": EvaluateGenerationsParams,
    "build_direction": BuildDirectionParams,
    "define_intervention": DefineInterventionParams,
    "score_model": ScoreModelParams,
    "score_continuations": ScoreContinuationsParams,
    "evaluate_generation_quality": EvaluateGenerationQualityParams,
    "compute_activation_second_moment": ComputeActivationSecondMomentParams,
    "rome.compute_update": RomeComputeUpdateParams,
    "memit.compute_updates": MemitComputeUpdatesParams,
    "apply_weight_updates": EmptyParams,
    "attribute_units": AttributeUnitsParams,
    "attribute_select_units": AttributeSelectUnitsParams,
    "select_units": SelectUnitsParams,
    "select_activation_change_units": SelectActivationChangeUnitsParams,
    "generate_with_unit_patch": GenerateWithUnitPatchParams,
    "knowledge_neurons.refine": KnowledgeNeuronsRefineParams,
    "score_targets": ScoreTargetsParams,
    "dola.decode": DolaDecodeParams,
    "acdc.discover_circuit": ACDCDiscoverCircuitParams,
    "causal_tracing.run": CausalTracingParams,
    "compute_activation_frequency": ComputeActivationFrequencyParams,
    "select_lape": SelectLapeParams,
    "style_neurons.select_source_only": SelectSourceOnlyParams,
    "style_neurons.steer_decode": StyleNeuronDecodeParams,
    "score_activation_outliers": ScoreActivationOutliersParams,
    "score_activation_replacements": ScoreActivationReplacementsParams,
    "capture_attention_maps": CaptureAttentionMapsParams,
    "select_contrastive_direction": SelectContrastiveDirectionParams,
    "direction_project_out": DirectionProjectOutParams,
    "orthogonalize_residual_writers": EmptyParams,
    "classify_generations": ClassifyGenerationsParams,
    "select_unit_score_contrast": SelectUnitScoreContrastParams,
    "build_contrastive_mean_direction": BuildContrastiveMeanDirectionParams,
    "project_vocabulary": ProjectVocabularyParams,
    "eap.discover_circuit": EAPDiscoverCircuitParams,
    "reft.train_intervention": ReFTTrainInterventionParams,
    "fit_contrastive_pca_direction": FitContrastivePCADirectionParams,
    "generate_with_conditional_direction": GenerateWithConditionalDirectionParams,
    "select_probe_ranked_candidates": SelectProbeRankedCandidatesParams,
    "grokking.measure_checkpoint_series": MeasureCheckpointSeriesParams,
    "analyze_binned_outcomes": AnalyzeBinnedOutcomesParams,
    "compute_cett_contributions": ComputeCETTContributionsParams,
    "select_sparse_probe_units": SelectSparseProbeUnitsParams,
    "generate_with_unit_intervention": UnitInterventionGenerationParams,
    "fit_persona_directions": FitPersonaDirectionsParams,
    "select_direction_layer": SelectDirectionLayerParams,
    "score_direction_projection": ScoreDirectionProjectionParams,
    "finetune_with_direction_intervention": FinetuneWithDirectionInterventionParams,
    "fit_contrastive_centroid_directions": FitContrastiveCentroidDirectionsParams,
    "score_centroid_contrast": ScoreCentroidContrastParams,
    "compare_direction_geometry": CompareDirectionGeometryParams,
    "generate_with_bounded_direction": GenerateWithBoundedDirectionParams,
    "score_weight_outliers": ScoreWeightOutliersParams,
    "score_attention_outliers": ScoreAttentionOutliersParams,
    "activation_sharpness_decode": ActivationSharpnessDecodeParams,
    "score_attention_head_perturbations": ScoreAttentionHeadPerturbationsParams,
    "select_safety_heads_sahara": SelectSafetyHeadsSaharaParams,
    "ablate_attention_projection_heads": AblateAttentionProjectionHeadsParams,
}
