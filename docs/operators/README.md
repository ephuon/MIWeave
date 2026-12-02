# Operator Capability Overview

[English](README.md) | [中文](README_ZH.md)

Choose operators by task; their names can be used directly in YAML `operator`. This index lists capabilities;
follow each link for inputs, parameters, and usage. See [Configure experiments](../usage.md) for configuration order.

Each page first describes input records, actual connectable outputs, and a minimal step, followed by all top-level parameters and nested objects.
Parameter tables explain allowed values and their execution effects. Defaults are declared values; conditional fallbacks, aliases, and mutually exclusive combinations are documented separately.
Layers are usually zero-based; exceptions such as DoLa early-exit depths follow the operator page. Token selectors are also operator-specific.

See [current implementation limitations](current_limitations.md) for inactive parameters, incompatible output connections, and algorithmic deviations.
Relevant pages describe actual behavior; documentation corrections do not fix these implementation issues.

## attribution

- [attribute_select_units](attribution/attribute_select_units.md): attribute masked-target neurons and directly select units exceeding a relative threshold.
- [attribute_units](attribution/attribute_units.md): compute neuron attribution or activation-control scores for masked-target probabilities.
- [causal_tracing.run](attribution/causal_tracing_run.md): corrupt factual subject representations and restore local activations to measure causal effects on factual recall.
- [compute_cett_contributions](attribution/compute_cett_contributions.md): compute neuron-contribution features token by token; region aggregation is not implemented.

## circuits

- [acdc.discover_circuit](circuits/acdc_discover_circuit.md): discover sparse behavior-preserving circuits through causal edge pruning.
- [eap.discover_circuit](circuits/eap_discover_circuit.md): select circuits in the model graph using edge attribution patching scores.

## directions

- [build_contrastive_mean_direction](directions/build_contrastive_mean_direction.md): extract a behavioral direction by averaging activation differences from paired text or pretokenized inputs.
- [build_direction](directions/build_direction.md): build a position-dependent intervention direction from the residual activation difference of two prompts.
- [fit_contrastive_centroid_directions](directions/fit_contrastive_centroid_directions.md): extract layerwise centroids and mean-difference directions from designated regions of two text classes.
- [fit_contrastive_pca_direction](directions/fit_contrastive_pca_direction.md): perform PCA on paired-text activations to extract a contrastive direction.
- [fit_persona_directions](directions/fit_persona_directions.md): compare regional activations of paired persona responses to extract multilayer persona directions.
- [select_contrastive_direction](directions/select_contrastive_direction.md): search directions, layers, and positions, selecting by validation performance and KL constraints.
- [select_direction_layer](directions/select_direction_layer.md): select a direction layer using persona scores and coherence constraints.

## editing

- [apply_weight_updates](editing/apply_weight_updates.md): apply weight deltas to an independent model copy, producing an edited model.
- [memit.compute_updates](editing/memit_compute_updates.md): solve multilayer MEMIT knowledge-editing weight deltas for a batch of facts.
- [rome.compute_update](editing/rome_compute_update.md): solve a single-layer rank-one ROME knowledge-editing weight delta for one fact.

## evaluation

- [analyze_binned_outcomes](evaluation/analyze_binned_outcomes.md): aggregate counts, means, success rates, and standard errors in explicit numeric bins.
- [classify_generations](evaluation/classify_generations.md): classify generated text using a fixed scorer and summarize target-class proportions.
- [compare_direction_geometry](evaluation/compare_direction_geometry.md): compare direction angles, projections, and orthogonal residuals at specified layers.
- [cooccurrence.measure_factual_cooccurrence](evaluation/cooccurrence_measure_factual_cooccurrence.md): count corpus co-occurrences of factual subjects and objects and evaluate model answers.
- [evaluate_generation_quality](evaluation/evaluate_generation_quality.md): compute n-gram entropy and reference word-frequency-vector similarity using whitespace tokenization.
- [evaluate_generations](evaluation/evaluate_generations.md): compare generations with references to compute deterministic answer accuracy.
- [grokking.measure_checkpoint_series](evaluation/grokking_measure_checkpoint_series.md): measure checkpoint performance and Fourier learning progress for modular addition models.
- [h_neurons.measure_identification](evaluation/h_neurons_measure_identification.md): identify fabrication-related neurons using the fixed H-Neurons protocol.
- [project_vocabulary](evaluation/project_vocabulary.md): project hidden representations at specified layers into vocabulary space to inspect intermediate predictions.
- [score_activation_outliers](evaluation/score_activation_outliers.md): find large activations exceeding absolute or relative thresholds.
- [score_activation_replacements](evaluation/score_activation_replacements.md): compute language-model loss with specified activation replacements; run a separate baseline for comparison.
- [score_attention_head_perturbations](evaluation/score_attention_head_perturbations.md): perturb attention activations head by head and measure output-distribution changes.
- [score_attention_outliers](evaluation/score_attention_outliers.md): analyze captured attention probabilities for unusually attended key positions.
- [score_centroid_contrast](evaluation/score_centroid_contrast.md): classify text representations by similarity to two class centroids.
- [score_continuations](evaluation/score_continuations.md): compute per-record conditional scores and success flags for candidate continuations.
- [score_direction_projection](evaluation/score_direction_projection.md): measure direction projections of answer-span means or the entire input's last position.
- [score_model](evaluation/score_model.md): compute autoregressive-model negative log-likelihood and perplexity, optionally with activation interventions.
- [score_targets](evaluation/score_targets.md): compute masked-language-model probabilities for specified target tokens.
- [score_weight_outliers](evaluation/score_weight_outliers.md): find outliers in MLP output-projection weights using specified statistics.

## generation

- [activation_sharpness_decode](generation/activation_sharpness_decode.md): adjust generation or candidate-answer scores using prompt-position activation entropy.
- [dola.decode](generation/dola_decode.md): generate or score candidates by contrasting mature-layer and earlier-layer predictions.
- [generate_text](generation/generate_text.md): generate greedily or with top-k/nucleus sampling, optionally applying scheduled direction interventions.
- [generate_with_bounded_direction](generation/generate_with_bounded_direction.md): apply direction interventions for a bounded number of generation forwards.
- [generate_with_conditional_direction](generation/generate_with_conditional_direction.md): evaluate and latch a condition during the initial prompt forward, then apply a behavioral direction when triggered.
- [generate_with_unit_intervention](generation/generate_with_unit_intervention.md): execute neuron-intervention plans during generation.
- [generate_with_unit_patch](generation/generate_with_unit_patch.md): replace selected target-model units with live guide-model neuron values during generation.
- [style_neurons.steer_decode](generation/style_neurons_steer_decode.md): zero selected style neurons and generate with contrastive decoding.

## intervention

- [ablate_attention_projection_heads](intervention/ablate_attention_projection_heads.md): ablate selected attention-head projection weights in a model copy.
- [define_intervention](intervention/define_intervention.md): combine unit selections or directions with parameters into executable intervention plans.
- [direction_project_out](intervention/direction_project_out.md): construct a plan removing a specified direction from residual activations.
- [orthogonalize_residual_writers](intervention/orthogonalize_residual_writers.md): remove residual-writer weight components along a direction in a model copy.

## observation

- [capture_activations](observation/capture_activations.md): capture model activations at specified components, layers, and token positions.
- [capture_attention_maps](observation/capture_attention_maps.md): capture attention logits or probabilities at specified layers.
- [compute_activation_frequency](observation/compute_activation_frequency.md): compute groupwise frequencies of neurons exceeding an activation threshold.
- [compute_activation_second_moment](observation/compute_activation_second_moment.md): compute uncentered second moments of MLP key activations for knowledge editing.

## probing

- [compute_v_information](probing/compute_v_information.md): compute V-information by comparing conditional-probe and zero-input-control test predictions.
- [select_probe_ranked_candidates](probing/select_probe_ranked_candidates.md): select candidates per group using probe-predicted positive-class probabilities.
- [select_sparse_probe_units](probing/select_sparse_probe_units.md): train an L1 sparse classification probe and select neurons by coefficients.
- [train_probe](probing/train_probe.md): train classification probes on activations, optionally with zero-input controls.

## selection

- [knowledge_neurons.refine](selection/knowledge_neurons_refine.md): aggregate prompts for the same fact and select fact- and relation-shared knowledge neurons.
- [select_activation_change_units](selection/select_activation_change_units.md): compare compatible models' activations and select the most changed neurons.
- [select_lape](selection/select_lape.md): select group-specific neurons using entropy of grouped activation probabilities.
- [select_safety_heads_sahara](selection/select_safety_heads_sahara.md): greedily select safety-related attention heads using cumulative subspace change.
- [select_unit_score_contrast](selection/select_unit_score_contrast.md): compare two unit-score sets to select contrastive neurons.
- [select_units](selection/select_units.md): select neurons from unit scores by threshold or top-k.
- [style_neurons.select_source_only](selection/style_neurons_select_source_only.md): select source-only style neurons using two activation-frequency tables.

## training

- [finetune_with_direction_intervention](training/finetune_with_direction_intervention.md): fine-tune LoRA adapters while applying direction interventions during training forwards.
- [reft.train_intervention](training/reft_train_intervention.md): train LoReFT representation interventions and construct a model for subsequent steps.
