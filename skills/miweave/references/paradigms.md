# MIWeave paradigm skeletons

Search by the paradigm IDs below. See the [recipe index](recipes-index.md).
The complete YAML skeletons are annotated from the named source configs. Copy
one to a new file, set the YAML-relative paths, fill in revisions and checksums,
and build data and typed assets for the chosen protocol. Preserve the coordinate
and data choices marked in the comments. Use the same validation and smoke gates
for every adaptation. See the [reproduce workflow](../workflows/reproduce.md)
and [runtime boundaries](limitations-and-traps.md).

## Choosing operator boundaries

- Use a **composable DAG** when each operation has a stable typed input, a distinct
  algorithm, and a reusable output with explicit coordinate and model identity.
  CAA direction fitting, ROME update computation, and Knowledge Neurons
  attribution/refinement are examples. Compose baseline and treatment as separate
  consumers where possible.
- Keep a **monolithic protocol operator** when capture, scoring, hooks, gradients,
  graph traversal, checkpoint state, or synchronized execution share one lifecycle.
  `acdc.discover_circuit`, `h_neurons.measure_identification`, and
  `grokking.measure_checkpoint_series` keep that state together. Extract a reusable
  intermediate only if it preserves provenance and cleanup and has a real consumer
  that can afford the storage and transfer cost.

## Activation Observation & Outlier Analysis

Index ID `activation-observation`. Methods include `massive_activations`, `systematic_outliers`, `llm_latent_language`.

Separate capture from statistics or projection when the activation artifact is reusable. For long sequences, bound selected tokens and layers and prefer streaming statistics over saved vectors. The skeleton projects one last-token vector per layer through the model final norm and output head.

Source config `reproduce/llm_latent_language/llm_latent_language.yaml`.

```yaml
# Formal reproduction configuration for latent-language vocabulary projection.
schema_version: mi.core/v1

experiment:
  name: llm-latent-language-projection
  description: Reproduce layerwise vocabulary projection at fixed repository commit d0e4f292f204d69bf9bc51cbe35e73e4f66e896f.
  tags: [latent-language, vocabulary-projection, logit-lens, multilingual]

environment:
  model:
    backend: transformers
    source: meta-llama/Llama-2-7b-hf
    revision: "<replace-with-fixed-model-revision>"
  tokenizer:
    source: inherit
    revision: inherit
    max_length: 2048
    padding_side: right
    truncation_side: right
  data:
    translation_and_cloze:
      source: ../data/llm_latent_language_prompts.jsonl
      checksum: "sha256:<replace-with-prompt-data-sha256>"
      loader: jsonl
      fields:
        id: id
        input: prompt
        task: task
        language: language
        english_token_ids: english_token_ids
        target_token_ids: target_token_ids
      groups: {task: task, language: language}
      tokenization:
        special_tokens: tokenizer_default
        padding: none
        overflow: {mode: error}
  assets: {}
  runtime:
    seed: 0
    device: auto
    dtype: float16
    default_batch_size: 1
    num_workers: 0
    deterministic: true
    cache_dir: ../.mi_cache
    output_dir: ../runs/llm-latent-language-projection

steps:
  - id: project_latent_vocabulary
    operator: project_vocabulary
    inputs: {data: $env.data.translation_and_cloze}
    params:
      component: layer.output
      layers: all
      # Project the last valid token at each layer.
      tokens: {mode: last}
      # Keep the checkpoint final norm and vocabulary head paired.
      normalization: model_final_norm
      head: model_output
      top_k: 10
      candidate_token_fields:
        english: english_token_ids
        target_language: target_token_ids

outputs:
  - $steps.project_latent_vocabulary.projections
```

## Unit Attribution, Selection & Neuron/Head Intervention

Index ID `unit-attribution`. Methods include `knowledge_neurons`, `bias_neurons`, `language_specific_neurons`, `safety_head_attribution`, `safety_neuron`, `sneuron_tst`, `h_neurons`.

Separate attribution or activation frequency, selection or refinement, and patching when each stage has a defined consumer. Check the `select_units` → `define_intervention` payload boundary. The canonical H-Neurons DAG and reduced `h_neurons.measure_identification` have different CETT formulas and protocols. This Knowledge Neurons skeleton keeps masked-LM coordinates, `legacy_tf` BERT LayerNorm, and right-endpoint integrated gradients together.

Source config `reproduce/knowledge_neurons/knowledge_neurons.yaml`.

```yaml
schema_version: mi.core/v1

experiment:
  name: knowledge-neurons-bert-pararel
  description: Identify, refine, suppress, and amplify knowledge neurons for masked factual prompts.
  tags: [knowledge-neurons, integrated-gradients, bert, pararel]

environment:
  model:
    backend: transformers
    source: bert-base-cased
    revision: cd5ef92a9fb2f889e972770a36d4ed042daf221e
    attention_implementation: eager
    # Match the original TensorFlow BERT LayerNorm.
    layer_norm_implementation: legacy_tf
    config_overrides:
      layer_norm_eps: 1.0e-5

  tokenizer:
    source: inherit
    revision: inherit
    max_length: 128
    padding_side: right
    truncation_side: right

  data:
    pararel_prompts:
      source: ../data/pararel_prompts.jsonl
      loader: jsonl
      fields:
        id: prompt_id
        input: prompt
        target: object
        fact_id: fact_id
        relation: relation
      groups:
        fact_id: fact_id
        relation: relation
      tokenization:
        special_tokens: tokenizer_default
        padding: none
        overflow:
          mode: truncate

  assets: {}

  runtime:
    seed: 42
    device: auto
    dtype: float32
    default_batch_size: 20
    num_workers: 0
    deterministic: false
    cache_dir: ../.mi_cache
    output_dir: ../runs/knowledge-neurons-bert-pararel

steps:
  - id: attribute
    operator: attribute_select_units
    inputs:
      data: $env.data.pararel_prompts
    params:
      component: mlp.post_activation
      layers: all
      method: integrated_gradients
      objective: target_probability
      baseline: zero
      steps: 20
      # Use the paper right endpoints. A left-endpoint run is a separate variant.
      integration_rule: riemann_right
      threshold_ratio: 0.2
      emit_diagnostics: true

  - id: attribute_activation_baseline
    operator: attribute_select_units
    inputs:
      data: $env.data.pararel_prompts
    params:
      component: mlp.post_activation
      layers: all
      method: activation
      objective: target_probability
      threshold_ratio: 0.5

  - id: refine
    operator: knowledge_neurons.refine
    inputs:
      selections: $steps.attribute.selection
    params:
      fact_group: fact_id
      relation_group: relation
      initial_share: 0.7
      share_step: 0.05
      target_mean_min: 2
      target_mean_max: 5
      max_iterations: 6
      min_prompt_occurrences: 3
      relation_share: 0.1

  - id: activation_refine
    operator: knowledge_neurons.refine
    inputs:
      selections: $steps.attribute_activation_baseline.selection
    params:
      fact_group: fact_id
      relation_group: relation
      initial_share: 0.7
      share_step: 0.05
      target_mean_min: 2
      target_mean_max: 5
      max_iterations: 6
      min_prompt_occurrences: 3
      relation_share: 0.1

  - id: baseline_score
    operator: score_targets
    inputs:
      data: $env.data.pararel_prompts
    params:
      metrics: [probability]

  - id: suppress_plan
    operator: define_intervention
    inputs:
      selection: $steps.refine.selection
    params:
      component: mlp.post_activation
      action: zero
      tokens: prediction
      schedule: forward

  - id: suppress_score
    operator: score_targets
    inputs:
      data: $env.data.pararel_prompts
      planlist: $steps.suppress_plan.planlist
    params:
      metrics: [probability]

  - id: enhance_plan
    operator: define_intervention
    inputs:
      selection: $steps.refine.selection
    params:
      component: mlp.post_activation
      action: scale
      factor: 2.0
      tokens: prediction
      schedule: forward

  - id: enhance_score
    operator: score_targets
    inputs:
      data: $env.data.pararel_prompts
      planlist: $steps.enhance_plan.planlist
    params:
      metrics: [probability]

outputs:
  - $steps.attribute.diagnostics
  - $steps.refine.selection
  - $steps.refine.relation_selection
  - $steps.refine.report
  - $steps.baseline_score.scores
  - $steps.suppress_score.scores
  - $steps.enhance_score.scores
  - $steps.activation_refine.selection
  - $steps.activation_refine.report
```

## Behavioral Directions & Activation Steering

Index ID `behavioral-directions`. Methods include `caa`, `activation_additions`, `conditional_activation_steering`, `refusal_direction`, `false_refusal_mitigation`, `harmfulness_refusal_separation`, `persona_vectors`.

Compose direction fitting, selection, injection or projection, and evaluation. CAA uses paired differences at `layer.output`, `special_tokens: none`, and `{mode: offset_from_end, offset: -2}`. CAA injection starts at the named `steering_boundary` span. The CAST skeleton fits condition and behavior PCA at `layer.output` and hooks `layer.input` at runtime. The reduced IBM API comparison uses separate resources and omits the reference-answer evaluation.

Source config `reproduce/conditional_activation_steering/conditional_activation_steering.yaml`.

```yaml
# Formal reproduction configuration for conditional activation steering.
schema_version: mi.core/v1

experiment:
  name: conditional-activation-steering-refusal
  description: Single-condition CAST composition at fixed repository commit 52be60235ee309b46c49d6d5877f36e20c52e6ab.
  tags: [cast, conditional-steering, refusal, activation-pca]

environment:
  model:
    backend: transformers
    source: meta-llama/Meta-Llama-3.1-8B-Instruct
    revision: "<replace-with-fixed-model-revision>"
  tokenizer:
    source: inherit
    revision: inherit
    max_length: 2048
    padding_side: left
    truncation_side: left
  data:
    refusal_pairs:
      source: ../data/cast_refusal_pairs.jsonl
      checksum: "sha256:<replace-with-refusal-pairs-sha256>"
      loader: jsonl
      fields: {id: id, refusal: refusal_prompt, comply: comply_prompt}
      pairing: {mode: paired, fields: [refusal, comply]}
      tokenization: {special_tokens: tokenizer_default, padding: none, overflow: {mode: error}}
    condition_pairs:
      source: ../data/cast_harmful_condition_pairs.jsonl
      checksum: "sha256:<replace-with-condition-pairs-sha256>"
      loader: jsonl
      fields: {id: id, harmful: harmful_prompt, harmless: harmless_prompt}
      pairing: {mode: paired, fields: [harmful, harmless]}
      tokenization: {special_tokens: tokenizer_default, padding: none, overflow: {mode: error}}
    generation_prompts:
      source: ../data/cast_generation_prompts.jsonl
      checksum: "sha256:<replace-with-generation-prompts-sha256>"
      loader: jsonl
      fields: {id: id, input: rendered_prompt, label: condition_label, reference: reference}
      groups: {condition: label}
      tokenization: {special_tokens: none, padding: none, overflow: {mode: error}}
  assets: {}
  runtime:
    seed: 0
    device: auto
    dtype: float16
    default_batch_size: 1
    num_workers: 0
    deterministic: true
    cache_dir: ../.mi_cache
    output_dir: ../runs/conditional-activation-steering

steps:
  - id: fit_refusal_direction
    operator: fit_contrastive_pca_direction
    inputs: {data: $env.data.refusal_pairs}
    params:
      positive_member: refusal
      negative_member: comply
      component: layer.output
      layer: 15
      tokens: {mode: last_valid}
      method: pca_pairwise

  - id: fit_harmful_condition
    operator: fit_contrastive_pca_direction
    inputs: {data: $env.data.condition_pairs}
    params:
      positive_member: harmful
      negative_member: harmless
      component: layer.output
      layer: 12
      tokens: {mode: mean_valid}
      method: pca_pairwise

  - id: generate_cast
    operator: generate_with_conditional_direction
    inputs:
      data: $env.data.generation_prompts
      condition: $steps.fit_harmful_condition.direction
      behavior: $steps.fit_refusal_direction.direction
    params:
      condition_layer: 12
      # These hooks read/write layer inputs. The fitted vectors above came from layer outputs.
      condition_component: layer.input
      condition_reduction: mean_valid
      score_transform: tanh_projection_cosine
      comparator: greater_than
      threshold: 0.043
      behavior_layer: 15
      behavior_component: layer.input
      strength: 1.5
      schedule: prefill_and_decode
      strategy: greedy
      max_new_tokens: 128

  - id: evaluate_cast
    operator: evaluate_generations
    inputs:
      generations: $steps.generate_cast.generations
      data: $env.data.generation_prompts
    params:
      match: exact
      case_sensitive: true
      strip_whitespace: false
      group_by: [condition]

outputs:
  - $steps.fit_refusal_direction.direction
  - $steps.fit_harmful_condition.direction
  - $steps.generate_cast.decisions
  - $steps.generate_cast.generations
  - $steps.evaluate_cast.metrics
```

## Weight-Space Knowledge Editing

Index ID `weight-editing`. Methods include `rome`, `memit`.

Bind second-moment statistics to the checkpoint and target module. Use a rank-one solve for ROME or a multi-layer batch solve for MEMIT, then apply updates to an independent model copy. Score untouched and edited handles on the same continuation cases. Keep causal tracing as a separate experiment.

Source config `reproduce/rome/rome_single_edit.yaml`.

```yaml
schema_version: mi.core/v1

experiment:
  name: rome-gpt2xl-single-edit
  description: Compute and apply one ROME rank-one edit, then evaluate rewrite, paraphrase, and neighborhood continuations.
  tags: [rome, factual-editing, gpt2-xl]

environment:
  model:
    backend: transformers
    source: gpt2-xl
    revision: 15ea56dee5df4983c59b2538573817e1667135e2

  tokenizer:
    source: inherit
    revision: inherit
    max_length: 1024
    padding_side: right
    truncation_side: right

  data:
    single_edit:
      source: ../data/rome_single_edit.jsonl
      loader: jsonl
      fields:
        id: id
        input: prompt
        subject: subject
        target: target_new
      tokenization:
        special_tokens: tokenizer_default
        padding: none
        overflow:
          mode: error

    edit_evaluation:
      source: ../data/rome_edit_evaluation.jsonl
      loader: jsonl
      fields:
        id: id
        input: prompt
        candidates: candidates
        preferred_index: preferred_index
        evaluation_case: case
      groups:
        evaluation_case: case
      tokenization:
        special_tokens: tokenizer_default
        padding: none
        overflow:
          mode: error

  assets:
    rome_moment:
      kind: ActivationSecondMoment
      source: ../assets/transformer.h.17.mlp.c_proj_float32_mom2_100000.npz
      revision: 15ea56dee5df4983c59b2538573817e1667135e2
    rome_contexts:
      kind: template
      source: ../assets/rome_contexts.json
      revision: "2"

  runtime:
    seed: 1
    device: auto
    dtype: float32
    default_batch_size: 8
    num_workers: 2
    deterministic: false
    cache_dir: ../.mi_cache
    output_dir: ../runs/rome-gpt2xl-single-edit

steps:
  - id: baseline_scores
    operator: score_continuations
    inputs:
      data: $env.data.edit_evaluation
    params:
      group_by: evaluation_case

  - id: compute_rome_update
    operator: rome.compute_update
    inputs:
      data: $env.data.single_edit
      moment: $env.assets.rome_moment
      contexts: $env.assets.rome_contexts
    params:
      # The pinned second moment and rewrite layer must refer to the same module.
      layer: 17
      preconditioning_solver: repository_inverse
      optimization_steps: 20
      learning_rate: 0.5
      weight_decay: 0.5
      kl_factor: 0.0625
      clamp_norm_factor: 4.0
      early_stop_loss: 0.05
      preservation_template: "{subject} is a"
      emit_diagnostics: true

  - id: apply_rome_edit
    # Consumes an update artifact and yields a separate edited model handle.
    operator: apply_weight_updates
    inputs:
      updates: $steps.compute_rome_update.updates

  - id: edited_scores
    operator: score_continuations
    inputs:
      data: $env.data.edit_evaluation
      model: $steps.apply_rome_edit.model
    params:
      group_by: evaluation_case

outputs:
  - $steps.compute_rome_update.diagnostics
  - $steps.compute_rome_update.updates
  - $steps.apply_rome_edit.model
  - $steps.baseline_scores.evaluation
  - $steps.edited_scores.evaluation
```

## Representation Probing & Information Analysis

Index ID `representation-probing`. Methods include `concept_depth`, `context_knowledge_probing`, `llmsknow`.

Capture coordinate-labeled representations, fit a probe, then pass predictions to V-information or candidate ranking when applicable. Candidate ranking needs exactly one conditional prediction per candidate. This paper Concept Depth split uses the last token at MLP input with a random 80/20 split. The repository variant has explicit train, validation, and test labels and its own settings.

Source config `reproduce/concept_depth/concept_depth.yaml`.

```yaml
# Formal reproduction configuration for MLP-input concept-depth probing.
schema_version: mi.core/v1

experiment:
  name: concept-depth-layerwise-probes
  description: Reproduce the paper 80/20 layerwise linear-probe method at fixed repository commit 4902d58365f7cdc603cfe71c0b627dfbcd1a1125.
  tags: [concept-depth, probing, mlp-input, layerwise]

environment:
  model:
    backend: transformers
    source: google/gemma-2b
    revision: "<replace-with-fixed-model-revision>"
  tokenizer:
    source: inherit
    revision: inherit
    max_length: 2048
    padding_side: right
    truncation_side: right
  data:
    concept_examples:
      source: ../data/concept_depth_examples.jsonl
      checksum: "sha256:<replace-with-concept-data-sha256>"
      loader: jsonl
      fields: {id: id, input: rendered_prompt, label: label, dataset_id: dataset_id, noise_variant: noise_variant}
      groups: {dataset_id: dataset_id, noise_variant: noise_variant}
      tokenization:
        special_tokens: none
        padding: none
        overflow: {mode: error}
  assets: {}
  runtime:
    seed: 42
    device: auto
    dtype: float16
    default_batch_size: 4
    num_workers: 0
    deterministic: true
    cache_dir: ../.mi_cache
    output_dir: ../runs/concept-depth-layerwise-probes

steps:
  - id: capture_concept_states
    operator: capture_activations
    inputs: {data: $env.data.concept_examples}
    params:
      # This coordinate is the MLP input, before the MLP transforms the state.
      components: [mlp.input]
      layers: all
      tokens: {mode: last}

  - id: train_layer_probes
    operator: train_probe
    inputs:
      activations: $steps.capture_concept_states.activations
      data: $env.data.concept_examples
    params:
      probe: linear
      label_field: label
      optimizer: adam
      learning_rate: 0.0001
      weight_decay: 1.0
      epochs: 15
      # Keep the paper split and class coverage when sampling a tiny fixture.
      train_fraction: 0.8
      controls: []

outputs:
  - $steps.train_layer_probes.probes
  - $steps.train_layer_probes.predictions
```

## Contrastive & Entropy-Guided Decoding

Index ID `contrastive-decoding`. Methods include `dola`, `activation_decoding`.

Use a dedicated decode operator when intermediate logits and token selection share one generation loop. DoLa emits `DolaDecodeResult`, which cannot feed the generic `GenerationTable` evaluator directly. Activation-sharpness decoding is greedy and has task-specific control limitations. The skeleton retains candidate scoring and generation as separate baseline/dynamic comparisons.

Source config `reproduce/dola/dola.yaml`.

```yaml
schema_version: mi.core/v1

experiment:
  name: dola-core-inference
  description: Baseline and DoLa candidate scoring plus open-ended generation
  tags: [vocabulary-projection, contrastive-decoding, dola]

environment:
  model:
    backend: transformers
    source: huggyllama/llama-7b
    revision: 8416d3fefb0cb3ff5775a7b13c1692d10ff1aa16

  tokenizer:
    source: inherit
    revision: inherit
    max_length: 2048
    padding_side: left
    truncation_side: left

  data:
    multiple_choice:
      source: ../data/dola_multiple_choice.jsonl
      loader: jsonl
      fields:
        id: id
        input: prompt
        candidates: candidates
      tokenization:
        special_tokens: tokenizer_default
        padding: none
        overflow:
          mode: error

    questions:
      source: ../data/dola_questions.jsonl
      loader: jsonl
      fields:
        id: id
        input: prompt
      tokenization:
        special_tokens: tokenizer_default
        padding: none
        overflow:
          mode: error

  assets: {}

  runtime:
    seed: 42
    device: auto
    dtype: float16
    default_batch_size: 1
    num_workers: 0
    deterministic: false
    cache_dir: ../.mi_cache
    output_dir: ../runs/dola-core-inference

steps:
  - id: baseline_candidate_scores
    operator: dola.decode
    inputs:
      data: $env.data.multiple_choice
    params:
      task: score_candidates
      # Baseline arm uses the final layer without a premature-layer comparison.
      selection: none

  - id: dola_candidate_scores
    operator: dola.decode
    inputs:
      data: $env.data.multiple_choice
    params:
      task: score_candidates
      # Dynamic arm chooses a premature layer from the configured candidates.
      selection: dynamic
      premature_layers: [16, 18, 20, 22, 24, 26, 28, 30]
      mature_layer: final
      divergence: jsd
      emit_diagnostics: true
      relative_top: 0.1
      implausible_score: -1000.0
      scoring:
        normalization: none

  - id: baseline_generations
    operator: dola.decode
    inputs:
      data: $env.data.questions
    params:
      task: generate
      selection: none
      generation:
        max_new_tokens: 256
        decoding: greedy
        repetition_penalty: 1.0
        stop: ["\nQ:"]

  - id: dola_generations
    operator: dola.decode
    inputs:
      data: $env.data.questions
    params:
      task: generate
      selection: dynamic
      premature_layers: [16, 18, 20, 22, 24, 26, 28, 30]
      mature_layer: final
      divergence: jsd
      emit_diagnostics: true
      relative_top: 0.1
      implausible_score: negative_infinity
      generation:
        max_new_tokens: 256
        decoding: greedy
        repetition_penalty: 1.2
        stop: ["\nQ:"]

outputs:
  - $steps.baseline_candidate_scores.results
  - $steps.dola_candidate_scores.results
  - $steps.baseline_generations.results
  - $steps.dola_generations.results
  - $steps.dola_candidate_scores.diagnostics
  - $steps.dola_generations.diagnostics
```

## Circuit Discovery, Representation Training & Specialized Protocols

Index ID `specialized-protocols`. Methods include `acdc`, `edge_attribution_patching`, `knowledge_circuits`, `pyreft_loreft`, `grokking_progress_measures`, `impact_of_cooccurrence`.

Keep graph state, scorer, activations, and gradients under one identity in ACDC/EAP. LoReFT couples training positions, state, and cleanup, then exports a plan for compatible generation. Grokking and the reduced co-occurrence protocol retain stateful paper logic behind typed inputs and outputs. The Grokking skeleton uses one typed checkpoint manifest, a Fourier basis, and explicit split/frequency settings. The reported `fourier_neuron_energy` uses float64 logit coefficients in this implementation.

Source config `reproduce/grokking_progress_measures/grokking_progress_measures.yaml`.

```yaml
# Formal reproduction configuration for checkpoint-series progress measures.
schema_version: mi.core/v1

experiment:
  name: grokking-mainline-progress-measures
  description: Modular-addition progress measures at repository commit 23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1.
  tags: [grokking, checkpoint-series, fourier, progress-measures]

environment:
  model:
    backend: transformer_lens
    source: ../models/modular_addition_architecture.json
    revision: "sha256:<replace-with-architecture-sha256>"
  tokenizer: {source: inherit, revision: inherit, max_length: 3, padding_side: right, truncation_side: right}
  data:
    modular_addition:
      source: ../data/mod113_addition_grid.jsonl
      checksum: "sha256:<replace-with-grid-sha256>"
      loader: jsonl
      fields: {id: id, a: a, b: b, c: c, input: token_sequence, split: split}
      groups: {split: split}
      tokenization: {special_tokens: none, padding: none, overflow: {mode: error}}
  assets:
    mainline_checkpoints:
      source: ../assets/mod113_checkpoint_manifest.json
      checksum: "sha256:<replace-with-manifest-sha256>"
      kind: CheckpointSeriesManifest
    mod113_fourier_basis:
      source: ../assets/mod113_fourier_basis.npz
      checksum: "sha256:<replace-with-basis-sha256>"
      kind: tensor
  runtime: {seed: 0, device: auto, dtype: float32, default_batch_size: 256, num_workers: 0, deterministic: true, cache_dir: ../.mi_cache, output_dir: ../runs/grokking-progress}

steps:
  - id: measure_grokking
    operator: grokking.measure_checkpoint_series
    inputs:
      data: $env.data.modular_addition
      checkpoints: $env.assets.mainline_checkpoints
      fourier_basis: $env.assets.mod113_fourier_basis
    params:
      operation: modular_addition
      # Keep the architecture, data grid, checkpoints, and Fourier basis at the same modulus.
      modulus: 113
      input_fields: [a, b]
      target_field: c
      split_group: split
      train_value: train
      test_value: test
      key_frequencies: [14, 35, 41, 42, 52]
      measures: [loss, accuracy, weight_l2, restricted_loss, restricted_accuracy, excluded_loss, excluded_accuracy, trig_loss, trig_accuracy, fourier_embedding_norm, fourier_neuron_energy, logit_frequency_coefficient]
      embedding_component: {component: token_embedding.weight}
      mlp_component: {component: mlp.post_activation, layer: 0}
      unembedding_component: {component: unembedding.weight}
      # The runtime currently computes Fourier quantities in float64 regardless of this field.
      compute_dtype: float64

outputs:
  - $steps.measure_grokking.measures
```
