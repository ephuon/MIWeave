# Current Operator Implementation Limitations

[English](current_limitations.md) | [中文](current_limitations_ZH.md)

These limitations were confirmed against parameter models, registration declarations, and execution code. Operator pages describe actual behavior; this documentation review did not change execution code. The issues remain present.

Parameter validation confirms declared types/ranges. Static reference checks confirm declared port-type compatibility. Runtime parameter use and payload-layout support must also satisfy each operator's rules.

## Limitations Affecting Operator Connections

| Connection or operation | Current behavior | How to handle it |
|---|---|---|
| [select_units](selection/select_units.md) / [attribute_select_units](attribution/attribute_select_units.md) → [define_intervention](intervention/define_intervention.md) | Upstream emits `records:[{record_id,group_values,layers}]`; downstream correctly parses only top-level `layers` or `groups`, mistakes metadata such as `component` for layer indices, and fails when consuming the plan. | Direct connection is currently unsupported. First define per-record intervention or an explicit aggregation rule, then implement conversion/consumption; changing `per:global` does not help. |
| [select_unit_score_contrast](selection/select_unit_score_contrast.md) → define_intervention | Outputs per-record `RecordNeuronSelection`, also incompatible with the downstream global layout; check declared types as well. | There is no general-purpose conversion operator. [knowledge_neurons.refine](selection/knowledge_neurons_refine.md) implements specific fact/relation coverage, not arbitrary-task conversion. |
| Multi-group planlist → [generate_text](generation/generate_text.md) / [score_model](evaluation/score_model.md) / unit-generation wrappers | The shared executor extracts every `items.plan` and applies them together, without separate automatic runs by `group_value`. | Use separate steps and single-group plans for grouped experiments. Exception: [score_targets](evaluation/score_targets.md) specifically matches one plan by each record's group values. |
| Model ordering in [generate_with_unit_patch](generation/generate_with_unit_patch.md) | Selection-time `model` must be patch-time `guide_model`; selection-time `reference_model` must be patch-time target `model`. Selection-content fingerprints are also checked. | Connect [select_activation_change_units](selection/select_activation_change_units.md) accordingly; ordinary records selections are not substitutes. |
| [train_probe](probing/train_probe.md) → [select_probe_ranked_candidates](probing/select_probe_ranked_candidates.md) | The former may emit rows for several coordinates and both variants; the latter requires exactly one prediction per candidate. | Choose one coordinate and conditional predictions first; the latter does not automatically aggregate multiple probes. |
| [dola.decode](generation/dola_decode.md) → general generation evaluation | DoLa emits `DolaDecodeResult`; general evaluation requires `GenerationTable`. | The presence of `generated_text` in a result does not make direct references valid; no general type-conversion step exists. |
| Direction-addition position selection and decode | prompt/forward accepts all_valid and named-span selectors, not last/integers. Decode resolves position [0]: the current token with caching, but the first token during uncached full-sequence recomputation. Sequence directions use alignment and ignore resolved tokens. | See [define_intervention](intervention/define_intervention.md). Use a one-token named span for single positions and prompt_only for multi-token sequence directions; cached and uncached decode interventions need not be equivalent. |

## Declared Parameters Without Behavioral Control

Unused means the execution path does not read the field, not that a feature exists or can be enabled with another value. Consult operator pages for ranges, effective fallbacks, and exclusions.

| Operator | Parameters and actual scope |
|---|---|
| [attribute_units](attribution/attribute_units.md) | `token_selector` does not change the unique mask attribution position; `emit_diagnostics` produces no diagnostics. |
| [attribute_select_units](attribution/attribute_select_units.md) | `token_selector` does not change positions; `emit_diagnostics` does work. |
| [compute_activation_frequency](observation/compute_activation_frequency.md) | `token_selector` is unused; statistics cover all valid positions, subject to token budgets. |
| [capture_activations](observation/capture_activations.md) | Selector `scope` does not switch input/generation phases. |
| [compute_cett_contributions](attribution/compute_cett_contributions.md) | `regions` is only echoed; `aggregation` performs no regional aggregation. |
| [select_units](selection/select_units.md) | `per` and `threshold_mode` are unused; selection is per record, with rules controlled by specific threshold parameters. |
| [select_safety_heads_sahara](selection/select_safety_heads_sahara.md) | `representation/comparison/score` does not switch algorithms; only `subspace_rank`=1 works. |
| [select_sparse_probe_units](probing/select_sparse_probe_units.md) | `validation_values/test_values` participates in neither validation-based parameter selection nor prediction filtering. |
| [train_probe](probing/train_probe.md) | Explicit validation/test values are pooled for evaluation without independent validation selection; torch and sklearn training parameters are not interchangeable. |
| [score_model](evaluation/score_model.md) | `group_by/exclude_intervention_positions/max_input_tokens_per_group` is unused; `metrics` does not crop outputs. |
| [score_targets](evaluation/score_targets.md) | `target_field/group_by` is unused; map original target fields through data `fields.target`. |
| [score_continuations](evaluation/score_continuations.md) | `group_by/unit_by/harmonic_mean_groups` is unused; no aggregate metrics are emitted. |
| [score_activation_replacements](evaluation/score_activation_replacements.md) | `metrics/group_by` does not change outputs; NLL and perplexity are always emitted per record. |
| [evaluate_generation_quality](evaluation/evaluate_generation_quality.md) | The scorer input and `reference_similarity` boolean compatibility parameter are unused; `metrics` determines computed items. |
| [generate_with_unit_intervention](generation/generate_with_unit_intervention.md) / [generate_with_bounded_direction](generation/generate_with_bounded_direction.md) | `repetition_penalty/stop` is not passed to the actual generator. |
| [activation_sharpness_decode](generation/activation_sharpness_decode.md) | Candidate scoring ignores `base_method/relative_top/scoring`; DoLa generation uses fixed reverse JSD and ignores `dola_divergence`. Only greedy generation is supported. |
| [finetune_with_direction_intervention](training/finetune_with_direction_intervention.md) | `batch_size` does not control actual batching; forwards are per record. LoRA `alpha` is converted to an integer. |
| [reft.train_intervention](training/reft_train_intervention.md) | `share_across_positions/dropout` is unused; `batch_size` only truncates the end of `drop_last`; training remains per record. |
| [grokking.measure_checkpoint_series](evaluation/grokking_measure_checkpoint_series.md) | The three component selectors and `compute_dtype` do not change the measured object/precision; Fourier computations are fixed to float64. |
| [eap.discover_circuit](circuits/eap_discover_circuit.md) | `metric_tokens` is unused; scorer always uses the last valid position. |
| [acdc.discover_circuit](circuits/acdc_discover_circuit.md) | `parent_order.head_index` is only recorded, without changing real graph traversal; the scorer branch also ignores `metric_tokens`. |

## Differences Between Names, Scope, and Actual Algorithms

| Operator | Behavior requiring interpretation by actual implementation |
|---|---|
| [compute_cett_contributions](attribution/compute_cett_contributions.md) | Declares `down_projection_output_l2`, but divides by the sum of absolute contributions, not projected-output L2 norm. The dedicated H-Neurons operator uses another formula; do not conflate them. |
| [score_weight_outliers](evaluation/score_weight_outliers.md) | `entry_relative` equals `entry_absolute`; `axis_max_mean_ratio` equals the axis maximum-absolute-value branch, without computing the named ratio. |
| [score_attention_outliers](evaluation/score_attention_outliers.md) | `mean_multiplier` still uses the selected `key_baseline`; `sequence_fraction` actually multiplies by key count. A zero baseline currently produces ratio Infinity. |
| [score_direction_projection](evaluation/score_direction_projection.md) | `last` is the last token of the entire input, not the end of `span_field`. |
| [project_vocabulary](evaluation/project_vocabulary.md) | Multiple selected tokens ultimately project only their last vector, not each token. Although tokens position/scope pass model validation, the capture helper rejects these keys. |
| [evaluate_generation_quality](evaluation/evaluate_generation_quality.md) | Similarity is word-frequency cosine, not TF-IDF; references use each group's first record, and overall aggregation weights groups equally. Top-level n-order keys repeat the same aggregate entropy. |
| [grokking.measure_checkpoint_series](evaluation/grokking_measure_checkpoint_series.md) | `fourier_neuron_energy` is actually logit-coefficient energy without capturing MLP; restricted/trig variants are identical. |
| [reft.train_intervention](training/reft_train_intervention.md) | Actual `paper_balanced_truncate` training positions prefer the prefix, deduplicate, then fill from the suffix; truncation is not balanced. |
| [h_neurons.measure_identification](evaluation/h_neurons_measure_identification.md) | `layers` declares all as valid, but execution requires an explicit layer-index array. |
| [acdc.discover_circuit](circuits/acdc_discover_circuit.md) | The default repository graph's terminal-node label differs from what `input_output_paths` seeks and may remove all edges; currently use `postprocess:none`. |

This review checked all 64 registered operator pages, 499 top-level parameters, and 14 nested parameter-object types. Ordinary restrictions, such as single-token targets, differ from the unimplemented or divergent behaviors above. Update documentation when fixing implementations.
