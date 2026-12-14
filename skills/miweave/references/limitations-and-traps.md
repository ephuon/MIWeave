# Limitations and traps

This reference summarizes the confirmed implementation boundaries in
`docs/operators/current_limitations.md` in the MIWeave source checkout.
Strict parameter validation and declared port compatibility can pass even when
an option has no runtime effect or an artifact's payload is incompatible.

## Connection incompatibilities

| Connection or operation | Current behavior | Workaround |
| --- | --- | --- |
| `select_units` / `attribute_select_units` → `define_intervention` | Selectors emit `records:[{record_id,group_values,layers}]`. The connection can pass static and output preflight. The intervention parser expects top-level `layers` or `groups`. During `mi run`, the plan consumer can mistake metadata such as `component` for layer indices. | Specify the per-record behavior or an aggregation rule, then implement the needed conversion or consumer. `per:global` has no effect. |
| `select_unit_score_contrast` → `define_intervention` | `RecordNeuronSelection` is per record. Core static validation accepts it as `Selection`, while the intervention needs a global layout. | A general conversion operator is unavailable. `knowledge_neurons.refine` works when fact and relation groups are available and the experiment calls for that refinement. |
| Multi-group planlist → `generate_text`, `score_model`, `generate_with_unit_intervention` | The shared executor applies all `items.plan` together without separating `group_value`. | Use a separate step and a single-group plan per condition. `score_targets` is the exception and matches one plan by each record's group values. |
| `select_activation_change_units` → `generate_with_unit_patch` | The selection's `model` becomes patch-time `guide_model`. The selection's `reference_model` becomes patch-time target `model`. Selection fingerprints are verified. | Wire both handles in that order and preserve the matching selection payload. |
| `train_probe` → `select_probe_ranked_candidates` | Several coordinates or prediction variants can emit multiple predictions per candidate. | Select one coordinate and conditional predictions to produce exactly one prediction per candidate. The consumer provides no automatic aggregation. |
| `dola.decode` → `evaluate_generations` / general generation evaluation | `DolaDecodeResult` has `generated_text`, but the general evaluator requires `GenerationTable`. | Use DoLa results directly for analysis. No general conversion step is available. |
| Direction addition through `define_intervention` | Prompt/forward selectors accept `all_valid` and named-span selectors. `last` and integer positions are unsupported. Decode resolves `[0]`, which selects the current token with caching and the first token during uncached full recomputation. Sequence directions use alignment and ignore resolved token positions. | Use a one-token named span for a single position and `prompt_only` for multi-token sequence directions. Verify cached and uncached runs separately. |

## Declared parameters without behavioral control

| Operator | Parameters and actual scope |
| --- | --- |
| `attribute_units` | `token_selector` leaves attribution at the unique mask position. `emit_diagnostics` emits nothing. |
| `attribute_select_units` | `token_selector` has no effect on positions. `emit_diagnostics` works. |
| `compute_activation_frequency` | `token_selector` is unused. Statistics cover valid positions subject to token budgets. |
| `capture_activations` | Selector `scope` has no effect on input versus generation phases. |
| `compute_cett_contributions` | `regions` is echoed. `aggregation` performs no regional aggregation. |
| `select_units` | `per` and `threshold_mode` are unused. Selection runs per record with the specific threshold parameters. |
| `select_safety_heads_sahara` | `representation`, `comparison`, and `score` leave the algorithm unchanged. Only `subspace_rank: 1` works. |
| `select_sparse_probe_units` | `validation_values` and `test_values` affect neither validation-based selection nor prediction filtering. |
| `train_probe` | Explicit validation and test values are pooled for evaluation without independent validation selection. The torch and sklearn training parameters differ. |
| `score_model` | `group_by`, `exclude_intervention_positions`, and `max_input_tokens_per_group` are unused. `metrics` leaves the output columns unchanged. |
| `score_targets` | `target_field` and `group_by` are unused. Map the source target column with data `fields.target`. |
| `score_continuations` | `group_by`, `unit_by`, and `harmonic_mean_groups` are unused. No aggregate metrics are emitted. |
| `score_activation_replacements` | `metrics` and `group_by` leave outputs unchanged. Each record gets NLL and perplexity. |
| `evaluate_generation_quality` | The scorer input and `reference_similarity` boolean are unused. `metrics` selects computed items. |
| `generate_with_unit_intervention` / `generate_with_bounded_direction` | `repetition_penalty` and `stop` are passed to neither generator. |
| `activation_sharpness_decode` | Candidate scoring ignores `base_method`, `relative_top`, and `scoring`. DoLa generation uses fixed reverse JSD and ignores `dola_divergence`. Generation is greedy only. |
| `finetune_with_direction_intervention` | Forwards run per record regardless of `batch_size`. LoRA `alpha` converts to an integer. |
| `reft.train_intervention` | `share_across_positions` and `dropout` are unused. `batch_size` only controls tail truncation for `drop_last`. Training runs per record. |
| `grokking.measure_checkpoint_series` | The three component selectors and `compute_dtype` leave the measured object and precision unchanged. Fourier computations use float64. |
| `eap.discover_circuit` | `metric_tokens` is unused. The scorer uses the last valid position. |
| `acdc.discover_circuit` | `parent_order.head_index` is recorded without changing traversal. The scorer branch ignores `metric_tokens`. |

For explicit `train_probe` splits, provide nonempty training, validation, and test
values. Each task/component/layer/token slot needs consistent token IDs, text, and
annotations across records.

## Differences between names, scope, and actual algorithms

| Operator | Actual behavior |
| --- | --- |
| `compute_cett_contributions` | The `down_projection_output_l2` denominator is the sum of absolute contributions. `h_neurons.measure_identification` uses a different formula. |
| `score_weight_outliers` | `entry_relative` equals `entry_absolute`. `axis_max_mean_ratio` computes the axis maximum absolute value without a ratio. |
| `score_attention_outliers` | `mean_multiplier` still uses the selected `key_baseline`. `sequence_fraction` multiplies by key count. A zero baseline yields an infinite ratio. |
| `score_direction_projection` | `last` selects the last token of the entire input regardless of the end of `span_field`. |
| `project_vocabulary` | Projects only the last vector when several tokens are selected. The capture helper rejects `tokens.position` and `tokens.scope` even if model validation passes. |
| `evaluate_generation_quality` | Similarity uses word-frequency cosine. Each group uses its first record's reference, overall aggregation weights groups equally, and top-level n-order keys repeat one aggregate entropy. |
| `grokking.measure_checkpoint_series` | `fourier_neuron_energy` measures logit-coefficient energy without MLP capture. Restricted and trig variants are identical. |
| `reft.train_intervention` | `paper_balanced_truncate` prefers prefix positions, deduplicates, then fills from the suffix. |
| `h_neurons.measure_identification` | `layers` accepts `all` in the schema. Execution requires an explicit layer-index array. |
| `acdc.discover_circuit` | The default repository graph's terminal-node label may differ from the label sought by `input_output_paths`, potentially removing every edge. Use `postprocess: none` for that graph. |
