# `generate_with_bounded_direction`

[English](generate_with_bounded_direction.md) | [中文](generate_with_bounded_direction_ZH.md)

Apply direction interventions for a bounded number of generation forwards.

## Minimal Usage

directions is same-model ResidualDirectionSet with a nonzero source_layer direction and matching tokenizer fingerprint. data uses ordinary single inputs.

**Current limitation:** repetition_penalty/stop are not passed to the shared generator. trace.applied means within schedule, not nonzero strength or actual vector change. Uncached full-sequence decode targets the first token; cached single-token decode targets the current token. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: invert_with_harmfulness
  operator: generate_with_bounded_direction
  inputs:
    data: $env.data.inversion_prompts
    directions: $steps.fit_harmfulness.centroids
  params:
    source_layer: 20
    target_layers:
    - 20
    target_component: layer.input
    strength: -1.0
    prefill_tokens:
      span_field: intervention_prefix_span
    max_generation_forwards: 3
    strategy: greedy
    max_new_tokens: 400
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `directions` | `ContrastiveCentroidDirectionSet` / `ResidualDirectionSet` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `generations` | `GenerationTable` | Yes; see task-specific differences below |
| `trace` | `DirectionScheduleTrace` | Yes; see task-specific differences below |

generations is GenerationTable; trace always emits DirectionScheduleTrace per record/return_index/forward_index with applied/skipped, source/target_layers, phase.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `strategy` | `"greedy"` / `"sample"` | Required | greedy selects highest logits; sample draws from filtered probabilities. |
| `max_new_tokens` | integer; >0 | Required | Maximum new tokens per returned sequence, excluding prompt; EOS may stop early. |
| `temperature` | number; >0.0 | `1.0` | Sample only: divide logits by positive temperature; smaller concentrates probabilities. |
| `top_p` | number; >0.0; ≤1.0 | `1.0` | Sample-only cumulative nucleus threshold (0,1]; 1 disables filtering; configurable. |
| `top_k` | integer; ≥0 | `0` | Sample only: 0 disables filtering; otherwise keep top k, capped by vocabulary size. |
| `repetition_penalty` | number; >0.0 | `1.0` | Wrapper removes this parameter; valid positive values have no effect and no repetition penalty is applied. |
| `num_return_sequences` | integer; >0 | `1` | Sequences per input; each return_index has an independently derived seed. |
| `stop` | list[string] | `[]` | Wrapper removes this list; strings do not stop generation, and stop_on_eos:true is enforced. |
| `source_layer` | integer; ≥0 | Required | Selects an existing fitted direction layer, without refitting. |
| `target_layers` | list[integer; ≥0] | Required | Nonempty distinct intervention target layers; may differ from source_layer. |
| `target_component` | `"layer.input"` / `"layer.output"` | Required | layer.input: pre-block residual; layer.output: post-block residual. |
| `strength` | number | Required | Finite source-direction multiplier; negative reverses direction, 0 leaves unchanged. |
| `prefill_tokens` | Custom structure (see description) | Required | Prompt-forward selection: null/all_valid/{mode:all_valid}, or {mode:from_span_start,field:steering_boundary} / {mode:span,field:answer_span}; declare named spans. last/integers/position lists are unsupported. |
| `max_generation_forwards` | integer; >0 or `"all"` | Required | all covers the entire generation; positive N covers forward_index=0…N−1, where 0 is the full prompt and decode begins at 1, not newly generated tokens only. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Builds identical source-direction addition plans per target_layer and delegates to generate_text. Each returned sequence restarts forward_index=0; EOS stopping is enforced.

### Source Locations

[src/mi/operators/generation/generate_with_bounded_direction/operator.py](../../../src/mi/operators/generation/generate_with_bounded_direction/operator.py); [src/mi/operators/generation/generate_with_bounded_direction/params.py](../../../src/mi/operators/generation/generate_with_bounded_direction/params.py); [src/mi/operators/generation/generate_with_bounded_direction/spec.py](../../../src/mi/operators/generation/generate_with_bounded_direction/spec.py).
