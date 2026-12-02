# `generate_with_conditional_direction`

[English](generate_with_conditional_direction.md) | [中文](generate_with_conditional_direction_ZH.md)

Evaluate and latch a condition during the initial prompt forward, applying a behavioral direction when triggered.

## Minimal Usage

condition/behavior are nonzero one-dimensional same-model/tokenizer directions. data is ordinary single input. behavior coordinates must follow condition, ordered by layer then input before output.

**Current limitation:** strength=0 may skip the entire plan, so canonical does not guarantee condition diagnostics. Multiple decisions rows do not mean reclassification every step. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/conditional_activation_steering/conditional_activation_steering.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: generate_cast
  operator: generate_with_conditional_direction
  inputs:
    data: $env.data.generation_prompts
    condition: $steps.fit_harmful_condition.direction
    behavior: $steps.fit_refusal_direction.direction
  params:
    condition_layer: 12
    condition_component: layer.input
    condition_reduction: mean_valid
    comparator: greater_than
    threshold: 0.043
    behavior_layer: 15
    behavior_component: layer.input
    strength: 1.5
    schedule: prefill_and_decode
    strategy: greedy
    max_new_tokens: 128
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `behavior` | `ResidualDirection` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `condition` | `ResidualDirection` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `decisions` | `ConditionDecisionTable` | Yes; see task-specific differences below |
| `generations` | `GenerationTable` | Yes; see task-specific differences below |

generations is GenerationTable; decisions is ConditionDecisionTable, canonical repeating the latched score/active/threshold per forward; ibm_cast adds compatibility numerical evidence.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `condition_layer` | integer; ≥0 | Required | Condition-representation layer. |
| `condition_component` | `"layer.input"` / `"layer.output"` | Required | layer.input is pre-block, layer.output post-block; match condition provenance. |
| `condition_reduction` | `"mean_valid"` | Required | Fixed mean_valid: average valid tokens during the initial prompt forward. |
| `score_transform` | `"tanh_projection_cosine"` | `"tanh_projection_cosine"` | Fixed tanh_projection_cosine: score=cos(h,tanh(P_d h)), P_d=ddᵀ/(d·d), not tanh(cos(h,d)). |
| `comparator` | `"greater_than"` / `"greater_or_equal"` / `"less_than"` / `"less_or_equal"` | Required | greater_than >; greater_or_equal ≥; less_than <; less_or_equal ≤. |
| `threshold` | number | Required | Threshold on that score, not a class probability. |
| `behavior_layer` | integer; ≥0 | Required | Behavior-intervention layer, strictly after condition coordinates. |
| `behavior_component` | `"layer.input"` / `"layer.output"` | Required | layer.input or layer.output. |
| `strength` | number | Required | Finite behavior-direction multiplier when triggered; 0 is no-op, negative reverses direction. |
| `schedule` | `"prefill_and_decode"` | Required | Fixed prefill_and_decode: after triggering, covers prompt and subsequent decode. |
| `strategy` | `"greedy"` | Required | Fixed greedy. |
| `max_new_tokens` | integer; >0 | Required | Maximum new tokens; stops at EOS. |
| `numeric_mode` | `"canonical"` / `"ibm_cast"` | `"canonical"` | canonical uses shared hooks/generator; ibm_cast uses native Transformers generate and compatible numerics, with additional restrictions below. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Computes condition score once at the initial coordinate and latches active; subsequent decode does not reevaluate it. When active, adds behavior at a later coordinate. Resets condition state per record.

ibm_cast requires Transformers Llama, one unsharded process, default_batch_size:1, same-device float16/float32 parameters, tokenizer.model_input_names=[input_ids,attention_mask]. Both components must be layer.input; comparisons only greater_than/less_than. Generation requires special_tokens:none, padding:none, overflow:error, EOS, and no existing Python profiler.

### Source Locations

[src/mi/operators/generation/generate_with_conditional_direction/operator.py](../../../src/mi/operators/generation/generate_with_conditional_direction/operator.py); [src/mi/operators/generation/generate_with_conditional_direction/params.py](../../../src/mi/operators/generation/generate_with_conditional_direction/params.py); [src/mi/operators/generation/generate_with_conditional_direction/spec.py](../../../src/mi/operators/generation/generate_with_conditional_direction/spec.py).
