# `memit.compute_updates`

[English](memit_compute_updates.md) | [中文](memit_compute_updates_ZH.md)

Solve multilayer MEMIT knowledge-editing weight deltas for a batch of facts.

## Minimal Usage

data is nonempty with input, subject, target, edit_key; record IDs, prompts, and (subject,edit_key) coordinates are each unique. moments supplies one second moment per layer in layers order. Tokenizer padding must be right-sided.

**Current limitation:** requires lm_head.weight, final_norm, and corresponding public coordinates; no automatic ridge is added, so singular systems fail. Moments are layer-specific, not shared across layers. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/memit/memit_mass_edit.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: compute_memit_updates
  operator: memit.compute_updates
  inputs:
    data: $env.data.mass_edits
    moments:
    - $steps.moment_l3.moment
    - $steps.moment_l4.moment
    - $steps.moment_l5.moment
    - $steps.moment_l6.moment
    - $steps.moment_l7.moment
    - $steps.moment_l8.moment
    contexts:
    - $env.assets.memit_base_context
    - $env.assets.memit_generated_contexts
  params:
    layers:
    - 3
    - 4
    - 5
    - 6
    - 7
    - 8
    moment_weight: 15000
    emit_diagnostics: true
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `contexts` | List of `Asset` references | No | `$env.assets.<name>`; see object structure here/the complete configuration. |
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `moments` | List of `ActivationSecondMoment` references | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `diagnostics` | `MemitUpdateDiagnostics` | No; see enabling conditions below |
| `updates` | `WeightUpdateSet` | Yes; see task-specific differences below |

updates is WeightUpdateSet with per-layer public output-projection coordinates, shape, and float32 delta sidecar descriptors; optional diagnostics is MemitUpdateDiagnostics (keys/residuals/solve/targets).

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Computes deltas and may temporarily optimize target vectors, without applying updates to the base model; follow with `apply_weight_updates`.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `layers` | list[integer; ≥0] | Required | Nonempty, strictly increasing, unique layer indices; moments count/order must match exactly. |
| `moment_weight` | number; >0.0 | Required | Positive weight on second moment C in moment_weight×C+KKᵀ; larger values discourage departures from reference activation statistics. |
| `optimization` | `OptimizationCompatParams` object (see nested definitions) or null | `null` | Optional compatibility object merged into same-named top-level fields; conflicting explicit values fail. steps aliases optimization_steps; avoid mixing forms. |
| `optimization_steps` | integer; >0 | `25` | Maximum target-vector loss evaluations; the last evaluation performs no Adam update, so at most steps−1 updates occur. |
| `learning_rate` | number; >0.0 | `0.5` | Adam learning rate for temporary target-vector delta only; language-model weights are not trained. |
| `weight_decay` | number; ≥0.0 | `0.5` | Explicit vector-regularization weight: coefficient×\|\|delta\|\|/\|\|initial representation\|\|², not Adam weight_decay. |
| `kl_factor` | number; ≥0.0 | `0.0625` | Nonnegative coefficient on preservation-prompt KL(edited distribution\|\|clean distribution). |
| `clamp_norm_factor` | number; >0.0 | `0.75` | After each update, constrain \|\|delta\|\| ≤ factor×\|\|initial representation\|\|; factor must be positive. |
| `early_stop_loss` | number; ≥0.0 or null | `0.05` | Stop early when total loss is strictly below this threshold; null disables it. Nested optimization null means no top-level override; disable with top-level null. |
| `preservation_template` | string | `"{subject} is a"` | Preservation prompt template containing exactly one {subject}, locatable in the rendered text. |
| `emit_diagnostics` | boolean | `false` | true also emits diagnostics and solve/target tensor sidecars; false emits only updates. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `OptimizationCompatParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `optimization_steps` | integer; >0 or null | `null` | Maximum target-vector loss evaluations; last evaluation does not update Adam, so at most steps−1 updates. Nested null leaves the top-level value unchanged. |
| `steps` | integer; >0 or null | `null` | Legacy name for optimization_steps; simultaneous values must match. |
| `learning_rate` | number; >0.0 or null | `null` | Adam rate for temporary target delta, not language-model weights. Nested null leaves the top-level value unchanged. |
| `weight_decay` | number; ≥0.0 or null | `null` | Explicit coefficient×\|\|delta\|\|/\|\|initial representation\|\|² regularization, not Adam weight_decay. Nested null leaves the top-level value unchanged. |
| `kl_factor` | number; ≥0.0 or null | `null` | Nonnegative preservation-prompt KL(edited distribution\|\|clean distribution) coefficient. Nested null leaves the top-level value unchanged. |
| `clamp_norm_factor` | number; >0.0 or null | `null` | Constrain \|\|delta\|\| ≤ factor×\|\|initial representation\|\| after updates; positive factor. Nested null leaves the top-level value unchanged. |
| `early_stop_loss` | number; ≥0.0 or null | `null` | Stop when loss is strictly below threshold; top-level null disables it. Nested optimization null only leaves the top-level value unchanged. |

### Execution Rules and Combination Constraints

Optimizes each fact's target at the last editing layer's layer.output, then clones a working model and solves layerwise. Remaining error is divided by remaining layer count; CPU float64 solve produces updates, temporarily applied before capturing the next layer's keys. Base model remains unchanged.

Each contexts Asset contains nonempty templates with exactly one {input}; omission gives one [{input}] group. MEMIT averages keys within groups then weights groups equally, not all templates equally. Moments follow ROME requirements. Target optimization adds delta at the subject's last position, scoring through final residual→final_norm→lm_head; KL is edited-to-clean. Apply deltas with apply_weight_updates.

### Source Locations

[src/mi/operators/editing/memit/operator.py](../../../src/mi/operators/editing/memit/operator.py); [src/mi/operators/editing/memit/params.py](../../../src/mi/operators/editing/memit/params.py); [src/mi/operators/editing/memit/spec.py](../../../src/mi/operators/editing/memit/spec.py).
