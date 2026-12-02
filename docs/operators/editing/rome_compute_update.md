# `rome.compute_update`

[English](rome_compute_update.md) | [中文](rome_compute_update_ZH.md)

Solve a single-layer rank-one ROME knowledge-editing weight delta for one fact.

## Minimal Usage

data has exactly one input/subject/target record; subject is uniquely locatable, target a nonempty prefix-preserving continuation. moment is the same model/layer's uncentered mlp.post_activation second moment.

**Current limitation:** moment is not centered covariance; model/layer/component/symmetry/dimensions must agree, and near-zero divisors fail. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/rome/rome_single_edit.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: compute_rome_update
  operator: rome.compute_update
  inputs:
    data: $env.data.single_edit
    moment: $env.assets.rome_moment
    contexts: $env.assets.rome_contexts
  params:
    layer: 17
    preconditioning_solver: repository_inverse
    emit_diagnostics: true
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `contexts` | `Asset` | No | `$env.assets.<name>`; see object structure here/the complete configuration. |
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `moment` | `ActivationSecondMoment` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `diagnostics` | `RomeUpdateDiagnostics` | No; see enabling conditions below |
| `updates` | `WeightUpdateSet` | Yes; see task-specific differences below |

updates is WeightUpdateSet with base_model_fingerprint, method, request_ids, updates:[{parameter,shape,delta,rank:1}]; optional diagnostics is RomeUpdateDiagnostics.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Computes deltas and may temporarily optimize target vectors, without applying updates to the base model; follow with `apply_weight_updates`.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `layer` | integer; ≥0 | Required | One zero-based MLP editing layer, matching moment.layer. |
| `preconditioning_solver` | `"stable_solve"` / `"repository_inverse"` | `"stable_solve"` | stable_solve adds ridge 1e-6×max(mean(abs(diag)),1) before solving; repository_inverse directly multiplies inverse(moment).float() by key and rejects singular/unsafe cases. |
| `optimization` | `OptimizationCompatParams` object (see nested definitions) or null | `null` | Optional compatibility object merged into same-named top-level fields; conflicting explicit values fail. steps aliases optimization_steps; avoid mixing forms. |
| `optimization_steps` | integer; >0 | `20` | Maximum target-vector loss evaluations; the last evaluation performs no Adam update, so at most steps−1 updates occur. |
| `learning_rate` | number; >0.0 | `0.5` | Adam learning rate for temporary target-vector delta only; language-model weights are not trained. |
| `weight_decay` | number; ≥0.0 | `0.5` | Explicit vector-regularization weight: coefficient×\|\|delta\|\|/\|\|initial representation\|\|², not Adam weight_decay. |
| `kl_factor` | number; ≥0.0 | `0.0625` | Nonnegative coefficient on preservation-prompt KL(edited distribution\|\|clean distribution). |
| `clamp_norm_factor` | number; >0.0 | `4.0` | After each update, constrain \|\|delta\|\| ≤ factor×\|\|initial representation\|\|; factor must be positive. |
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

Captures and averages subject-last context keys, preconditions to a unit direction, optimizes targets at mlp.output, and solves a rank-one output-projection delta. Base model is unchanged; apply with apply_weight_updates afterward.

contexts may be omitted (effectively {input}) or reference Assets with {templates:[strings...]}; each template contains {input} once and preserves uniquely locatable subjects. ROME flattens templates across assets. moment.matrix must be finite, square, symmetric; supplied model_fingerprint/base_model must match, otherwise model_revision is checked. Update parameters use public coordinates; delta layout is [residual output,MLP neuron input].

### Source Locations

[src/mi/operators/editing/rome/operator.py](../../../src/mi/operators/editing/rome/operator.py); [src/mi/operators/editing/rome/params.py](../../../src/mi/operators/editing/rome/params.py); [src/mi/operators/editing/rome/spec.py](../../../src/mi/operators/editing/rome/spec.py).
