# `compute_activation_frequency`

[English](compute_activation_frequency.md) | [中文](compute_activation_frequency_ZH.md)

Compute groupwise frequencies of neurons exceeding an activation threshold.

## Minimal Usage

data.groups must declare group_by; each record is one single-input window.

**Current limitation:** token_selector span/last/scope does not change statistical coverage; do not claim span-only statistics through it. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/sneuron.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: frequency
  operator: compute_activation_frequency
  inputs:
    data: $env.data.frequency
  params:
    component: mlp.nonlinearity_output
    group_by: style
    condition:
      op: gt
      value: 0
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `frequency` | `GroupedNeuronScores` | Yes; see task-specific differences below |

frequency is GroupedNeuronScores; payload.dimensions=[group_by,layer,neuron], coordinates orders the axes, values contains aligned probabilities, token_counts actual group counts.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `component` | `"mlp.post_activation"` / `"mlp.nonlinearity_output"` | Required | mlp.nonlinearity_output is after nonlinearity before gating; mlp.post_activation enters output projection. These differ for gated MLPs. |
| `layers` | `"all"` or integer; ≥0 or list[integer; ≥0] | `"all"` | all, one nonnegative layer, or distinct layer indices. |
| `token_selector` | `TokenSelectorParams` object (see nested definitions) or null | `null` | Execution ignores it; counts all mask=1 positions, subject to max_tokens_per_group. |
| `group_by` | string | Required | Group alias from environment.data.<name>.groups; counts independently per group. |
| `condition` | `ActivationConditionParams` object (see nested definitions) or null | `null` | Compatibility object {op: gt, value: 0.0}; gt is strictly greater. |
| `activation_threshold` | number or null | `null` | Activation threshold; defaults to condition.value, then 0. Simultaneous values must agree. |
| `max_tokens_per_group` | integer; >0 or null | `null` | Maximum counted valid tokens per group, in record order, with identical positions across layers; null unlimited. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `ActivationConditionParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `op` | `"gt"` | `"gt"` | Fixed gt: counts activations strictly above threshold. |
| `value` | number | `0.0` | Activation threshold; must agree with top-level activation_threshold when both supplied. |

#### `TokenSelectorParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `mode` | `"last"` / `"span"` / `"all_valid"` or null | `null` | last selects the last valid token; span selects a named span; all_valid selects all valid tokens; null is resolved with other fields, subject to this page's support rules. This operator currently ignores the entire token_selector, so it has no positional effect. |
| `field` | string or null | `null` | Named span field for mode:span, which must be declared in data. This operator currently ignores the entire token_selector, so it has no positional effect. |
| `position` | `"last"` / `"all"` or null | `null` | last selects the last position in the range; all retains every position; see precedence rules here. This operator currently ignores the entire token_selector, so it has no positional effect. |
| `scope` | `"input"` / `"prefill"` / `"generated"` or null | `null` | Declares input/prefill/generated; the capture implementation described here does not switch phases accordingly. This operator currently ignores the entire token_selector, so it has no positional effect. |

### Execution Rules and Combination Constraints

Counts above-threshold tokens per neuron/group and divides by actual counted tokens. Inputs may still forward after budget exhaustion, without counting extra positions.

### Source Locations

[src/mi/operators/observation/compute_activation_frequency/operator.py](../../../src/mi/operators/observation/compute_activation_frequency/operator.py); [src/mi/operators/observation/compute_activation_frequency/params.py](../../../src/mi/operators/observation/compute_activation_frequency/params.py); [src/mi/operators/observation/compute_activation_frequency/spec.py](../../../src/mi/operators/observation/compute_activation_frequency/spec.py).
