# `compute_activation_second_moment`

[English](compute_activation_second_moment.md) | [中文](compute_activation_second_moment_ZH.md)

Compute uncentered second moments of MLP key activations for knowledge editing.

## Minimal Usage

data has ordinary input or pretokenized input retaining input and top-level input_ids, one window each; paired is unsupported directly.

**Current limitation:** activations are buffered; sample_size is not a streaming-memory cap. To share random samples across layers, prepare a fixed subset and use sample_size:null. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/memit/memit_mass_edit.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: moment_l3
  operator: compute_activation_second_moment
  inputs:
    data: $env.data.statistics_corpus
  params:
    component: mlp.post_activation
    layer: 3
    sample_size: 100000
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `moment` | `ActivationSecondMoment` | Yes; see task-specific differences below |

moment is ActivationSecondMoment with two-dimensional payload.matrix, layer, component, token_count, base_model/model_fingerprint; no record_count.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `component` | `"mlp.post_activation"` | Required | Fixed mlp.post_activation: key input to the MLP output projection. |
| `layer` | integer; ≥0 | Required | One zero-based block index. |
| `sample_size` | integer; >0 or null | `null` | null uses all records; positive integers cap records, not tokens. Exceeding dataset size currently uses all records. |
| `sample_mode` | `"random"` / `"first"` | `"random"` | random samples deterministically using a step-ID seed; first takes the first sample_size records. They differ only when records are actually subsampled. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Concatenates all valid selected-record activations X, computing uncentered XᵀX/N in float32. Single-node multi-device partial sums accumulate/merge in float64.

### Source Locations

[src/mi/operators/observation/compute_activation_second_moment/operator.py](../../../src/mi/operators/observation/compute_activation_second_moment/operator.py); [src/mi/operators/observation/compute_activation_second_moment/params.py](../../../src/mi/operators/observation/compute_activation_second_moment/params.py); [src/mi/operators/observation/compute_activation_second_moment/spec.py](../../../src/mi/operators/observation/compute_activation_second_moment/spec.py).
