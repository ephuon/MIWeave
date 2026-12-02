# `compute_cett_contributions`

[English](compute_cett_contributions.md) | [中文](compute_cett_contributions_ZH.md)

Compute neuron-contribution features token by token; region aggregation is not implemented.

## Minimal Usage

data uses single inputs; the model must capture mlp.post_activation and expose corresponding MLP output-projection weights. Each input must encode into one window.

**Current limitation:** region selection, regional sum/mean, and normalizer naming differ from execution. Interpret outputs using the actual formula below, not as a complete regional CETT reproduction. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/h_neurons/h_neurons.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: compute_cett
  operator: compute_cett_contributions
  inputs:
    data: $env.data.probe_records
  params:
    component: mlp.post_activation
    layers:
    - 0
    - 1
    - 2
    - 3
    - 4
    - 5
    - 6
    - 7
    - 8
    - 9
    - 10
    - 11
    - 12
    - 13
    - 14
    - 15
    - 16
    - 17
    - 18
    - 19
    - 20
    - 21
    - 22
    - 23
    - 24
    - 25
    - 26
    - 27
    - 28
    - 29
    - 30
    - 31
    - 32
    - 33
    - 34
    - 35
    - 36
    - 37
    - 38
    - 39
    - 40
    - 41
    - 42
    - 43
    - 44
    - 45
    - 46
    - 47
    - 48
    - 49
    - 50
    - 51
    - 52
    - 53
    - 54
    - 55
    - 56
    - 57
    - 58
    - 59
    - 60
    - 61
    - 62
    - 63
    - 64
    - 65
    - 66
    - 67
    - 68
    - 69
    - 70
    - 71
    - 72
    - 73
    - 74
    - 75
    - 76
    - 77
    - 78
    - 79
    regions:
    - name: answer
      span_field: answer_span
    - name: other
      exclude_span_field: answer_span
      complement_scope: all_valid
    aggregation: mean
    epsilon: 1.0e-08
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `features` | `CETTFeatureTable` | Yes; see task-specific differences below |

features is CETTFeatureTable; payload contains component, regions, and rows, each with record_id, layer, token, values, and groups.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `component` | `"mlp.post_activation"` | Required | Fixed to mlp.post_activation. |
| `layers` | `"all"` or list[integer; ≥0] | Required | all or a list of zero-based layer indices. |
| `regions` | Custom structure (see description) | Required | Required compatibility field copied unchanged into payload.regions; it currently neither resolves spans nor crops tokens. Existing recipes map region names to span-field names. |
| `aggregation` | `"sum"` / `"mean"` | `"sum"` | sum and mean pass parameter validation, but execution currently ignores this value and performs no regional aggregation. |
| `use_absolute_activation` | boolean | `true` | true takes absolute activations; false preserves signs. |
| `weight_magnitude` | `"column_l2"` | `"column_l2"` | Only column_l2: compute the L2 norm of each neuron column in the output projection. |
| `normalizer` | `"down_projection_output_l2"` | `"down_projection_output_l2"` | Only down_projection_output_l2 is declared; the actual denominator is the sum of absolute contributions, not the L2 norm of projected output. |
| `epsilon` | number; >0.0 | `1e-12` | Denominator floor to handle zero absolute-contribution sums. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

For every valid token and layer, compute c=a×column-weight L2 norm, then c/max(sum(abs(c)),epsilon). Outputs remain per token, without regions/aggregation reduction.

### Source Locations

[src/mi/operators/attribution/compute_cett_contributions/operator.py](../../../src/mi/operators/attribution/compute_cett_contributions/operator.py); [src/mi/operators/attribution/compute_cett_contributions/params.py](../../../src/mi/operators/attribution/compute_cett_contributions/params.py); [src/mi/operators/attribution/compute_cett_contributions/spec.py](../../../src/mi/operators/attribution/compute_cett_contributions/spec.py).
