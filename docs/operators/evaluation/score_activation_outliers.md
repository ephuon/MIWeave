# `score_activation_outliers`

[English](score_activation_outliers.md) | [中文](score_activation_outliers_ZH.md)

Find large activations exceeding absolute or relative thresholds.

## Minimal Usage

data uses single-window inputs; captures every valid token at the component.

**Current limitation:** token_offset indexes the valid-token list, not necessarily physical positions in padded layouts. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/massive_activations/massive_activations.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: scan_massive_activations
  operator: score_activation_outliers
  inputs:
    data: $env.data.redpajama_sequences
  params:
    component: layer.output
    median_multiplier: 1000.0
    max_outliers_per_record_layer: 4096
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `outliers` | `ActivationOutlierTable` | Yes; see task-specific differences below |

outliers is ActivationOutlierTable with record_id, layer, token_offset, feature, magnitude, baseline, threshold, and groups.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `component` | `"layer.output"` / `"mlp.post_activation"` | Required | layer.output is post-block residual; mlp.post_activation is MLP output-projection input. |
| `layers` | `"all"` or list[integer; ≥0] | `"all"` | all or layer indices. |
| `relative_baseline` | `"median"` / `"mean"` | `"median"` | median or mean over absolute values of all token×feature entries per record/layer. |
| `relative_multiplier` | number; >0.0 or null | `null` | Relative baseline multiplier; mutually exclusive with median_multiplier. Both omitted effectively means 1000. |
| `median_multiplier` | number; >0.0 or null | `null` | Legacy relative multiplier; requires relative_baseline:median. |
| `absolute_threshold` | number; ≥0.0 | `100.0` | Nonnegative absolute floor; threshold=max(absolute floor,multiplier×baseline). |
| `top_k` | integer; >0 | `3` | Maximum top-k entries per record/layer. |
| `max_outliers_per_record_layer` | integer; >0 | Required | Another required entry limit; actual limit is min(this,top_k). |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Selects abs(activation) ≥ threshold, descending magnitude then ascending flattened index.

### Method References

[*Massive Activations in Large Language Models*](https://arxiv.org/abs/2402.17762); [`6521c05efd2c22460e8486471c8ef511ebd8c067`](https://github.com/locuslab/massive-activations/commit/6521c05efd2c22460e8486471c8ef511ebd8c067). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/evaluation/score_activation_outliers/operator.py](../../../src/mi/operators/evaluation/score_activation_outliers/operator.py); [src/mi/operators/evaluation/score_activation_outliers/params.py](../../../src/mi/operators/evaluation/score_activation_outliers/params.py); [src/mi/operators/evaluation/score_activation_outliers/spec.py](../../../src/mi/operators/evaluation/score_activation_outliers/spec.py).
