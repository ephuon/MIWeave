# `score_weight_outliers`

[English](score_weight_outliers.md) | [中文](score_weight_outliers_ZH.md)

Find outliers in MLP output-projection weights using specified statistics.

## Minimal Usage

Requires model only, no data; expose MLP output-projection weights as [residual_output,MLP_input_neuron].

**Current limitation:** entry_relative/axis_max_mean_ratio do not compute the relative quantities their names suggest; use the actual formulas here. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/systematic_outliers/systematic_outliers.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: score_down_projection_weight_entries
  operator: score_weight_outliers
  params:
    parameter: mlp.output_projection
    layers: all
    statistic: entry_absolute
    axis: output
    denominator_epsilon: 0.0
    top_k_per_layer: 3
    max_outliers_per_layer: 64
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `outliers` | `WeightOutlierTable` | Yes; see task-specific differences below |

outliers is WeightOutlierTable with layer, coordinate, magnitude, baseline, threshold. Entry coordinates are two-dimensional; axis-maximum coordinates one-dimensional.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `parameter` | `"mlp.output_projection"` | Required | Fixed mlp.output_projection. |
| `layers` | `"all"` or list[integer; ≥0] | Required | all or specified layers. |
| `statistic` | `"entry_absolute"` / `"column_max_absolute"` / `"entry_relative"` / `"axis_max_mean_ratio"` | Required | entry_absolute and entry_relative both use elementwise absolute weights; column_max_absolute and axis_max_mean_ratio both take axiswise absolute maxima, not ratios. |
| `axis` | `"input"` / `"output"` / `"row"` / `"column"` | Required | input/column maximizes output dim=0 for input columns; output/row maximizes input dim=1 for output rows. entry_* ignores axis. |
| `threshold_multiplier` | number; >0.0 | `1000.0` | Actual threshold=multiplier×(mean statistic+denominator_epsilon). |
| `denominator_epsilon` | number; ≥0.0 | `1e-12` | Nonnegative addition to mean baseline; no elementwise division currently occurs. |
| `top_k_per_layer` | integer; >0 | Required | Maximum high-valued entries returned per layer. |
| `max_outliers_per_layer` | integer; >0 or null | `null` | Optional extra cap; uses the smaller limit. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Selects actual statistic ≥ threshold, descending magnitude then ascending flattened coordinate, capped by the limit.

### Source Locations

[src/mi/operators/evaluation/score_weight_outliers/operator.py](../../../src/mi/operators/evaluation/score_weight_outliers/operator.py); [src/mi/operators/evaluation/score_weight_outliers/params.py](../../../src/mi/operators/evaluation/score_weight_outliers/params.py); [src/mi/operators/evaluation/score_weight_outliers/spec.py](../../../src/mi/operators/evaluation/score_weight_outliers/spec.py).
