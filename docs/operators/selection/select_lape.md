# `select_lape`

[English](select_lape.md) | [中文](select_lape_ZH.md)

Select group-specific neurons using entropy of grouped activation probabilities.

## Minimal Usage

frequency is GroupedNeuronScores with finite [0,1] values shaped [group,layer,neuron], at least two groups, and unique coordinates.

**Current limitation:** units may belong to multiple groups. Excess requested counts may include masked coordinates; small fractions may round to 0. Final group counts need not match requests. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/language_specific_neurons/language_specific_neurons.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: language_specific_neurons
  operator: select_lape
  inputs:
    frequency: $steps.activation_frequency.frequency
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `frequency` | `GroupedNeuronScores` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `selection` | `Selection` | Yes; see task-specific differences below |

selection is grouped Selection with payload.group_dimension, groups→layer→indices, selected_coordinate_count, and both effective thresholds.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `filter_rate` | number; ≥0.0; <1.0 | `0.95` | Global-frequency filtering quantile [0,1); candidates must strictly exceed its threshold in at least one group. |
| `top_rate` | number; >0.0; ≤1.0 | `0.01` | Requests round(layer count×unit count×fraction) low-entropy coordinates, fraction (0,1]; not a fraction of eligible candidates. |
| `activation_bar_ratio` | number; ≥0.0; <1.0 | `0.95` | Global-frequency assignment quantile [0,1); assigns selected units to every group strictly above this threshold. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Normalizes each unit's frequencies across groups and computes entropy. Sets noncandidate entropy to Infinity, then takes the requested global lowest count. Quantiles use sorted element clamp(round(N×rate),1,N), without interpolation.

### Source Locations

[src/mi/operators/selection/select_lape/operator.py](../../../src/mi/operators/selection/select_lape/operator.py); [src/mi/operators/selection/select_lape/params.py](../../../src/mi/operators/selection/select_lape/params.py); [src/mi/operators/selection/select_lape/spec.py](../../../src/mi/operators/selection/select_lape/spec.py).
