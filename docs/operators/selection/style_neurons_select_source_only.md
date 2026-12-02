# `style_neurons.select_source_only`

[English](style_neurons_select_source_only.md) | [中文](style_neurons_select_source_only_ZH.md)

Select source-only style neurons using two activation-frequency tables.

## Minimal Usage

frequency must be grouped mlp.nonlinearity_output frequencies with source_group/target_group present and complete axes.

**Current limitation:** returns at most k units, not necessarily k; downstream style-decoding data should belong to source_group. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/sneuron.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: selection
  operator: style_neurons.select_source_only
  inputs:
    frequency: $steps.frequency.frequency
  params:
    source_group: positive
    target_group: negative
    k: 3
    ranking: pairwise_difference
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `frequency` | `GroupedNeuronScores` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `selection` | `Selection` | Yes; see task-specific differences below |

selection is global Selection (component,layers) with group_dimension/source_group/target_group, not groups→layers.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `source_group` | string or integer or boolean | Required | Actual source-style group value, preserving type; not a field name. |
| `target_group` | string or integer or boolean | Required | Actual target-style group value, distinct from source_group. |
| `k` | integer; >0 | Required | Positive top-k count for each group, no larger than all units. |
| `ranking` | `"style_activation"` / `"pairwise_difference"` | `"style_activation"` | style_activation ranks each group's positive frequencies, requiring ≥k positives; pairwise_difference ranks source−target and target−source, allowing negatives. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Returns sorted source top-k minus target top-k; empty results fail. Ascending layer/neuron breaks ties.

### Source Locations

[src/mi/operators/selection/style_neurons_select_source_only/operator.py](../../../src/mi/operators/selection/style_neurons_select_source_only/operator.py); [src/mi/operators/selection/style_neurons_select_source_only/params.py](../../../src/mi/operators/selection/style_neurons_select_source_only/params.py); [src/mi/operators/selection/style_neurons_select_source_only/spec.py](../../../src/mi/operators/selection/style_neurons_select_source_only/spec.py).
