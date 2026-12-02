# `select_unit_score_contrast`

[English](select_unit_score_contrast.md) | [中文](select_unit_score_contrast_ZH.md)

Compare two unit-score sets to select contrastive neurons.

## Minimal Usage

left/right UnitScores share records/coordinates; left_data/right_data need identical IDs/inputs. Model/tokenizer and supplied data fingerprints must match.

**Current limitation:** this records layout cannot directly feed define_intervention selection. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/bias_neurons/bias_neurons.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: select_bias_neurons
  operator: select_unit_score_contrast
  inputs:
    left: $steps.attribute_demographic_a.scores
    right: $steps.attribute_demographic_b.scores
    left_data: $env.data.demographic_a
    right_data: $env.data.demographic_b
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `left` | `UnitScores` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `left_data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `right` | `UnitScores` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `right_data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `selection` | `RecordNeuronSelection` | Yes; see task-specific differences below |

selection is per-record RecordNeuronSelection with record_id, group_values, layers, selected (including gap), threshold, and both score/data fingerprints.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `operation` | `"left_minus_right"` | `"left_minus_right"` | Only left_minus_right: subtract matched right scores from left per record/layer/neuron. |
| `threshold_ratio` | number; >0.0; ≤1.0 | `0.2` | Fraction (0,1] of each record's cross-layer maximum signed gap M; negative M yields an empty selection. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Requires unique fully aligned coordinates; retains gap ≥ threshold_ratio×M, sorted by layer/neuron in left-data record order.

### Method References

[*The Devil is in the Neurons: Interpreting and Mitigating Social Biases in Pre-trained Language Models*](https://arxiv.org/abs/2406.10130); [`1509d3356213427243be0510d7f246235fc782c4`](https://github.com/theNamek/Bias-Neurons/commit/1509d3356213427243be0510d7f246235fc782c4). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/selection/select_unit_score_contrast/operator.py](../../../src/mi/operators/selection/select_unit_score_contrast/operator.py); [src/mi/operators/selection/select_unit_score_contrast/params.py](../../../src/mi/operators/selection/select_unit_score_contrast/params.py); [src/mi/operators/selection/select_unit_score_contrast/spec.py](../../../src/mi/operators/selection/select_unit_score_contrast/spec.py).
