# `compute_v_information`

[English](compute_v_information.md) | [中文](compute_v_information_ZH.md)

Compute V-information by comparing conditional-probe and zero-input-control test predictions.

## Minimal Usage

predictions needs both conditional/zero_input train_probe test variants, matching IDs/true_label per task/component/layer/token_slot.

**Current limitation:** select_sparse_probe_units predictions lack these two variants and true-class log probabilities and cannot feed this directly. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../examples/quickstart/experiment.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: information
  operator: compute_v_information
  inputs:
    predictions: $steps.probe.predictions
  params:
    probability_offset: 0.01
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `predictions` | `ProbePredictions` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `metrics` | `MetricTable` | Yes; see task-specific differences below |

metrics is MetricTable with sample_count, both entropy/accuracy values, v_information; top-level v_information is a sample-count-weighted compatibility mean.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `log_base` | number; >0.0 | `2.0` | Positive base other than 1; 2 gives bits, e nats. Bases in (0,1) pass validation but reverse conventional information signs. |
| `probability_offset` | number; ≥0.0; <1.0 or null | `null` | Probability-additive smoothing [0,1), effectively 0 when omitted, without renormalization. |
| `epsilon` | number; ≥0.0; <1.0 or null | `null` | Alias for probability_offset; simultaneous values must agree. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Averages −log_base(p_true+offset) over test records and returns null_entropy−conditional_entropy. offset=0 uses saved true_label_log_probability to avoid probability underflow.

### Source Locations

[src/mi/operators/probing/compute_v_information/operator.py](../../../src/mi/operators/probing/compute_v_information/operator.py); [src/mi/operators/probing/compute_v_information/params.py](../../../src/mi/operators/probing/compute_v_information/params.py); [src/mi/operators/probing/compute_v_information/spec.py](../../../src/mi/operators/probing/compute_v_information/spec.py).
