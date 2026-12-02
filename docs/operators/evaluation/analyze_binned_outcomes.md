# `analyze_binned_outcomes`

[English](analyze_binned_outcomes.md) | [中文](analyze_binned_outcomes_ZH.md)

Aggregate counts, means, success rates, and standard errors in explicit numeric bins.

## Minimal Usage

data has finite numeric x_field/outcome_field and optional y_field; declare groups when needed.

**Current limitation:** rate does not turn arbitrary values into events; provide 0/1 outcomes for event rates. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/impact_of_cooccurrence/impact_of_cooccurrence.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: bin_cooccurrence_accuracy
  operator: analyze_binned_outcomes
  inputs:
    data: $env.data.fact_statistics
  params:
    outcome_field: correct
    x_field: joint_count
    x_edges:
    - 0
    - 10
    - 100
    - 1000
    - 10000
    - 100000
    y_field: subject_count
    y_edges:
    - 0
    - 10
    - 100
    - 1000
    - 10000
    - 100000
    underflow: error
    overflow: separate_bin
    eligibility_field: counts_available
    group_by:
    - relation
    - model
    metrics:
    - count
    - mean
    - standard_error
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `bins` | `BinnedOutcomeTable` | Yes; see task-specific differences below |

bins is BinnedOutcomeTable with group fields, x_bin/y_bin, requested metrics, and x_edges/y_edges.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `outcome_field` | string | Required | Numeric outcome field; booleans may represent 0/1. |
| `x_field` | string | Required | One-dimensional x-axis field. |
| `x_edges` | list[number] | Required | At least two finite, strictly increasing, distinct boundaries, e.g. [0,1,2]. |
| `y_field` | string or null | `null` | Optional second dimension, required together with y_edges. |
| `y_edges` | list[number] or null | `null` | At least two finite, strictly increasing y boundaries; same interval/overflow rules as x. |
| `interval` | `"left_closed_right_open"` / `"right_closed_left_open"` | `"left_closed_right_open"` | left_closed_right_open uses [a,b), with the final boundary overflowing; right_closed_left_open uses (a,b], with the first boundary underflowing. |
| `underflow` | `"drop"` / `"separate"` / `"error"` | `"drop"` | drop discards underflow; separate uses bin=-1; error fails. |
| `overflow` | `"drop"` / `"separate"` / `"separate_bin"` / `"error"` | `"drop"` | drop discards overflow; separate/separate_bin both use bin=len(edges)-1; error fails. |
| `eligibility_field` | string or null | `null` | Retains truthy field values only; missing values are ineligible; null disables filtering. |
| `group_by` | list[string] | `[]` | Bins each combination of field/group values separately. |
| `metrics` | list[`"count"` / `"mean"` / `"rate"` / `"standard_error"`] | `["count","mean"]` | count counts samples; mean averages values; rate currently equals mean; standard_error requires 0/1 outcomes and computes sqrt(p(1−p)/n). |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Filters eligibility and ranges, then aggregates group/x_bin/y_bin; outputs occupied bins only, without filling empty bins.

### Source Locations

[src/mi/operators/evaluation/analyze_binned_outcomes/operator.py](../../../src/mi/operators/evaluation/analyze_binned_outcomes/operator.py); [src/mi/operators/evaluation/analyze_binned_outcomes/params.py](../../../src/mi/operators/evaluation/analyze_binned_outcomes/params.py); [src/mi/operators/evaluation/analyze_binned_outcomes/spec.py](../../../src/mi/operators/evaluation/analyze_binned_outcomes/spec.py).
