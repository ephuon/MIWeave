# `score_continuations`

[English](score_continuations.md) | [中文](score_continuations_ZH.md)

Compute per-record conditional scores and success flags for candidate continuations.

## Minimal Usage

Each record needs nonempty input and candidates (name→continuation object or string array); omission uses target. Continuations must be nonempty and include appropriate leading spaces.

**Current limitation:** the three grouping parameters do not produce previously documented group success rates/harmonic means. Multi-token comparisons use mean NLL, not total sequence probability. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/memit.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: before
  operator: score_continuations
  inputs:
    data: $env.data.evaluation
  params:
    group_by: evaluation_case
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `evaluation` | `ContinuationEvaluation` | Yes; see task-specific differences below |

evaluation is ContinuationEvaluation with candidate token_ids/token_count/mean_nll/geometric_mean_probability/greedy_match and preferred_success; two candidates also yield preferred-minus-other probability_margin.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `group_by` | string or null | `null` | Execution ignores this; copies all groups per row without group summaries. |
| `unit_by` | string or null | `null` | Execution ignores this; no unit-level aggregation. |
| `harmonic_mean_groups` | list[string or integer or boolean] or null | `null` | Execution ignores this; validation still requires nonempty unique values and group_by; no harmonic mean is emitted. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Retokenizes input+candidate, requiring the input token prefix to be preserved; teacher-forces all continuation tokens and selects minimum mean_nll, with earlier candidates breaking ties. preferred_candidate may name a candidate, or preferred_index specifies an index, default 0.

### Source Locations

[src/mi/operators/evaluation/score_continuations/operator.py](../../../src/mi/operators/evaluation/score_continuations/operator.py); [src/mi/operators/evaluation/score_continuations/params.py](../../../src/mi/operators/evaluation/score_continuations/params.py); [src/mi/operators/evaluation/score_continuations/spec.py](../../../src/mi/operators/evaluation/score_continuations/spec.py).
