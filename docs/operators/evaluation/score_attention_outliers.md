# `score_attention_outliers`

[English](score_attention_outliers.md) | [中文](score_attention_outliers_ZH.md)

Analyze captured attention probabilities for unusually attended key positions.

## Minimal Usage

maps must be unreduced probabilities ([head,query,key], square query/key), finite and nonnegative with rows summing approximately to 1; retain source_dtype for low-precision tolerance.

**Current limitation:** baseline=0 currently gives ratio Infinity; mean_multiplier does not force mean, which still depends on key_baseline. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/systematic_outliers/systematic_outliers.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: score_attention_keys_paper
  operator: score_attention_outliers
  inputs:
    maps: $steps.capture_attention_probabilities.maps
  params:
    query_reduction: sum
    head_aggregation: mean_before_scoring
    threshold_rule: mean_multiplier
    key_baseline: mean
    comparison: gt
    top_k_keys: 2
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `maps` | `AttentionMapSet` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `outliers` | `AttentionOutlierTable` | Yes; see task-specific differences below |

outliers is AttentionOutlierTable with record_id, layer, head (or aggregate), key_index, score, baseline, ratio, threshold.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `query_reduction` | `"max"` / `"mean"` / `"sum"` | Required | max/mean/sum reduce the query axis for each key. |
| `head_aggregation` | `"none"` / `"mean"` / `"max"` / `"mean_before_scoring"` | Required | none scores heads independently; mean/max reduces queries then heads; mean_before_scoring averages attention matrices before query reduction. |
| `threshold_rule` | `"baseline_multiplier"` / `"mean_multiplier"` / `"sequence_fraction"` | Required | baseline_multiplier and mean_multiplier currently both use selected key_baseline×threshold_multiplier; sequence_fraction uses sequence_fraction×key count. |
| `key_baseline` | `"mean"` / `"median"` | Required | Mean or median of each final key-score vector. |
| `threshold_multiplier` | number; >0.0 | `1000.0` | Positive baseline-threshold multiplier. |
| `sequence_fraction` | number; ≥0.0; ≤1.0 | `0.0` | [0,1] coefficient for sequence_fraction, multiplied by key count; not a probability quantile. |
| `comparison` | `"gt"` / `"ge"` | Required | gt is strictly greater; ge is greater or equal. |
| `top_k_keys` | integer; >0 | Required | Maximum high-scoring keys per final head/aggregate; ascending key indices break ties. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Reduces in the requested order, computes baseline/threshold, then filters and sorts.

### Source Locations

[src/mi/operators/evaluation/score_attention_outliers/operator.py](../../../src/mi/operators/evaluation/score_attention_outliers/operator.py); [src/mi/operators/evaluation/score_attention_outliers/params.py](../../../src/mi/operators/evaluation/score_attention_outliers/params.py); [src/mi/operators/evaluation/score_attention_outliers/spec.py](../../../src/mi/operators/evaluation/score_attention_outliers/spec.py).
